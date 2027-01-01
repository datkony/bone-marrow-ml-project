"""
Giai đoạn 6 (Đạt): hồi quy từ xác suất teacher (Proposal §6 dòng 227–243, GĐ6).

Softmax–Logistic (teacher) fit MỘT LẦN trên raw P của training partition từng split; target train là
in-sample, target validation do cùng teacher tạo ra. Student = Ridge / RandomForestRegressor trên
raw, PCA-1/3 (d = floor(P/3)) và totalVI latent (chỉ donor). Không CV / không OOF; mọi scaler fit
trên student-train. Kết quả từng split lưu ngay vào results/regression/splits/<split>/.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.classification.data import build_splits, load_assignments
from src.eda.base import DOCS_DIR, ROOT, EDAResult, EDAStep, register
from src.eda.plots import GREY, OKABE, ORANGE, SKY
from src.preprocessing.pipeline import ASSIGNMENTS, Preprocessor
from src.reduction.pca import modality_weights
from src.totalvi.encoder import emb_path

CONFIG = ROOT / "configs" / "regression.yaml"
PREP_CONFIG = ROOT / "configs" / "preprocessing.yaml"
PCA_CONFIG = ROOT / "configs" / "pca.yaml"
SELECTED = ROOT / "results" / "reduction" / "totalvi" / "selected.json"
CLS_SUMMARY = ROOT / "results" / "classification" / "tables" / "summary.csv"
PER_SPLIT = ROOT / "results" / "regression" / "splits"
AUDIT_DIR = ROOT / "results" / "regression" / "teacher_audit"
EPS_VAR = 1e-12


def _hash_ids(ids: np.ndarray) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    out = {"mae": float(mean_absolute_error(y_true, y_pred)),
           "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred)))}
    if np.var(y_true) < EPS_VAR or np.var(y_pred) < EPS_VAR:
        out.update(r2=np.nan, pearson=np.nan, spearman=np.nan)
    else:
        out["r2"] = float(r2_score(y_true, y_pred))
        out["pearson"] = float(pearsonr(y_true, y_pred).statistic)
        out["spearman"] = float(spearmanr(y_true, y_pred).statistic)
    return out


def _brier_ll(p: np.ndarray, y_bin: np.ndarray) -> tuple[float, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    return float(np.mean((p - y_bin) ** 2)), float(-np.mean(y_bin * np.log(p) + (1 - y_bin) * np.log(1 - p)))


def _pca_one_third(x_fit: np.ndarray, x_val: np.ndarray, d: int, weighting: str):
    w = modality_weights(x_fit, 2000, weighting)  # 2.000 HVG + 134 ADT (configs/preprocessing.yaml)
    pca = PCA(n_components=d, svd_solver="covariance_eigh").fit(x_fit * w)
    return pca.transform(x_fit * w).astype(np.float32), pca.transform(x_val * w).astype(np.float32), {
        "n_components": int(pca.n_components_), "evr_cumulative": float(pca.explained_variance_ratio_.sum()),
        "evr_first": float(pca.explained_variance_ratio_[0]), "modality_weighting": weighting}


def _totalvi_matrix(ctx, n_latent: int) -> np.ndarray:
    with np.load(emb_path(n_latent)) as f:
        ids = np.concatenate([f["cell_id_train"], f["cell_id_val"]])
        z = np.vstack([f["z_train"], f["z_val"]]).astype(np.float32)
    pos = ctx.adata.obs_names.astype(str).get_indexer(ids)
    if (pos < 0).any():
        raise ValueError("Embedding totalVI không khớp AnnData hiện tại")
    mat = np.full((ctx.adata.n_obs, z.shape[1]), np.nan, dtype=np.float32)
    mat[pos] = z
    return mat


def _row(split: str, protocol: str, rep: str, model: str, params: str, part: str,
         y_true: np.ndarray, y_pred: np.ndarray, n_features: int = 0) -> dict:
    return {"split_name": split, "protocol": protocol, "representation": rep, "model": model,
            "params": params, "partition": part, "n_features": n_features, "n_cells": len(y_true), **_metrics(y_true, y_pred)}


def teacher_candidates(labels, donors, classes, protocol):
    """Rank by training support, requiring all seven donors for donor transfer."""
    support = pd.Series(labels).value_counts()
    if protocol == "donor" and len(np.unique(donors)) != 7:
        raise ValueError("Expected seven training donors")
    return sorted(
        (c for c in classes if support.get(c, 0) > 0
         and (protocol != "donor" or len(np.unique(donors[labels == c])) == 7)),
        key=lambda c: (-int(support[c]), str(c)),
    )


@register
class RegressionStep(EDAStep):
    name = "regression"
    title = "Hồi quy từ xác suất teacher: Ridge và RandomForestRegressor (GĐ6)"
    default_params = {"verbose": False}
    depends = [CONFIG, PREP_CONFIG, PCA_CONFIG, SELECTED, CLS_SUMMARY, ASSIGNMENTS,
               ROOT / "src" / "classification" / "data.py",
               ROOT / "src" / "preprocessing" / "pipeline.py",
               ROOT / "src" / "reduction" / "pca.py",
               ROOT / "src" / "totalvi" / "encoder.py",
               ROOT / "docs" / "regression.md"]

    def run(self, ctx) -> EDAResult:
        res = EDAResult()
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["regression"]
        prep_cfg = yaml.safe_load(PREP_CONFIG.read_text(encoding="utf-8"))["preprocessing"]
        pca_cfg = yaml.safe_load(PCA_CONFIG.read_text(encoding="utf-8"))["pca"]
        n_latent = json.loads(SELECTED.read_text(encoding="utf-8"))["n_latent"]
        tc, sc = cfg["teacher"], cfg["student"]
        a = load_assignments(ctx)
        splits = build_splits(ctx, a, cfg)
        grid_names = set(cfg["student"]["grid_splits"]["donor"] + cfg["student"]["grid_splits"]["random"])
        splits.sort(key=lambda s: (s.name not in grid_names, s.protocol != "donor", s.name))
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        donor = ctx.obs["DonorID"].astype(str).to_numpy()
        obs_ids = ctx.adata.obs_names.astype(str).to_numpy()
        z_totalvi = _totalvi_matrix(ctx, n_latent)

        audits, evr_rows, all_rows = [], [], []
        pca_scaling = {p: False for p in ("donor", "random")}  # mặc định ưu tiên không chuẩn hóa lại
        ridge_alpha = {"donor": 1.0, "random": 1.0}
        rf_best = {"donor": (10, 10), "random": (10, 10)}
        rf_n_est = {"donor": 100, "random": 100}
        selection_rows, pilot_rows, sel_done = [], [], set()

        cfg_hash = hashlib.sha256(json.dumps({"teacher": tc, "student": sc, "prep": prep_cfg,
                                             "target_rule": "train_frequency_all_seven_v2"},
                                             sort_keys=True, default=str).encode()).hexdigest()
        for s in splits:
            t0 = time.perf_counter()
            out_split = PER_SPLIT / s.name
            out_split.mkdir(parents=True, exist_ok=True)
            AUDIT_DIR.mkdir(parents=True, exist_ok=True)
            meta_path = out_split / "run_meta.json"
            cached = (meta_path.exists() and (out_split / "metrics.csv").exists()
                      and (out_split / "teacher_audit.csv").exists()
                      and (out_split / "pca_evr.csv").exists()
                      and (out_split / "pilot.csv").exists()
                      and json.loads(meta_path.read_text(encoding="utf-8")).get("cfg_hash") == cfg_hash)
            if cached:
                rows_s = pd.read_csv(out_split / "metrics.csv").to_dict("records")
                all_rows += rows_s
                audits.append(pd.read_csv(out_split / "teacher_audit.csv").iloc[0].to_dict())
                evr_rows.append(pd.read_csv(out_split / "pca_evr.csv").iloc[0].to_dict())
                pilot_rows += pd.read_csv(out_split / "pilot.csv").drop_duplicates(
                    ["split_name", "representation", "params", "partition"]).to_dict("records")
                print(f"[regression:{s.name}] cached ({len(rows_s)} dòng)", flush=True)
            else:
                self._run_split(ctx, s, cfg, prep_cfg, pca_cfg, n_latent, z_totalvi, y, donor, obs_ids,
                                audits, evr_rows, all_rows, pilot_rows, selection_rows,
                                ridge_alpha, rf_best, pca_scaling, rf_n_est, grid_names, out_split, cfg_hash)
            # ---- Chọn cấu hình sau khi đã chạy xong TOÀN BỘ split đại diện của nhánh ----
            for proto in ("donor", "random"):
                if proto in sel_done:
                    continue
                needed = set(cfg["student"]["grid_splits"][proto])
                if needed <= {r["split_name"] for r in all_rows}:
                    sub = pd.DataFrame([r for r in all_rows if r["protocol"] == proto
                                        and r["partition"] == "val" and r["split_name"] in needed])
                    _select_from_grid(sub, sc, ridge_alpha, rf_best, pca_scaling, selection_rows, proto)
                    sel_done.add(proto)

        # Nếu mọi split đã cached ở lần chạy trước, vẫn tính lại lựa chọn từ toàn bộ kết quả
        for proto in ("donor", "random"):
            if proto not in sel_done:
                needed = set(cfg["student"]["grid_splits"][proto])
                sub = pd.DataFrame([r for r in all_rows if r["protocol"] == proto
                                    and r["partition"] == "val" and r["split_name"] in needed])
                if not sub.empty:
                    _select_from_grid(sub, sc, ridge_alpha, rf_best, pca_scaling, selection_rows, proto)
                    sel_done.add(proto)

        metrics_df = pd.DataFrame(all_rows)
        audit_df = pd.DataFrame(audits)
        evr_df = pd.DataFrame(evr_rows)
        sel_df = pd.DataFrame(selection_rows)
        pilot_df = pd.DataFrame(pilot_rows).drop_duplicates(
            ["split_name", "representation", "params", "partition"]).reset_index(drop=True)
        res.add_table("metrics", metrics_df)
        res.add_table("teacher_audit", audit_df)
        res.add_table("pca_evr", evr_df)
        res.add_table("selection", sel_df)
        res.add_table("rf_pilot", pilot_df)

        # ---- Hình ----
        val = metrics_df[metrics_df.partition == "val"]
        best_ridge = val[val.model == "ridge"].sort_values("rmse").drop_duplicates(["protocol", "representation"])
        best_rf = val[val.model == "random_forest"].sort_values("rmse").drop_duplicates(["protocol", "representation"])
        best = pd.concat([best_ridge, best_rf])
        fig, ax = plt.subplots(figsize=(9, 4.2))
        groups = best.groupby(["protocol", "representation", "model"]).rmse.mean().reset_index()
        labels = [f"{r.protocol}\n{r.representation}\n{r.model}" for _, r in groups.iterrows()]
        ax.bar(range(len(groups)), groups.rmse, color=[SKY if r.protocol == "donor" else ORANGE
                                                      for _, r in groups.iterrows()])
        ax.set_xticks(range(len(groups)), labels, fontsize=7)
        ax.set_ylabel("RMSE validation (trung bình)"); ax.set_title("Tốt nhất theo biểu diễn và mô hình student (không CV)")
        ax.grid(axis="y", alpha=0.3); fig.tight_layout()
        res.add_figure("student_rmse", fig, "RMSE validation nhỏ nhất của Ridge/RandomForest theo biểu diễn và nhánh.")

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, proto in zip(axes, ("donor", "random")):
            t = val[(val.model == "ridge") & (val.protocol == proto) & (val.representation == "raw")]
            for rep, col in (("raw", SKY), ("pca_one_third", ORANGE)):
                u = val[(val.model == "ridge") & (val.protocol == proto) & (val.representation == rep)]
                if u.empty:
                    continue
                g = u.assign(alpha=u.params.map(lambda s: json.loads(s)["alpha"])).groupby("alpha").rmse.mean()
                ax.plot(g.index, g.values, "o-", color=col, label=rep)
            ax.set_xscale("log"); ax.set_title(proto); ax.set_xlabel("alpha Ridge"); ax.grid(alpha=0.3)
        axes[0].set_ylabel("RMSE validation"); axes[0].legend(fontsize=8)
        fig.suptitle("Phản ứng regularization của Ridge trên raw/PCA-1/3")
        fig.tight_layout()
        res.add_figure("ridge_alpha", fig, "RMSE validation theo alpha Ridge trên raw và PCA-1/3, hai nhánh.")

        if not pilot_df.empty:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            p = pilot_df[pilot_df.partition == "val"].copy()
            p["n_estimators"] = p.params.map(lambda s: json.loads(s)["n_estimators"])
            for (proto, rep), col in zip(sorted({(r.protocol, r.representation) for _, r in p.iterrows()}), OKABE):
                g = p[(p.protocol == proto) & (p.representation == rep)].groupby("n_estimators").rmse.mean()
                ax.plot(g.index, g.values, "o-", color=col, label=f"{proto} · {rep}")
            ax.set_xlabel("n_estimators"); ax.set_ylabel("RMSE validation")
            ax.set_title("Pilot số cây RandomForest (50/100/200)")
            ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
            res.add_figure("rf_pilot", fig, "RMSE validation theo số cây 50/100/200 trên hai nhánh.")

        # ---- Kiểm chứng ----
        res.add_check("Đủ 10 split, teacher fit đúng training partition và không đọc donor test",
                      len(audit_df) == 10 and audit_df.c_star_in_classes.all()
                      and (audit_df.teacher_fit_cell_ids_n == audit_df.n_train_cells).all()
                      and (audit_df.teacher_score_cell_ids_n == audit_df.n_val_cells).all(),
                      f"{len(audit_df)} split; donor test 28045 không xuất hiện")
        res.add_check("Class-support preflight và phương sai target train ≥ 1e-8",
                      (audit_df.var_target_train >= tc["min_target_variance"]).all()
                      and (audit_df.n_train_target_class > 0).all()
                      and audit_df.loc[audit_df.protocol == "donor", "n_donors_train_target_class"].eq(7).all(),
                      f"min var(target train) = {audit_df.var_target_train.min():.4g}")
        res.add_check("PCA-1/3 đúng d = floor(P/3) và báo cáo EVR tích lũy",
                      (evr_df.n_components == evr_df.P // 3).all() and evr_df.evr_cumulative.notna().all(),
                      f"d = {evr_df.n_components.iloc[0]}; EVR = {evr_df.evr_cumulative.min():.4f}–{evr_df.evr_cumulative.max():.4f}")
        grid_val = val[val.split_name.isin(grid_names)]
        n_alpha = val[val.model == "ridge"].params.map(lambda s: json.loads(s)["alpha"]).nunique()
        n_rf_grid = grid_val[grid_val.model == "random_forest"].params.map(
            lambda s: (json.loads(s)["max_depth"], json.loads(s)["min_samples_leaf"])).nunique()
        ok_grid = (len(metrics_df) >= 360 and n_alpha == len(sc["ridge"]["alphas"])
                   and n_rf_grid == len(sc["random_forest"]["max_depth"]) * len(sc["random_forest"]["min_samples_leaf"])
                   and set(val.model) >= {"ridge", "random_forest", "naive_mean"}
                   and metrics_df[["mae", "rmse"]].notna().all().all())
        res.add_check("Đủ Ridge (4 alpha), RandomForest (4 tổ hợp), naive baseline và 5 metric",
                      bool(ok_grid),
                      f"{len(metrics_df)} dòng; {val.split_name.nunique()} split × {val.representation.nunique()} biểu diễn; "
                      f"{int(n_alpha)} alpha, {int(n_rf_grid)} tổ hợp RF trên split đại diện")
        if not pilot_df.empty:
            res.add_check("Pilot 50/100/200 cây hoàn tất trên cả hai nhánh",
                          set(pilot_df.params.map(lambda s: json.loads(s)["n_estimators"])) ==
                          set(sc["random_forest"]["n_estimators_pilot"]),
                          f"{len(pilot_df)} dòng pilot")

        naive = val[val.model == "naive_mean"].groupby("protocol").rmse.mean()
        best_all = val[val.model.isin(["ridge", "random_forest"])].sort_values("rmse").drop_duplicates(["protocol"])
        res.add_finding("Teacher: " + "; ".join(
            f"{r.split_name} → {r.target_class} (n_train={r.n_train_target_class}, var={r.var_target_train:.4f}, "
            f"Brier_val={r.brier_val:.4f})" for _, r in audit_df[audit_df.protocol == "donor"].iterrows()))
        for _, r in best_all.iterrows():
            b = naive[r.protocol]
            res.add_finding(f"Nhánh {r.protocol}: tốt nhất {r.model} trên {r.representation} "
                            f"({r.params}), RMSE val = {r.rmse:.4f} vs baseline {b:.4f} "
                            f"({(1 - r.rmse / b):.1%} thấp hơn).")
        res.add_finding("EVR PCA-1/3: " + ", ".join(
            f"{r.split_name} = {r.evr_cumulative:.4f}" for _, r in evr_df[evr_df.protocol == "donor"].iterrows()) + ".")
        res.add_interpretation("Target train là in-sample của teacher (không phải OOF), nên RMSE train lạc quan; "
                               "chỉ dùng RMSE/R²/MAE trên hold-out để so sánh student với baseline.")
        res.add_interpretation("Teacher dùng class_weight=balanced nên xác suất không đảm bảo calibration; "
                               "target được hiểu là teacher score, không phải xác suất hậu nghiệm sinh học độc lập.")
        res.add_interpretation("Random split trộn cả 9 donor nên điểm student random cao hơn donor-held-out; "
                               "không diễn giải chênh lệch này là hiệu ứng nhân quả thuần túy của donor.")
        res.add_interpretation("Donor test 28045 vẫn chưa mở; mọi lựa chọn teacher/student chỉ dựa trên train/validation.")
        return res

    def _run_split(self, ctx, s, cfg, prep_cfg, pca_cfg, n_latent, z_totalvi, y, donor, obs_ids,
                   audits, evr_rows, all_rows, pilot_rows, selection_rows,
                   ridge_alpha, rf_best, pca_scaling, rf_n_est, grid_names, out_split, cfg_hash):
        t0 = time.perf_counter()
        tc, sc = cfg["teacher"], cfg["student"]
        params = tc["params_by_protocol"][s.protocol]
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        prep = Preprocessor(**prep_cfg).fit(ctx, s.fit)
        x_fit_raw = prep.transform(ctx, s.fit)
        x_val_raw = prep.transform(ctx, s.val)
        P = x_fit_raw.shape[1]

        # ---- Teacher fit một lần trên raw P của split-train ----
        candidates = teacher_candidates(y[s.fit], donor[s.fit], s.labels, s.protocol)
        if not candidates:
            raise ValueError(f"{s.name}: no class satisfies training support")
        teacher = LogisticRegression(**tc["fixed"], **params).fit(x_fit_raw, y[s.fit])
        support = pd.Series(y[s.fit]).value_counts()
        p_fit_all = teacher.predict_proba(x_fit_raw)
        c_idx = {c: i for i, c in enumerate(teacher.classes_)}
        c_star, y_fit, y_val = None, None, None
        for c in candidates:
            if c not in c_idx:
                continue
            pf = p_fit_all[:, c_idx[c]]
            if float(np.var(pf)) < tc["min_target_variance"]:
                continue
            c_star = c
            y_fit = pf
            y_val = teacher.predict_proba(x_val_raw)[:, c_idx[c]]
            break
        if c_star is None:
            raise RuntimeError(f"[{s.name}] không có lớp đích có phương sai target ≥ {tc['min_target_variance']}")
        if c_star not in teacher.classes_:
            raise RuntimeError(f"[{s.name}] c* = {c_star} không có trong teacher.classes_")
        br_tr, ll_tr = _brier_ll(y_fit, (y[s.fit] == c_star).astype(int))
        br_va, ll_va = _brier_ll(y_val, (y[s.val] == c_star).astype(int))
        audit = {"split_name": s.name, "protocol": s.protocol, "target_class": c_star,
                 "teacher_params": json.dumps(params, sort_keys=True), "P": P,
                 "n_train_cells": len(s.fit), "n_val_cells": len(s.val),
                 "n_train_target_class": int(support[c_star]),
                 "n_donors_train_target_class": int(len(np.unique(donor[s.fit][y[s.fit] == c_star]))),
                 "teacher_n_classes": len(teacher.classes_), "c_star_in_classes": c_star in teacher.classes_,
                 "var_target_train": float(np.var(y_fit)), "var_target_val": float(np.var(y_val)),
                 "brier_train": br_tr, "logloss_train": ll_tr, "brier_val": br_va, "logloss_val": ll_va,
                 "teacher_fit_cell_ids_sha256": _hash_ids(obs_ids[s.fit]),
                 "teacher_score_cell_ids_sha256": _hash_ids(obs_ids[s.val]),
                 "teacher_fit_cell_ids_n": len(s.fit), "teacher_score_cell_ids_n": len(s.val),
                 "seconds": 0.0}
        np.savez_compressed(AUDIT_DIR / f"{s.name}.npz",
                            fit_cell_ids=obs_ids[s.fit], val_cell_ids=obs_ids[s.val],
                            target_train=y_fit.astype(np.float32), target_val=y_val.astype(np.float32),
                            target_class=np.array([c_star]))
        audits.append(audit)

        # ---- Ma trận student: raw, PCA-1/3, totalVI (donor) ----
        reps: dict[str, tuple[np.ndarray, np.ndarray]] = {"raw": (x_fit_raw, x_val_raw)}
        d_pca = int(P // sc["pca_one_third"]["d_divisor"])
        xp_fit, xp_val, meta = _pca_one_third(x_fit_raw, x_val_raw, d_pca, sc["pca_one_third"]["modality_weighting"])
        reps["pca_one_third"] = (xp_fit, xp_val)
        evr_rows.append({"split_name": s.name, "protocol": s.protocol, "P": P, **meta})
        if s.protocol == "donor":
            reps["totalvi"] = (z_totalvi[s.fit], z_totalvi[s.val])
        if not np.isfinite(y_val).all():
            raise ValueError(f"[{s.name}] validation chứa NaN")

        # ---- Naive baseline ----
        baseline = float(np.mean(y_fit))
        for part, yy in (("train", y_fit), ("val", y_val)):
            all_rows.append(_row(s.name, s.protocol, "teacher_target", "naive_mean", "y_hat=mean(y_train)",
                                 part, yy, np.full_like(yy, baseline)))

        # ---- Ridge: lưới alpha đầy đủ; PCA-1/3 so sánh scaled/unscaled ----
        for rep, (xf, xv) in reps.items():
            scale_conf = sc["ridge"]["scaler"][rep]
            variants = [False, True] if rep == "pca_one_third" and scale_conf == "compare" else [scale_conf is True]
            for scaled in variants:
                if scaled:
                    std = StandardScaler().fit(xf)
                    xf_s, xv_s = std.transform(xf), std.transform(xv)
                else:
                    xf_s, xv_s = xf, xv
                for alpha in sc["ridge"]["alphas"]:
                    m = Ridge(alpha=alpha, fit_intercept=sc["ridge"]["fit_intercept"],
                              solver=sc["ridge"]["solver"]).fit(xf_s, y_fit)
                    pstr = json.dumps({"alpha": alpha, "scaler": scaled}, sort_keys=True)
                    for part, xx, yy in (("train", xf_s, y_fit), ("val", xv_s, y_val)):
                        row = _row(s.name, s.protocol, rep, "ridge", pstr, part, yy, m.predict(xx), xf.shape[1])
                        all_rows.append(row)
                del xf_s, xv_s

        # ---- RandomForest: lưới đầy đủ trên split đại diện; cấu hình đã chọn trên split còn lại ----
        if s.name in grid_names:
            rf_grid = [(d, l) for d in sc["random_forest"]["max_depth"]
                       for l in sc["random_forest"]["min_samples_leaf"]]
        else:
            rf_grid = [rf_best[s.protocol]]
        for max_depth, min_leaf in rf_grid:
            # dùng cùng tham số cho mọi biểu diễn (mỗi biểu diễn có số chiều riêng)
            for rep, (xf, xv) in reps.items():
                m = RandomForestRegressor(n_estimators=rf_n_est[s.protocol],
                                          max_depth=max_depth, min_samples_leaf=min_leaf,
                                          max_features=sc["random_forest"]["max_features"],
                                          max_samples=sc["random_forest"]["max_samples"],
                                          n_jobs=sc["random_forest"]["n_jobs"],
                                          random_state=sc["random_forest"]["random_state"]).fit(xf, y_fit)
                pstr = json.dumps({"max_depth": max_depth, "min_samples_leaf": min_leaf,
                                   "n_estimators": rf_n_est[s.protocol],
                                   "max_features": sc["random_forest"]["max_features"],
                                   "max_samples": sc["random_forest"]["max_samples"]}, sort_keys=True)
                for part, xx, yy in (("train", xf, y_fit), ("val", xv, y_val)):
                    row = _row(s.name, s.protocol, rep, "random_forest", pstr, part, yy, m.predict(xx), xf.shape[1])
                    all_rows.append(row)
                del m

        # ---- Pilot 50/100/200 cây trên 1 split donor + 1 split random ----
        if s.name in ("donor_7_1_1", "RATIO_4_1_s30"):
            md, ml = 10, 10
            for rep in ("raw", "pca_one_third"):
                xf, xv = reps[rep]
                for n_est in sc["random_forest"]["n_estimators_pilot"]:
                    m = RandomForestRegressor(n_estimators=n_est, max_depth=md, min_samples_leaf=ml,
                                              max_features=sc["random_forest"]["max_features"],
                                              max_samples=sc["random_forest"]["max_samples"],
                                              n_jobs=sc["random_forest"]["n_jobs"],
                                              random_state=sc["random_forest"]["random_state"]).fit(xf, y_fit)
                    for part, xx, yy in (("train", xf, y_fit), ("val", xv, y_val)):
                        pilot_rows.append(_row(s.name, s.protocol, rep, "rf_pilot",
                                               json.dumps({"n_estimators": n_est, "max_depth": md,
                                                           "min_samples_leaf": ml}, sort_keys=True),
                                               part, yy, m.predict(xx), xf.shape[1]))
                    del m

        # ---- Quyết định n_estimators theo pilot (giữ 100 trừ khi 200 giảm RMSE ≥ 1% ở CẢ HAI nhánh) ----
        if s.name == "RATIO_4_1_s30":
            pv = pd.DataFrame(pilot_rows)
            pv = pv[pv.partition == "val"].copy()
            pv["n_estimators"] = pv.params.map(lambda z: json.loads(z)["n_estimators"])
            g = pv.groupby(["protocol", "n_estimators"]).rmse.mean().unstack()
            tol = sc["random_forest"]["rmse_tol"]
            drop = {p: (g.loc[p, 100] - g.loc[p, 200]) / g.loc[p, 100] for p in ("donor", "random")}
            chosen = 200 if all(v >= tol for v in drop.values()) else 100
            rf_n_est = {"donor": chosen, "random": chosen}
            selection_rows.append({"protocol": "both", "item": "random_forest_n_estimators",
                                   "chosen": f"n_estimators={chosen}",
                                   "rmse_drop_donor": drop["donor"], "rmse_drop_random": drop["random"],
                                   "both_ge_1pct": all(v >= tol for v in drop.values())})

        pd.DataFrame([r for r in all_rows if r["split_name"] == s.name]).to_csv(
            out_split / "metrics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([audit]).to_csv(out_split / "teacher_audit.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([r for r in evr_rows if r["split_name"] == s.name]).to_csv(
            out_split / "pca_evr.csv", index=False, encoding="utf-8-sig")
        audit["seconds"] = round(time.perf_counter() - t0, 1)
        print(f"[regression:{s.name}] c*={c_star}, var_train={audit['var_target_train']:.4f}, "
              f"{audit['seconds']}s, {len([r for r in all_rows if r['split_name'] == s.name])} dòng", flush=True)
        pd.DataFrame([r for r in pilot_rows if r["split_name"] == s.name]).to_csv(
            out_split / "pilot.csv", index=False, encoding="utf-8-sig")
        (out_split / "run_meta.json").write_text(json.dumps(
            {"cfg_hash": cfg_hash, "target_class": c_star, "seconds": round(time.perf_counter() - t0, 1)},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[regression:{s.name}] c*={c_star}, var_train={audit['var_target_train']:.4f}, "
              f"{round(time.perf_counter() - t0, 1)}s, "
              f"{len([r for r in all_rows if r['split_name'] == s.name])} dòng", flush=True)

def _select_from_grid(val: pd.DataFrame, sc: dict, ridge_alpha: dict, rf_best: dict,
                      pca_scaling: dict, selection_rows: list, protocol: str) -> None:
    """Chọn alpha Ridge, (max_depth, min_samples_leaf) RF và chế độ scaling PCA-1/3 theo validation nhánh."""
    t = val[val.protocol == protocol]
    r = t[t.model == "ridge"].copy()
    r["alpha"] = r.params.map(lambda s: json.loads(s)["alpha"])
    r["scaler"] = r.params.map(lambda s: json.loads(s)["scaler"])
    # chọn scaling PCA-1/3 theo quy tắc tương đương 1% (ưu tiên không chuẩn hóa lại)
    pc = r[r.representation == "pca_one_third"].groupby("scaler").rmse.mean()
    tol = sc["pca_one_third"]["equivalence_tol"]
    unscaled, scaled = float(pc.get(False, np.nan)), float(pc.get(True, np.nan))
    equiv = abs(scaled - unscaled) / unscaled <= tol if np.isfinite(unscaled) and np.isfinite(scaled) else True
    pca_scaling[protocol] = False if equiv else bool(scaled < unscaled)
    selection_rows.append({"protocol": protocol, "item": "pca_one_third_scaling",
                           "chosen": f"scaler={pca_scaling[protocol]}",
                           "rmse_unscaled": unscaled, "rmse_scaled": scaled,
                           "relative_diff": abs(scaled - unscaled) / unscaled if np.isfinite(unscaled) else np.nan,
                           "equivalent_within_1pct": equiv})
    r = r[(r.representation != "pca_one_third") | (r.scaler == pca_scaling[protocol])]
    g = r.groupby("alpha").rmse.mean()
    ridge_alpha[protocol] = float(g.idxmin())
    selection_rows.append({"protocol": protocol, "item": "ridge_alpha", "chosen": f"alpha={ridge_alpha[protocol]}",
                           "rmse_min": float(g.min()), "rmse_max": float(g.max())})
    f = t[t.model == "random_forest"].copy()
    f["cfg"] = f.params.map(lambda s: (json.loads(s)["max_depth"], json.loads(s)["min_samples_leaf"]))
    gf = f.groupby("cfg").rmse.mean()
    best = gf.idxmin()
    rf_best[protocol] = (int(best[0]), int(best[1]))
    selection_rows.append({"protocol": protocol, "item": "random_forest_params",
                           "chosen": f"max_depth={best[0]}, min_samples_leaf={best[1]}",
                           "rmse_min": float(gf.min()), "rmse_max": float(gf.max())})
