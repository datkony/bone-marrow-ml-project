"""
Giai đoạn 5 (Đạt): tổng quát hóa — distribution shift (TVD, PSI), regularization và learning curve.

Đọc kết quả phân loại đã kiểm chứng trong `results/classification/tables/` (12 notebook Kaggle,
22 set / 63 cấu hình) và split khóa trong `results/splits/tables/assignments.csv`; không đọc
donor test `28045` để chọn cấu hình. Lý thuyết: `docs/generalization.md`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.classification.data import build_splits, load_assignments
from src.classification.models import scores
from src.classification.representations import RepresentationBuilder
from src.eda.base import DOCS_DIR, ROOT, Check, EDAResult, EDAStep, register
from src.eda.plots import GREY, OKABE, ORANGE, SKY
from src.preprocessing.pipeline import ASSIGNMENTS

CLS_TABLES = ROOT / "results" / "classification" / "tables"
CLS_CONFIG = ROOT / "configs" / "classification.yaml"
PREP_CONFIG = ROOT / "configs" / "preprocessing.yaml"
PCA_CONFIG = ROOT / "configs" / "pca.yaml"
SELECTED = ROOT / "results" / "reduction" / "totalvi" / "selected.json"
EPS = 1e-6


def _tvd(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def _psi(p: np.ndarray, q: np.ndarray) -> float:
    """PSI của q (validation) so với p (train), làm trơn EPS cho khoảng trống."""
    p = np.clip(np.asarray(p, dtype=float), EPS, None)
    q = np.clip(np.asarray(q, dtype=float), EPS, None)
    return float(((q - p) * np.log(q / p)).sum())


def _dist(labels: np.ndarray, classes: np.ndarray) -> np.ndarray:
    c = pd.Series(labels).value_counts().reindex(classes, fill_value=0).to_numpy(dtype=float)
    return c / c.sum() if c.sum() else c


def _bin_dist(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(edges[1:-1], values, side="right"), 0, len(edges) - 2)
    c = np.bincount(idx, minlength=len(edges) - 1).astype(float)
    return c / c.sum() if c.sum() else c


def _edges(values: np.ndarray, n_bins: int = 10) -> np.ndarray:
    qs = np.linspace(0, 1, n_bins + 1)
    return np.unique(np.quantile(values, qs))


@register
class GeneralizationStep(EDAStep):
    name = "generalization"
    title = "Tổng quát hóa: distribution shift, regularization và learning curve (GĐ5)"
    default_params = {"curve_fractions": [0.2, 0.4, 0.6, 0.8, 1.0], "curve_random_split": "RATIO_7_3_s30"}
    depends = [ASSIGNMENTS, CLS_TABLES / "summary.csv", CLS_TABLES / "grid_results.csv",
               CLS_TABLES / "predictions_val.csv", CLS_TABLES / "grid_expansion.csv",
               CLS_CONFIG, PREP_CONFIG, PCA_CONFIG, SELECTED,
               ROOT / "src" / "classification" / "data.py",
               ROOT / "src" / "classification" / "representations.py",
               ROOT / "src" / "preprocessing" / "pipeline.py",
               ROOT / "src" / "reduction" / "pca.py"]

    def run(self, ctx) -> EDAResult:
        import yaml

        res = EDAResult()
        p = self.params
        summary = pd.read_csv(CLS_TABLES / "summary.csv")
        grid = pd.read_csv(CLS_TABLES / "grid_results.csv")
        exp = pd.read_csv(CLS_TABLES / "grid_expansion.csv")
        pred = pd.read_csv(CLS_TABLES / "predictions_val.csv",
                           usecols=["cell_id", "true_cell_type", "pred_cell_type", "model",
                                    "protocol", "split_name", "representation", "ratio", "seed"])
        a = load_assignments(ctx)
        cfg_cls = yaml.safe_load(CLS_CONFIG.read_text(encoding="utf-8"))["classification"]
        splits = build_splits(ctx, a, {"protocols": ["donor", "random"]})
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        donor = ctx.obs["DonorID"].astype(str).to_numpy()
        site = ctx.obs["Site"].astype(str).to_numpy()
        gex_depth = np.asarray(ctx.obs["GEX_size_factors"].to_numpy(), dtype=float)
        adt_depth = np.asarray(ctx.obs["ADT_total_counts"].to_numpy(), dtype=float)
        classes = np.sort(np.unique(y[a["in_scope"].to_numpy()]))

        # ---- 1. Distribution shift theo từng split ----
        shift = []
        for s in splits:
            tr, va = s.fit, s.val
            dist_tr, dist_va = _dist(y[tr], classes), _dist(y[va], classes)
            edges_g = _edges(gex_depth[tr])
            edges_a = _edges(adt_depth[tr])
            dg_tr, dg_va = _bin_dist(gex_depth[tr], edges_g), _bin_dist(gex_depth[va], edges_g)
            da_tr, da_va = _bin_dist(adt_depth[tr], edges_a), _bin_dist(adt_depth[va], edges_a)
            # Mô hình/biểu diễn có Macro-F1 validation cao nhất của split (không dùng donor test)
            sub = summary[summary.split_name == s.name]
            if s.protocol == "random" and not sub.empty:
                agg = (sub.groupby(["representation", "model"]).val_macro_f1.mean().sort_values(ascending=False))
                rep, model = agg.index[0]
            elif not sub.empty:
                rep, model = sub.loc[sub.val_macro_f1.idxmax(), ["representation", "model"]]
            else:
                rep, model = "", ""
            pv = pred[(pred.split_name == s.name) & (pred.representation == rep) & (pred.model == model)]
            if not pv.empty and rep and model:
                p_true, p_pred = _dist(pv.true_cell_type.to_numpy(), classes), _dist(pv.pred_cell_type.to_numpy(), classes)
                tvd_pred, psi_pred = _tvd(p_true, p_pred), _psi(p_true, p_pred)
            else:
                tvd_pred, psi_pred = np.nan, np.nan
            shift.append({
                "protocol": s.protocol, "split_name": s.name, "ratio": s.ratio, "seed": s.seed,
                "n_train": len(tr), "n_val": len(va),
                "donors_train": len(np.unique(donor[tr])), "donors_val": len(np.unique(donor[va])),
                "sites_train": len(np.unique(site[tr])), "sites_val": len(np.unique(site[va])),
                "tvd_label": _tvd(dist_tr, dist_va), "psi_label": _psi(dist_tr, dist_va),
                "tvd_gex_depth": _tvd(dg_tr, dg_va), "psi_gex_depth": _psi(dg_tr, dg_va),
                "tvd_adt_depth": _tvd(da_tr, da_va), "psi_adt_depth": _psi(da_tr, da_va),
                "best_representation": rep, "best_model": model,
                "tvd_pred": tvd_pred, "psi_pred": psi_pred,
            })
        shift_df = pd.DataFrame(shift)
        res.add_table("shift", shift_df)

        # ---- 2. Regularization ----
        g = grid[grid.model != "dummy"].copy()
        pars = g["params"].map(json.loads)
        g["C"] = pars.map(lambda d: d.get("C"))
        g["class_weight"] = pars.map(lambda d: str(d.get("class_weight")))
        g["ratio"] = g["ratio"].fillna("donor")
        reg = (g.groupby(["protocol", "ratio", "representation", "model", "C", "class_weight"], sort=False)
               .agg(n_obs=("macro_f1", "size"), train_macro_f1=("train_macro_f1", "mean"),
                    val_macro_f1=("macro_f1", "mean"), gap_f1_obs=("gap_f1_obs", "mean"))
               .reset_index())
        res.add_table("regularization_summary", reg)
        exp_sum = (exp.groupby(["protocol", "model", "param"], sort=False)
                   .agg(n_expansions=("added", "size"), still_at_edge=("still_at_edge", "sum"),
                        delta_best=("best_after", "size"))
                   .reset_index())
        exp_sum["mean_delta_best"] = exp.groupby(["protocol", "model", "param"], sort=False).apply(
            lambda t: float(np.mean([float(json.loads(b)["C"]) - float(json.loads(a)["C"])
                                     for a, b in zip(t.best_before, t.best_after) if isinstance(a, str) and isinstance(b, str)
                                     and "C" in json.loads(a) and "C" in json.loads(b)]) or np.nan),
            include_groups=False).to_numpy()
        res.add_table("grid_expansion_summary", exp_sum)

        # ---- 3. Learning curve (mô hình đại diện: Softmax–Logistic, PCA-90, không CV) ----
        import yaml as _y

        prep_cfg = _y.safe_load(PREP_CONFIG.read_text(encoding="utf-8"))["preprocessing"]
        pca_cfg = _y.safe_load(PCA_CONFIG.read_text(encoding="utf-8"))["pca"]
        with SELECTED.open(encoding="utf-8") as f:
            n_latent = _y.safe_load(f).get("n_latent")
        builder = RepresentationBuilder(ctx, prep_cfg, pca_cfg, n_latent, cfg_cls["standardize_latent"])
        curves = []
        chosen_by_split = {"donor_7_1_1": {"C": 1.0, "class_weight": None},
                           p["curve_random_split"]: {"C": 1.0, "class_weight": "balanced"}}
        for s in splits:
            if s.name not in chosen_by_split:
                continue
            chosen = chosen_by_split[s.name]
            rng = np.random.default_rng(30)
            order = {c: rng.permutation(np.flatnonzero(y[s.fit] == c)) for c in classes}
            for frac in p["curve_fractions"]:
                parts = [order[c][:max(1, int(np.ceil(frac * len(order[c]))))] for c in classes if len(order[c])]
                sub_fit = s.fit[np.sort(np.concatenate(parts))]
                t0 = time.perf_counter()
                x_fit, x_val, meta = builder.build("pca", sub_fit, s.val)
                est = LogisticRegression(C=chosen["C"], class_weight=chosen["class_weight"],
                                         solver="lbfgs", max_iter=1000, tol=1e-4).fit(x_fit, y[sub_fit])
                tr_sc = scores(y[sub_fit], est.predict(x_fit), classes)["macro_f1"]
                va_sc = scores(y[s.val], est.predict(x_val), classes)["macro_f1"]
                curves.append({"split_name": s.name, "protocol": s.protocol, "fraction": frac,
                               "n_train": len(sub_fit), "n_features": meta["n_features"],
                               "train_macro_f1": tr_sc, "val_macro_f1": va_sc,
                               "gap_f1_obs": tr_sc - va_sc, "seconds": time.perf_counter() - t0})
                del x_fit, x_val
        curve_df = pd.DataFrame(curves)
        if not curve_df.empty:
            res.add_table("learning_curve", curve_df)

        # ---- Hình ----
        fig, ax = plt.subplots(figsize=(9, 4.2))
        sh = shift_df.copy()
        x = np.arange(len(sh))
        ax.bar(x - 0.2, sh.tvd_label, width=0.4, color=SKY, label="TVD nhãn train/val")
        ax.bar(x + 0.2, sh.psi_label, width=0.4, color=ORANGE, label="PSI nhãn train/val")
        ax.set_xticks(x, sh.split_name.str.replace("RATIO_", ""), rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("TVD / PSI"); ax.set_title("Distribution shift của phân bố nhãn C_train theo split")
        ax.axhline(0.1, color=GREY, ls="--", lw=1, label="PSI 0,10")
        ax.legend(fontsize=8); fig.tight_layout()
        res.add_figure("shift_label", fig, "TVD và PSI giữa phân bố nhãn train/validation trên mỗi split; donor có dịch chuyển lớn nhất.")

        fig, ax = plt.subplots(figsize=(9, 4.2))
        ok = reg[(reg.model == "logistic_regression") & (reg.representation == "pca")]
        for (proto, cw), col in zip(sorted({(r.protocol, r.class_weight) for _, r in ok.iterrows()}), OKABE):
            t = ok[(ok.protocol == proto) & (ok.class_weight == cw)].sort_values("C")
            ax.plot(t.C, t.val_macro_f1, "o-", color=col, label=f"{proto}, cw={cw} (val)")
            ax.plot(t.C, t.gap_f1_obs, "s--", color=col, alpha=0.7, label=f"{proto}, cw={cw} (gap)")
        ax.set_xscale("log"); ax.set_xlabel("C (L2, log)"); ax.set_ylabel("Macro-F1 / gap")
        ax.set_title("Phản ứng regularization của Softmax–Logistic trên PCA (không CV)")
        ax.legend(fontsize=7, ncol=2); fig.tight_layout()
        res.add_figure("regularization", fig, "Macro-F1 validation và generalization gap theo C và class_weight trên PCA.")

        if not curve_df.empty:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
            for ax, (name, t) in zip(axes, curve_df.groupby("split_name", sort=False)):
                t = t.sort_values("fraction")
                ax.plot(t.n_train, t.train_macro_f1, "o-", color=SKY, label="train")
                ax.plot(t.n_train, t.val_macro_f1, "o-", color=ORANGE, label="validation")
                ax.fill_between(t.n_train, t.val_macro_f1, t.train_macro_f1, color=GREY, alpha=0.2)
                ax.set_title(name); ax.set_xlabel("số tế bào train"); ax.grid(alpha=0.3)
            axes[0].set_ylabel("Macro-F1 (34 lớp)"); axes[0].legend(fontsize=8)
            fig.suptitle("Learning curve: Softmax–Logistic trên PCA-90 (không CV)")
            fig.tight_layout()
            res.add_figure("learning_curve", fig, "Train/validation Macro-F1 khi tăng dần số tế bào train; vùng xám là gap.")

        # ---- Kiểm chứng ----
        donor_sh = shift_df[shift_df.protocol == "donor"].iloc[0]
        rand_sh = shift_df[shift_df.protocol == "random"]
        res.add_check("Đủ 10 split (donor + 9 random), mỗi split có TVD/PSI nhãn và covariate",
                      len(shift_df) == 10 and shift_df[["tvd_label", "psi_label", "tvd_gex_depth", "psi_adt_depth"]].notna().all().all(),
                      f"{len(shift_df)} split")
        res.add_check("Random split phân tầng nên TVD nhãn gần 0 (≤ 0,01)",
                      bool((rand_sh.tvd_label <= 0.01).all()),
                      f"max TVD nhãn random = {rand_sh.tvd_label.max():.5f}")
        res.add_check("Donor validation khác donor train và TVD nhãn vượt ngưỡng PSI 0,1",
                      donor_sh.donors_val == 1 and donor_sh.donors_train == 7 and donor_sh.psi_label > 0.1,
                      f"donors {donor_sh.donors_train}→{donor_sh.donors_val}, TVD {donor_sh.tvd_label:.4f}, PSI {donor_sh.psi_label:.4f}")
        res.add_check("Bảng regularization đầy đủ C và class_weight cho hai mô hình tuyến tính",
                      set(reg.model) >= {"logistic_regression", "linear_svc"} and reg.C.notna().all(),
                      f"{len(reg)} tổ hợp; mở rộng biên {len(exp)} lần")
        if not curve_df.empty:
            res.add_check("Learning curve 5 mức × 2 split hội tụ (val Macro-F1 > 0)",
                          len(curve_df) == 2 * len(p["curve_fractions"]) and (curve_df.val_macro_f1 > 0).all(),
                          f"{len(curve_df)} điểm; val cuối = "
                          + ", ".join(f"{n}: {t.sort_values('fraction').val_macro_f1.iloc[-1]:.3f}"
                                      for n, t in curve_df.groupby("split_name")))

        res.add_finding(f"Donor 13272: TVD nhãn {donor_sh.tvd_label:.4f}, PSI {donor_sh.psi_label:.4f}; "
                        f"độ sâu RNA TVD {donor_sh.tvd_gex_depth:.4f}, ADT TVD {donor_sh.tvd_adt_depth:.4f}; "
                        f"prediction shift TVD {donor_sh.tvd_pred:.4f}.")
        res.add_finding(f"Random 9 split: TVD nhãn tối đa {rand_sh.tvd_label.max():.5f} nhưng TVD độ sâu RNA "
                        f"{rand_sh.tvd_gex_depth.min():.4f}--{rand_sh.tvd_gex_depth.max():.4f} và ADT "
                        f"{rand_sh.tvd_adt_depth.min():.4f}--{rand_sh.tvd_adt_depth.max():.4f} do donor/site trộn.")
        if not curve_df.empty:
            for name, t in curve_df.groupby("split_name"):
                t = t.sort_values("fraction")
                res.add_finding(f"Learning curve {name}: f=0,2→1,0, val {t.val_macro_f1.iloc[0]:.3f}→{t.val_macro_f1.iloc[-1]:.3f}, "
                                f"gap {t.gap_f1_obs.iloc[0]:.3f}→{t.gap_f1_obs.iloc[-1]:.3f}.")
        res.add_interpretation("Donor-held-out vừa chịu dịch chuyển nhãn vừa chịu dịch chuyển covariate giữa người hiến/site, "
                               "nên gap lớn ở raw không tự đồng nghĩa với quá khớp thuần túy; PCA thu hẹp gap trong mọi nhánh.")
        res.add_interpretation("Random split phân tầng gần như không lệch nhãn nhưng vẫn lệch phân bố kỹ thuật; "
                               "điểm random cao hơn donor phản ánh cùng donor xuất hiện ở hai phía, không phải bằng chứng tổng quát hóa tốt hơn.")
        res.add_interpretation("Kết quả chỉ dùng donor validation 13272; donor test 28045 chưa được mở để điều chỉnh.")
        return res
