"""
Bước phân loại theo Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.3 (dòng 131–143), §6 (dòng 175–212), Bảng 3 TN6.

- Mô hình: DummyClassifier(most_frequent) baseline, Decision Tree, Gaussian NB, Softmax–Logistic (lưới trong
  configs/classification.yaml). LinearSVC để cuối kỳ (nhóm quyết định); MLP tắt (không có trong bản cuối cùng).
- Biểu diễn: raw P = 2.134 (A), PCA-90 (trọng số khối B, fit trên từng fold/split-train), totalVI với n_latent đã khóa
  (`selected_n_latent`) — chỉ giao thức donor (`representations_by_protocol`: encoder train trên cả 7 donor train nên đã
  thấy tế bào random validation, §5.1 "train partition tương ứng").
- Siêu tham số chọn bằng CV trong train (donor: fold theo donor, tập lớp C^(f)_train; random: StratifiedKFold);
  nghiệm ở biên lưới → mở rộng một lần theo hướng biên (§5.3). Outer validation chỉ để báo cáo. Donor test 28045 không đánh giá.
- Metric: Macro-F1 trên C_train (labels=C_train, zero_division=0), Macro-F1_observed, coverage, Accuracy,
  Weighted-F1, precision/recall từng lớp, confusion matrix chuẩn hóa theo nhãn thật, G_F1,obs (outer và từng fold),
  cờ overfitting §6, calibration Softmax (Brier, log-loss, reliability; train-CV và outer validation), thời gian, RAM.
"""

from __future__ import annotations

import gc
import json
import math
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.classification.data import SplitSpec, build_splits, load_assignments
from src.classification.models import (MODEL_NAMES, at_edge, calibration, expansion, fit_model, grid, minority_classes,
                                       param_text, per_class, reliability, scores, select)
from src.classification.representations import RepresentationBuilder
from src.eda.base import ROOT, TEST_DONOR, EDAContext, EDAResult, EDAStep
from src.eda.plots import GREY, OKABE, suptitle
from src.preprocessing.pipeline import ASSIGNMENTS
from src.totalvi.encoder import emb_path

CONFIG = ROOT / "configs" / "classification.yaml"
PREP_CONFIG = ROOT / "configs" / "preprocessing.yaml"
PCA_CONFIG = ROOT / "configs" / "pca.yaml"
SELECTED = ROOT / "results" / "reduction" / "totalvi" / "selected.json"
SRC = ROOT / "src" / "classification"


def selected_latent() -> tuple[int | None, str]:
    """n_latent đã khóa bởi totalVI (Task totalVI); (None, lý do) nếu chưa có selected.json hoặc embedding."""
    try:
        from src.totalvi.encoder import selected_n_latent

        d = int(selected_n_latent())
    except (ImportError, OSError, KeyError, ValueError) as e:
        return None, f"chưa có n_latent đã chọn ({type(e).__name__}: {e})"
    return (d, "") if emb_path(d).exists() else (None, f"thiếu {emb_path(d).relative_to(ROOT).as_posix()}")


def _fit_score(model, params, cfg, seed, x_fit, y_fit, x_val, y_val, labels, minority, calibrate):
    """Một ô lưới trên một fold (chạy song song bằng joblib): metric fold-val, metric fold-train + G_F1,obs theo fold (§6),
    Brier/log-loss khi `calibrate`. Trả (dòng kết quả, (classes_, xác suất fold-val hoặc None))."""
    est, info = fit_model(model, params, cfg, seed, x_fit, y_fit)
    t0 = time.perf_counter()
    pred = est.predict(x_val)
    row = {"model": model, "params": param_text(params), **scores(y_val, pred, labels, minority),
           "predict_seconds": time.perf_counter() - t0, **info}
    pt, obs = est.predict(x_fit), np.intersect1d(labels, y_val)
    row |= {"train_macro_f1": scores(y_fit, pt, labels)["macro_f1"], "train_macro_f1_observed": scores(y_fit, pt, obs)["macro_f1"]}
    row["gap_f1_obs"] = row["train_macro_f1_observed"] - row["macro_f1_observed"]  # §6 trên C_observed của fold-val
    proba = None
    if calibrate:
        proba = est.predict_proba(x_val).astype(np.float32)
        row |= calibration(y_val, proba, est.classes_)
    return row, (est.classes_, proba)


class ClassificationStep(EDAStep):
    name = "classification"
    title = "Phân loại (mô hình bật trong configs/classification.yaml; raw / PCA-90 / totalVI)"
    default_params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["classification"]
    depends = [ASSIGNMENTS, CONFIG, PREP_CONFIG, PCA_CONFIG, SELECTED, *SRC.glob("*.py"),
               ROOT / "src" / "preprocessing" / "pipeline.py", ROOT / "src" / "reduction" / "pca.py", ROOT / "src" / "totalvi" / "encoder.py",
               *[emb_path(d) for d in (16, 32, 64)]]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        splits = build_splits(ctx, load_assignments(ctx), p)
        n_latent, why = selected_latent()
        if not n_latent:
            res.add_finding(f"BỎ QUA totalVI: {why}.")
        builder = RepresentationBuilder(ctx, yaml.safe_load(PREP_CONFIG.read_text(encoding="utf-8"))["preprocessing"],
                                        yaml.safe_load(PCA_CONFIG.read_text(encoding="utf-8"))["pca"], n_latent, p["standardize_latent"])
        models = {m: c for m, c in p["models"].items() if c.get("enabled", True)}
        self._check_splits(res, ctx, splits)
        out = {k: [] for k in ("summary", "per_class", "confusion", "cv_results", "predictions_val", "folds", "grid_expansion",
                               "reliability")}
        for protocol, excl in ((pr, set(p["representations"]) - set(self._reps(pr))) for pr in p["protocols"]):
            if excl:
                res.add_finding(f"{protocol}: không chạy {', '.join(sorted(excl))} (`representations_by_protocol`; B1: encoder totalVI "
                                "train trên cả 7 donor train nên đã thấy tế bào random validation, §5.1).")
        for split in splits:
            for rep in [r for r in self._reps(split.protocol) if r != "totalvi" or n_latent]:
                if not builder.covers(rep, np.concatenate([split.fit, split.val])):
                    res.add_finding(f"{split.name}: BỎ QUA {rep} vì embedding chưa phủ đủ tế bào của split.")
                    continue
                t0 = time.perf_counter()
                cv, best, oof = self._tune(builder, split, rep, y, models, out)
                self._final(ctx, builder, split, rep, y, models, best, oof, out)
                res.add_finding(f"{split.name} / {rep} ({time.perf_counter() - t0:.0f}s): " + "; ".join(
                    f"{MODEL_NAMES[m]} {param_text(best[m])}" + "".join(f" (biên lưới {k} = {v:g}: giới hạn tìm kiếm, §5.3)"
                                                                      for k, v in at_edge(cv[cv.model == m], best[m]).items())
                    for m in models) + ".")
                gc.collect()
        for k, v in out.items():
            res.add_table(k, pd.DataFrame(v) if k in ("summary", "folds", "grid_expansion") else pd.concat(v, ignore_index=True) if v else pd.DataFrame())
        self._overfitting(res)
        self._checks(res)
        self._figures(res)
        self._interpret(res)
        return res

    def _reps(self, protocol) -> list[str]:
        return (self.params.get("representations_by_protocol") or {}).get(protocol, self.params["representations"])

    def _check_splits(self, res, ctx, splits):
        rows = np.concatenate([r for s in splits for r in (s.fit, s.val, *[x for f in s.folds for x in (f.fit, f.val)])])
        used = set(ctx.donor.iloc[rows])
        res.add_check("Không dùng tế bào donor test 28045 (§6)", TEST_DONOR not in used, f"donor dùng: {sorted(used)}")
        ok = all(not np.intersect1d(s.fit, s.val).size and all(not np.intersect1d(f.fit, f.val).size for f in s.folds)
                 for s in splits)
        res.add_check("Train/validation và fold-train/fold-val không giao nhau", ok, f"{len(splits)} split")

    def _tune(self, builder, split: SplitSpec, rep, y, models, out):
        """Lưới trên các fold CV trong train (biểu diễn fit lại trên từng fold-train, giữ trong RAM cho lần mở rộng lưới);
        nghiệm ở biên → mở rộng một lần (§5.3). Trả (cv_results, cấu hình chọn, xác suất OOF của cấu hình chọn)."""
        tag = {"protocol": split.protocol, "split_name": split.name, "representation": rep}
        data = []
        for fold in split.folds:
            print(f"[classification] {split.name} / {rep} / {fold.name}: {len(fold.fit):,} fit, {len(fold.val):,} val", flush=True)
            x_fit, x_val, meta = builder.build(rep, fold.fit, fold.val)
            data.append((fold, x_fit, x_val, minority_classes(y[fold.fit], fold.labels)))
            out["folds"].append(tag | {"fold": fold.name} | meta | {"n_fit": len(fold.fit), "n_val": len(fold.val), "n_classes": len(fold.labels),
                                                                     "coverage": len(np.intersect1d(fold.labels, y[fold.val])) / len(fold.labels)})
        cv, proba = self._grid(data, [(m, prm) for m, c in models.items() for prm in grid(c)], y, models, tag)
        before, extra = select(cv), expansion(cv, models)
        if extra:
            print(f"[classification] {split.name} / {rep}: mở rộng lưới {[param_text(e[1]) for e in extra]}", flush=True)
            cv2, proba2 = self._grid(data, extra, y, models, tag)
            cv, proba = pd.concat([cv, cv2], ignore_index=True), proba | proba2
        best = select(cv)
        for m, k, added in {(m, k, prm[k]) for m, prm in extra for k in models[m]["expand_at_edge"] if prm[k] not in models[m]["grid"][k]}:
            out["grid_expansion"].append(tag | {"model": m, "param": k, "grid": models[m]["grid"][k], "edge": before[m][k], "added": added,
                                                "best_before": param_text(before[m]), "best_after": param_text(best[m]),
                                                "still_at_edge": k in at_edge(cv[cv.model == m], best[m])})
        del data
        out["cv_results"].append(cv)
        oof = {m: [(y[f.val], *proba[(m, param_text(best[m]), f.name)][::-1]) for f in split.folds]
               for m in models if m in self.params["calibration_models"]}  # [(y, proba, classes)] từng fold
        return cv, best, oof

    def _grid(self, data, jobs, y, models, tag):
        """Mọi (fold × ô lưới) chạy song song; trả (bảng kết quả, {(model, params, fold): (classes_, proba)})."""
        cal = set(self.params["calibration_models"])
        tasks = [(f, xf, xv, mino, m, prm) for f, xf, xv, mino in data for m, prm in jobs]
        r = joblib.Parallel(n_jobs=self.params["n_jobs"])(
            joblib.delayed(_fit_score)(m, prm, models[m], self.params["seed"], xf, y[f.fit], xv, y[f.val], f.labels, mino, m in cal)
            for f, xf, xv, mino, m, prm in tasks)
        rows = [tag | {"fold": t[0].name} | row for t, (row, _) in zip(tasks, r)]
        return pd.DataFrame(rows), {(t[4], param_text(t[5]), t[0].name): pr for t, (_, pr) in zip(tasks, r)}

    def _final(self, ctx, builder, split: SplitSpec, rep, y, models, best, oof, out):
        """Fit cấu hình đã chọn trên toàn bộ split-train; đánh giá outer validation trên C_train."""
        x_fit, x_val, meta = builder.build(rep, split.fit, split.val)
        yf, yv, labels = y[split.fit], y[split.val], split.labels
        minority = minority_classes(yf, labels)
        obs = np.intersect1d(labels, yv)
        tag = {"protocol": split.protocol, "split_name": split.name, "representation": rep}
        for m in models:
            est, info = fit_model(m, best[m], models[m], self.params["seed"], x_fit, yf)
            t0 = time.perf_counter()
            pv = est.predict(x_val)
            pred_s = time.perf_counter() - t0
            pt = est.predict(x_fit)
            sv, st = scores(yv, pv, labels, minority), scores(yf, pt, labels, minority)
            gap = scores(yf, pt, obs)["macro_f1"] - scores(yv, pv, obs)["macro_f1"]  # §6: G_F1,obs trên C_obs^val
            row = tag | {"model": m, "params": param_text(best[m]), **meta, "n_train": len(yf),
                         **{f"val_{k}": v for k, v in sv.items()}, **{f"train_{k}": v for k, v in st.items()},
                         "gap_f1_obs": gap, "predict_seconds": pred_s, **info}
            if hasattr(est, "predict_proba"):
                row["proba_sums_to_1"] = bool(np.allclose(est.predict_proba(x_val[:1000]).sum(1), 1, atol=1e-5))
            if m in oof:  # §5.3/§6: calibration Softmax trên outer validation; reliability cho donor (train-CV OOF + validation)
                pv_proba = est.predict_proba(x_val)
                row |= {f"val_{k}": v for k, v in calibration(yv, pv_proba, est.classes_).items()}
                if split.protocol == "donor":
                    nb = self.params["calibration_bins"]
                    out["reliability"] += [reliability([(yv, pv_proba, est.classes_)], nb).assign(**tag, model=m, source="donor validation"),
                                           reliability(oof[m], nb).assign(**tag, model=m, source="train-CV (OOF, donor CV)")]
            out["summary"].append(row)
            pc, cm = per_class(yv, pv, labels)
            out["per_class"].append(pc.assign(**tag, model=m))
            out["confusion"].append(cm.assign(**tag, model=m))
            if split.protocol in self.params["save_predictions_protocols"]:
                out["predictions_val"].append(pd.DataFrame({"cell_id": ctx.adata.obs_names[split.val].astype(str),
                                                            "true_cell_type": yv, "pred_cell_type": pv, **tag, "model": m}))
            path = ctx.out_dir / self.name / "models" / f"{split.name}__{rep}__{m}.joblib"
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(est, path)

    def _selected_folds(self, r) -> pd.DataFrame:
        """Các dòng cv_results (từng fold) của cấu hình đã chọn cho một dòng summary."""
        cv = self.res_cv
        return cv[(cv.split_name == r.split_name) & (cv.representation == r.representation) & (cv.model == r.model) & (cv.params == r.params)]

    def _overfitting(self, res):
        """§6: gắn cờ overfitting khi G_F1,obs outer ≥ ngưỡng VÀ fold-val thấp hơn fold-train (cùng chiều) ở ≥ 2/3 fold;
        thêm cột vào summary. Bảng `regularization`: train/CV theo từng mức tham số (phản ứng regularization, §6)."""
        s, self.res_cv = res.tables["summary"], res.tables["cv_results"]
        if s.empty:
            return
        th = self.params["overfitting"]
        cols = []
        for r in s.itertuples():
            f = self._selected_folds(r)
            need = math.ceil(th["fold_fraction"] * len(f))
            lower, big = int((f.gap_f1_obs > 0).sum()), int((f.gap_f1_obs >= th["gap"]).sum())
            cols.append({"cv_macro_f1_mean": f.macro_f1.mean(), "cv_macro_f1_sd": f.macro_f1.std(), "cv_train_macro_f1_mean": f.train_macro_f1.mean(),
                         "cv_gap_f1_obs_mean": f.gap_f1_obs.mean(), "n_folds": len(f), "n_folds_val_lower": lower, "n_folds_gap_ge_threshold": big,
                         "overfit_flag": r.model != "dummy" and r.gap_f1_obs >= th["gap"] and lower >= need})
        res.tables["summary"] = s = pd.concat([s, pd.DataFrame(cols)], axis=1)
        g = self.res_cv[self.res_cv.model != "dummy"].groupby(["protocol", "split_name", "representation", "model", "params"], sort=False)
        agg = {"cv_train_macro_f1": ("train_macro_f1", "mean"), "cv_macro_f1": ("macro_f1", "mean"), "cv_gap_f1_obs": ("gap_f1_obs", "mean"),
               "n_folds": ("fold", "size"), **({"cv_brier": ("brier", "mean"), "cv_log_loss": ("log_loss", "mean")} if "brier" in self.res_cv else {})}
        res.add_table("regularization", g.agg(**agg).reset_index())

    def _checks(self, res):
        s = res.tables["summary"]
        if s.empty:
            return
        res.add_check("Metric hữu hạn, Macro-F1 ∈ [0, 1]", bool(s.val_macro_f1.between(0, 1).all()), f"{len(s)} cấu hình")
        if "proba_sums_to_1" in s:
            lr = s[s.model == "logistic_regression"]
            res.add_check("Softmax–Logistic: predict_proba mỗi mẫu tổng = 1 (§5.3)", bool(lr.proba_sums_to_1.all()), f"{len(lr)} mô hình")
        nc = s[~s.converged.astype(bool)]
        res.add_check("Mô hình cuối hội tụ (sau tối đa 1 lần nhân đôi max_iter, §5.3)", nc.empty,
                      "; ".join(f"{r.split_name}/{r.representation}/{r.model}" for r in nc.itertuples()) or "tất cả hội tụ")
        cal = s[s.model.isin(self.params["calibration_models"])]
        if len(cal):
            res.add_check("Calibration Softmax: Brier/log-loss hữu hạn trên outer validation và mọi fold CV (§5.3, §6)",
                          bool(np.isfinite(cal[["val_brier", "val_log_loss"]].to_numpy()).all()
                               and np.isfinite(self.res_cv[self.res_cv.model.isin(self.params["calibration_models"])][["brier", "log_loss"]].to_numpy()).all()),
                          f"{len(cal)} mô hình; Brier validation {cal.val_brier.min():.3f}–{cal.val_brier.max():.3f}")
        rc = self.params["runtime_check"]
        slow = [f"{r.split_name}/{r.representation}/{r.model}: refit {r.fit_seconds:.0f}s vs median fold {med:.0f}s"
                for r in s[s.model != "dummy"].itertuples() for med in [self._selected_folds(r).fit_seconds.median()]
                if r.fit_seconds > max(rc["factor"] * med, rc["min_seconds"])]
        res.add_check(f"Thời gian refit không bất thường (≤ {rc['factor']} × median fit fold CV cùng cấu hình hoặc ≤ {rc['min_seconds']}s; I4)",
                      not slow, "; ".join(slow) or "không ô nào bất thường")
        dm = s[s.model == "dummy"].set_index(["split_name", "representation"]).val_macro_f1
        beat = s[s.model != "dummy"].apply(lambda r: r.val_macro_f1 > dm.get((r.split_name, r.representation), -1), axis=1)
        res.add_finding(f"{int(beat.sum())}/{len(beat)} cấu hình vượt baseline Dummy theo Macro-F1 validation (§5.3).")

    def _figures(self, res):
        s = res.tables["summary"]
        if s.empty:
            return
        col = {m: c for m, c in zip(MODEL_NAMES, [OKABE[i] for i in (7, 4, 2, 0, 5)])}
        for protocol, t in s.groupby("protocol"):
            labels = t.split_name + " / " + t.representation + " / " + t.model.map(MODEL_NAMES)
            fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.45 * len(t)), 7), sharex=True)
            for ax, c, yl in zip(axes, ("val_macro_f1", "gap_f1_obs"), ("Macro-F1 validation (C_train)", "G_F1,obs = train − val")):
                ax.bar(np.arange(len(t)), t[c], color=t.model.map(col))
                ax.set(ylabel=yl)
                ax.axhline(0, color="0.5", lw=0.8)
            axes[1].axhline(self.params["overfitting"]["gap"], color=OKABE[5], ls="--", lw=0.8)
            axes[1].set_xticks(np.arange(len(t)), labels, rotation=70, ha="right", fontsize=7)
            suptitle(fig, f"{protocol}: Macro-F1 validation và generalization gap", int(t.val_n_cells.iloc[0]), "outer validation")
            res.add_figure(f"macro_f1_gap_{protocol}", fig, "Trên: Macro-F1 outer validation trên C_train (không dùng để chọn siêu "
                                                            f"tham số). Dưới: G_F1,obs; đường đứt = ngưỡng cảnh báo {self.params['overfitting']['gap']} (§6).")
        d = s[s.protocol == "donor"]
        if d.empty:
            return
        b = d[d.model != "dummy"].sort_values("val_macro_f1").iloc[-1]
        cm = res.tables["confusion"]
        z = cm[(cm.protocol == "donor") & (cm.representation == b.representation) & (cm.model == b.model)]
        cls = list(pd.unique(z.true_cell_type))
        mat = z.pivot(index="true_cell_type", columns="pred_cell_type", values="row_normalized").reindex(index=cls, columns=cls)
        fig, ax = plt.subplots(figsize=(10, 9))
        im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set(xlabel="Dự đoán", ylabel="Nhãn thật", xticks=range(len(cls)), yticks=range(len(cls)), xticklabels=cls, yticklabels=cls)
        ax.tick_params(axis="x", rotation=90, labelsize=6)
        ax.tick_params(axis="y", labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Tỷ lệ theo hàng")
        suptitle(fig, f"Confusion matrix: {b.representation} / {MODEL_NAMES[b.model]}", int(b.val_n_cells), "donor validation 13272")
        res.add_figure("confusion_best_donor", fig, "Chuẩn hóa theo nhãn thật (đường chéo = recall); cấu hình có Macro-F1 donor "
                                                    "validation cao nhất; hàng rỗng = lớp vắng ở validation.")
        rel = res.tables["reliability"]
        for source, t in (rel.groupby("source") if not rel.empty else []):
            self._fig_reliability(res, t, source)

    def _fig_reliability(self, res, t, source):
        """§6: reliability one-vs-rest từng lớp (10 bin đều), một ô/lớp, một đường/biểu diễn; cỡ điểm ∝ log10 số mẫu/bin."""
        cls = sorted(t.cell_type.unique())
        reps = list(pd.unique(t.representation))
        nc = 6
        fig, axes = plt.subplots(math.ceil(len(cls) / nc), nc, figsize=(2.4 * nc, 2.3 * math.ceil(len(cls) / nc)), sharex=True, sharey=True)
        for ax, c in zip(axes.flat, cls):
            ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls="--")
            for k, r in enumerate(reps):
                g = t[(t.cell_type == c) & (t.representation == r)]
                ax.plot(g.mean_predicted, g.fraction_positive, "-o", color=OKABE[k], lw=1, ms=0, label=r)
                ax.scatter(g.mean_predicted, g.fraction_positive, s=4 * np.log10(g.n + 1) ** 2, color=OKABE[k], zorder=3)
            n_pos = int(t[t.cell_type == c].n_positive.max())
            ax.set_title(f"{c} (n+={n_pos:,})", fontsize=6)
            ax.tick_params(labelsize=6)
        for ax in axes.flat[len(cls):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=6)
        n = int(t.groupby(["representation", "cell_type"]).n.sum().max())
        suptitle(fig, f"Reliability Softmax–Logistic (one-vs-rest, 10 bin đều): {source}", n, "donor protocol")
        fig.supxlabel("Xác suất dự đoán trung bình trong bin")
        fig.supylabel("Tỷ lệ thực tế thuộc lớp")
        fig.tight_layout()
        name = "reliability_donor_val" if source.startswith("donor") else "reliability_donor_cv"
        res.add_figure(name, fig, f"Reliability diagram từng lớp C_train, cấu hình Softmax–Logistic đã chọn (theo class_weight đã chọn) "
                                  f"của mỗi biểu diễn; {source}; chỉ vẽ bin có mẫu, cỡ điểm ∝ log10(số mẫu/bin), số mẫu/bin trong "
                                  "`tables/reliability.csv`; n+ = số tế bào thật thuộc lớp. Đường chéo = calibration hoàn hảo; "
                                  "lớp vắng (n+ = 0) chỉ cho thấy xác suất gán nhầm.")

    def _interpret(self, res):
        s = res.tables["summary"]
        if s.empty:
            return
        for (protocol, rep), t in s.groupby(["protocol", "representation"]):
            q = t.groupby("model").val_macro_f1.mean().sort_values(ascending=False)
            res.add_finding(f"{protocol} / {rep}: Macro-F1 validation " + ", ".join(f"{MODEL_NAMES[m]} {v:.3f}" for m, v in q.items())
                            + f"; coverage {t.val_coverage.iloc[0]:.0%}.")
        self._interpret_folds(res, s)
        self._interpret_calibration(res, s)
        ge = res.tables["grid_expansion"]
        for r in ge.itertuples():
            res.add_finding(f"Mở rộng lưới (§5.3) {r.split_name}/{r.representation}/{MODEL_NAMES[r.model]}: {r.param} = {r.edge:g} ở biên "
                            f"{r.grid} → thêm {r.added:g}; chọn {r.best_after}" + (" — vẫn ở biên: giới hạn tìm kiếm, không mở rộng tiếp." if r.still_at_edge else "."))
        th = self.params["overfitting"]
        hi = s[(s.model != "dummy") & (s.gap_f1_obs >= th["gap"])]
        fl = s[s.overfit_flag]
        res.add_interpretation(f"{len(hi)}/{int((s.model != 'dummy').sum())} cấu hình có G_F1,obs ≥ {th['gap']} (ngưỡng cảnh báo §6); "
                               f"{len(fl)} cấu hình bị GẮN CỜ overfitting theo §6 (gap outer ≥ {th['gap']} và fold-val thấp hơn fold-train ở "
                               f"≥ 2/3 fold): " + (", ".join(f"{r.split_name}/{r.representation}/{MODEL_NAMES[r.model]} (gap {r.gap_f1_obs:.2f}, "
                                                             f"{r.n_folds_val_lower}/{r.n_folds} fold, gap fold TB {r.cv_gap_f1_obs_mean:.2f})" for r in fl.itertuples()) or "không có")
                               + ". Mức 0,05 là ngưỡng vận hành, không phải kiểm định; random split còn chịu ảnh hưởng chung donor (§6).")
        reg = res.tables["regularization"]
        for r in fl[fl.model.isin([m for m, c in self.params["models"].items() if c.get("expand_at_edge")])].itertuples():
            best = json.loads(r.params)
            t = reg[(reg.split_name == r.split_name) & (reg.representation == r.representation) & (reg.model == r.model)]
            ks = self.params["models"][r.model]["expand_at_edge"]
            t = t[[all(json.loads(q).get(k) == v for k, v in best.items() if k not in ks) for q in t.params]]
            t = t.iloc[np.argsort([json.loads(q)[next(iter(ks))] for q in t.params])]  # theo mức tham số regularization
            res.add_finding(f"Phản ứng regularization (§6) {r.split_name}/{r.representation}/{MODEL_NAMES[r.model]}: train-CV / CV theo mức "
                            + "; ".join(f"{q} → {x.cv_train_macro_f1:.3f} / {x.cv_macro_f1:.3f}" for q, x in zip(t.params, t.itertuples())) + ".")
        if "totalvi" in set(s.representation):
            res.add_interpretation("totalVI chỉ chạy giao thức donor: encoder học (không nhãn) trên cả 7 donor train, nên tế bào fold-validation của "
                                   "donor CV đã được encoder thấy — điểm CV totalVI có thể lạc quan hơn raw/PCA fit lại theo fold (hạn chế đã công bố); "
                                   "outer donor validation 13272 không bị ảnh hưởng (chỉ đi qua encoder cố định).")
        res.add_interpretation("Random split dùng lại donor cho cả train và validation nên điểm thường lạc quan hơn donor split; "
                               "chênh lệch có thể do dịch chuyển phân bố donor/site, không chỉ overfitting (§6). Hai giao thức báo cáo riêng.")

    def _interpret_folds(self, res, s):
        """§6: kết quả từng fold donor CV của cấu hình đã chọn (Macro-F1, coverage, cỡ fold) + mean ± SD."""
        f, rows = res.tables["folds"], []
        for r in s[(s.protocol == "donor") & (s.model != "dummy")].itertuples():
            t = self._selected_folds(r).merge(f[["split_name", "representation", "fold", "n_fit", "n_val", "n_classes", "coverage"]]
                                              .rename(columns={"coverage": "fold_coverage"}), on=["split_name", "representation", "fold"])
            rows.append(t)
            res.add_finding(f"Donor CV {r.representation} / {MODEL_NAMES[r.model]} {r.params}: " + "; ".join(
                f"{x.fold} {x.macro_f1:.3f} (train {x.train_macro_f1:.3f}, val n = {x.n_val:,}, {x.n_classes} lớp, coverage {x.fold_coverage:.0%})"
                for x in t.itertuples()) + f" → {t.macro_f1.mean():.3f} ± {t.macro_f1.std():.3f}.")
        if rows:
            res.add_table("donor_cv_selected", pd.concat(rows, ignore_index=True)[
                ["representation", "model", "params", "fold", "n_fit", "n_val", "n_classes", "fold_coverage", "macro_f1", "macro_f1_observed",
                 "train_macro_f1", "gap_f1_obs", "minority_recall", "fit_seconds"]])

    def _interpret_calibration(self, res, s):
        cal = s[s.model.isin(self.params["calibration_models"])]
        if cal.empty:
            return
        for r in cal.itertuples():
            f = self._selected_folds(r)
            res.add_finding(f"Calibration {r.split_name}/{r.representation} Softmax {r.params}: train-CV Brier {f.brier.mean():.3f} ± {f.brier.std():.3f}, "
                            f"log-loss {f.log_loss.mean():.3f} ± {f.log_loss.std():.3f}; outer validation Brier {r.val_brier:.3f}, log-loss {r.val_log_loss:.3f}.")
        bal = cal[cal.params.str.contains('"balanced"')]
        res.add_interpretation(f"{len(bal)}/{len(cal)} cấu hình Softmax được chọn dùng class_weight=balanced: xác suất bị kéo về phía lớp ít mẫu, "
                               "không đọc như tần suất tự nhiên (§5.3); xem reliability từng lớp. Đây là đánh giá calibration, không fit calibrator (§6).")
