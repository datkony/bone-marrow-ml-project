"""
Bước phân loại Hồi quy Logistic và MLP theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.3, §6, Bảng 3.

- Fit trên train/fold-train; outer validation chỉ để báo cáo.
- Chọn d chung cho PCA/totalVI bằng Macro-F1 của Logistic Regression trên GroupKFold donor train.
- Chọn siêu tham số trong train: GroupKFold (donor) hoặc các fold CV có sẵn của random split.
- Không mở donor test 28045.
- Lưu metric, per-class, confusion matrix, dự đoán validation, learning curve, chi phí và mô hình đã fit.
"""

from __future__ import annotations

import gc
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import f1_score

from src.classification.data import SplitSpec, build_splits, encode_labels, load_assignments
from src.classification.models import MODEL_NAMES, fit_model, grid, make_model, metrics_detail, param_text
from src.classification.representations import RepresentationBuilder
from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep
from src.eda.plots import OKABE, suptitle
from src.preprocessing.pipeline import ASSIGNMENTS

CONFIG = ROOT / "configs" / "classification.yaml"
PREP_CONFIG = ROOT / "configs" / "preprocessing.yaml"
PCA_CONFIG = ROOT / "configs" / "pca.yaml"
TOTALVI_CONFIG = ROOT / "configs" / "totalvi.yaml"
PCA_EMB = ROOT / "results" / "reduction" / "pca" / "embeddings" / "pca.npz"


def _d(value):
    return "" if value is None else int(value)


class ClassificationStep(EDAStep):
    name = "classification"
    title = "Phân loại: Hồi quy Logistic và MLP (raw / PCA / totalVI)"
    default_params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["classification"]
    depends = [
        ASSIGNMENTS, CONFIG, PREP_CONFIG, PCA_CONFIG, TOTALVI_CONFIG, PCA_EMB,
        ROOT / "src" / "classification" / "data.py", ROOT / "src" / "classification" / "models.py",
        ROOT / "src" / "classification" / "representations.py",
        ROOT / "src" / "preprocessing" / "pipeline.py", ROOT / "src" / "reduction" / "pca.py",
        ROOT / "src" / "totalvi" / "encoder.py",
        *[ROOT / "results" / "reduction" / "totalvi" / "embeddings" / f"d{d}.npz"
          for d in yaml.safe_load(TOTALVI_CONFIG.read_text(encoding="utf-8"))["totalvi"]["n_latent"]],
    ]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        a = load_assignments(ctx)
        y, le, scope = encode_labels(ctx, a)
        splits = build_splits(a, p)
        prep_cfg = yaml.safe_load(PREP_CONFIG.read_text(encoding="utf-8"))["preprocessing"]
        pca_cfg = yaml.safe_load(PCA_CONFIG.read_text(encoding="utf-8"))["pca"]
        builder = RepresentationBuilder(ctx, prep_cfg, pca_cfg, p["dimensions"], p.get("standardize_latent", True))

        reps = list(p["representations"])
        available = [r for r in reps if builder.available(r)]
        missing = [r for r in reps if r not in available]
        if missing:
            res.add_finding("Bỏ qua biểu diễn chưa có artifact: " + ", ".join(missing)
                            + " (cần chạy totalVI với đúng các d trong configs/classification.yaml trước).")
        if not available:
            raise RuntimeError("Không có biểu diễn nào để chạy phân loại")

        self._check_scope(res, ctx, a, splits)
        res.add_table("class_mapping", pd.DataFrame({"label": np.arange(len(le.classes_)), "cell_type": le.classes_}))
        res.add_table("skipped_representations", pd.DataFrame({"representation": missing}))

        selected_d, dim_table = self._select_dimension(res, builder, available, y, splits)
        if len(dim_table):
            res.add_table("dimension_selection", dim_table)
        res.add_finding(f"d chung cho PCA/totalVI: {selected_d if selected_d is not None else 'không áp dụng'}"
                        f" (chọn bằng Macro-F1 Logistic Regression trên GroupKFold donor train).")

        summaries, per_class, confusions, cv_all, preds, curves, costs = [], [], [], [], [], [], []
        best_params: dict[tuple, dict] = {}
        model_cfgs = {m: c for m, c in p["models"].items() if c.get("enabled", True)}
        model_names = list(model_cfgs)

        for split in splits:
            self._check_split(res, split)
            for rep in available:
                d_rep = None if rep == "raw" else selected_d
                if rep == "totalvi" and d_rep is None:
                    continue
                if not builder.covers(rep, np.concatenate([split.fit, split.val])):
                    res.add_finding(f"{split.name}: bỏ qua totalVI vì embedding hiện có chưa phủ đủ tế bào của split "
                                    "(cần encode thêm bằng encoder cố định; xem docs/classification.md).")
                    continue
                t_rep = time.perf_counter()
                print(f"[classification] {split.name} / {rep}: tuning trên {len(split.folds)} fold ...", flush=True)
                cv_rows, best = self._tune_rep(res, builder, split, rep, d_rep, y, model_cfgs)
                cv_all += cv_rows
                for m, params in best.items():
                    best_params[(split.name, rep, m)] = params
                final_rep = builder.build(rep, split.fit, split.val, d_rep)
                x_fit, x_val = final_rep.take(d_rep) if rep == "pca" else (final_rep.x_fit, final_rep.x_val)
                for m in model_names:
                    params = best_params[(split.name, rep, m)]
                    est, met = fit_model(m, params, model_cfgs[m], p["seed"], x_fit, y[split.fit], x_val, y[split.val],
                                         x_fit, y[split.fit])
                    tag = f"{split.name}__{rep}__{m}"
                    model_path = ctx.out_dir / self.name / "models" / f"{tag}.joblib"
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(est, model_path)
                    pred = est.predict(x_val)
                    top = np.max(est.predict_proba(x_val), axis=1) if hasattr(est, "predict_proba") else np.nan
                    if split.protocol in p.get("save_predictions_protocols", ["donor"]):
                        preds.append(pd.DataFrame({
                            "cell_id": ctx.adata.obs_names[split.val].astype(str), "true_cell_type": le.inverse_transform(y[split.val]),
                            "pred_cell_type": le.inverse_transform(pred), "top_probability": top,
                            "protocol": split.protocol, "split": split.name, "representation": rep,
                            "model": m, "selected_d": _d(d_rep),
                        }))
                    sm, pc, cm = metrics_detail(y[split.val], pred, np.arange(len(le.classes_)), le.classes_,
                                                "val", x_val.shape[1], d_rep)
                    pc = pc.assign(protocol=split.protocol, split_name=split.name, representation=rep, model=m)
                    sm.update({"protocol": split.protocol, "split_name": split.name, "representation": rep,
                               "model": m, "model_label": MODEL_NAMES[m], "params": param_text(params),
                               "n_train": int(len(split.fit)), "n_val": int(len(split.val)),
                               "train_macro_f1": met["train_macro_f1"], "train_accuracy": met["train_accuracy"],
                               "val_macro_f1": sm["macro_f1"], "val_accuracy": sm["accuracy"],
                               "generalization_gap_macro_f1": met["train_macro_f1"] - sm["macro_f1"],
                               "generalization_gap_accuracy": met["train_accuracy"] - sm["accuracy"],
                               "fit_seconds": met["fit_seconds"], "predict_seconds": met["predict_seconds"],
                               "peak_python_mb": met["peak_python_mb"], "n_iter": met["n_iter"],
                               "model_path": model_path.relative_to(ROOT).as_posix()})
                    summaries.append(sm)
                    per_class.append(pc)
                    cm = cm.assign(protocol=split.protocol, split_name=split.name, representation=rep, model=m)
                    confusions.append(cm)
                    # Metric trên train để báo cáo gap; dự đoán train không lưu để tránh bảng quá lớn.
                    pred_tr = est.predict(x_fit)
                    sm_tr, pc_tr, _ = metrics_detail(y[split.fit], pred_tr, np.arange(len(le.classes_)), le.classes_,
                                                     "train", x_fit.shape[1], d_rep)
                    pc_tr = pc_tr.assign(protocol=split.protocol, split_name=split.name, representation=rep, model=m)
                    summaries.append({**sm, **{k: sm_tr[k] for k in ("macro_f1", "weighted_f1", "accuracy", "n_cells")},
                                      "split": "train", "val_macro_f1": np.nan, "val_accuracy": np.nan})
                    per_class.append(pc_tr)
                    costs.append({"protocol": split.protocol, "split_name": split.name, "representation": rep,
                                  "model": m, "params": param_text(params), "n_features": x_fit.shape[1],
                                  "n_train": len(split.fit), "fit_seconds": met["fit_seconds"],
                                  "predict_seconds": met["predict_seconds"], "peak_python_mb": met["peak_python_mb"]})
                    if p.get("learning_curve", {}).get("enabled") and split.protocol in p["learning_curve"].get("protocols", []):
                        curves += self._learning_curve(p, m, params, met, x_fit, y[split.fit], x_val, y[split.val],
                                                       split, rep, d_rep)
                res.add_finding(f"{split.name} / {rep}: xong {time.perf_counter() - t_rep:.1f}s; "
                                f"d={_d(d_rep) if d_rep is not None else 'raw'}; "
                                f"best " + ", ".join(f"{MODEL_NAMES[m]}: {best[m]}" for m in model_names) + ".")
                del final_rep, x_fit, x_val
                gc.collect()

        self._tables(res, summaries, per_class, confusions, cv_all, preds, curves, costs)
        self._figures(res)
        self._interpret(res)
        return res

    # ------------------------------------------------------------------ split & dimension
    def _check_scope(self, res, ctx, a, splits):
        test = set(ctx.donor[(a["donor_part"] == "test").to_numpy()].astype(str))
        donor_splits = [s for s in splits if s.protocol == "donor"]
        used = set()
        for s in donor_splits:
            used |= set(ctx.donor.iloc[s.fit].astype(str)) | set(ctx.donor.iloc[s.val].astype(str))
        res.add_check("Split donor không dùng donor test 28045 (§6)", not (used & test),
                      f"test={sorted(test)}; dùng={sorted(used)}")
        res.add_check("Mọi split có train và validation khác rỗng", all(len(s.fit) and len(s.val) for s in splits),
                      f"{len(splits)} split")

    def _check_split(self, res, split: SplitSpec):
        res.add_check(f"{split.name}: train/validation không giao nhau", len(np.intersect1d(split.fit, split.val)) == 0,
                      f"train {len(split.fit):,}, val {len(split.val):,}")
        if split.folds:
            ok = all(len(np.intersect1d(f.fit, f.val)) == 0 and len(f.val) for f in split.folds)
            res.add_check(f"{split.name}: các fold CV trong train không giao nhau", ok,
                          f"{len(split.folds)} fold")

    def _select_dimension(self, res, builder, reps, y, splits):
        """Chọn một d chung cho PCA/totalVI bằng Macro-F1 LR trên GroupKFold donor train.

        Với PCA, mỗi fold fit lại Preprocessor + PCA trên fold-train. Với totalVI, dùng encoder cố định
        (artifact donor split) và cùng hàng fold; đây là hạn chế đã ghi trong docs/classification.md.
        """
        cfg = self.params.get("dimension_selection", {})
        fixed = cfg.get("fixed")
        dims = sorted(set(int(d) for d in self.params["dimensions"]))
        if fixed is not None:
            return int(fixed), pd.DataFrame({"representation": ["fixed"], "d": [int(fixed)], "val_macro_f1": [np.nan]})
        donor = next((s for s in splits if s.protocol == "donor"), None)
        if donor is None or not ({"pca", "totalvi"} & set(reps)):
            return None, pd.DataFrame()
        rows = []
        lr = cfg.get("logistic_regression", {"C": 1.0, "class_weight": "balanced"})
        common = cfg.get("common", {"max_iter": 150, "solver": "lbfgs", "tol": 1e-3})
        for rep in [r for r in reps if r in ("pca", "totalvi")]:
            for fold in donor.folds:
                full = builder.build(rep, fold.fit, fold.val, None if rep == "pca" else dims[0]) if rep == "pca" else None
                for d in dims:
                    if rep == "pca":
                        x_fit, x_val = full.take(d)
                    else:
                        r = builder.build(rep, fold.fit, fold.val, d)
                        x_fit, x_val = r.x_fit, r.x_val
                        del r
                    est = make_model("logistic_regression", {"C": lr["C"], "class_weight": lr.get("class_weight")},
                                     self.params["seed"], common)
                    est.fit(x_fit, y[fold.fit])
                    pred = est.predict(x_val)
                    rows.append({"representation": rep, "fold": fold.name, "d": d,
                                 "val_macro_f1": float(f1_score(y[fold.val], pred, average="macro", zero_division=0))})
                del full
                gc.collect()
        if not rows:
            return None, pd.DataFrame()
        t = pd.DataFrame(rows)
        agg = (t.groupby(["representation", "d"]).val_macro_f1.agg(["mean", "std", "count"])
               .reset_index().rename(columns={"mean": "val_macro_f1_mean", "std": "val_macro_f1_std", "count": "n_folds"}))
        # Một d chung: trung bình trên các biểu diễn tiềm ẩn có mặt (PCA, và totalVI nếu có).
        combined = (t.groupby("d").val_macro_f1.agg(["mean", "std", "count"]).reset_index()
                    .rename(columns={"mean": "val_macro_f1_mean", "std": "val_macro_f1_std", "count": "n_folds"})
                    .assign(representation="combined"))
        t2 = pd.concat([agg, combined], ignore_index=True)
        combined = combined.sort_values("val_macro_f1_mean", ascending=False)
        best_d = int(combined.iloc[0]["d"])
        res.add_finding("Chọn d: " + ", ".join(
            f"d={int(r.d)} {r.representation}={r.val_macro_f1_mean:.4f}" for r in t2.sort_values(["representation", "d"]).itertuples())
            + f" → d={best_d}.")
        return best_d, t2

    # ------------------------------------------------------------------ tuning / learning curve
    def _tune_rep(self, res, builder, split: SplitSpec, rep: str, d: int | None, y: np.ndarray, model_cfgs: dict):
        """Chạy lưới trên các fold CV trong train; trả rows và cấu hình tốt nhất từng model."""
        rows = []
        for fold in split.folds:
            r = builder.build(rep, fold.fit, fold.val, d)
            x_fit, x_val = r.take(d) if rep == "pca" else (r.x_fit, r.x_val)
            for m, mc in model_cfgs.items():
                for params in grid(m, mc):
                    _, met = fit_model(m, params, mc, self.params["seed"], x_fit, y[fold.fit], x_val, y[fold.val])
                    rows.append({"protocol": split.protocol, "split_name": split.name, "representation": rep,
                                 "d": _d(d), "model": m, "params": param_text(params), "fold": fold.name,
                                 "val_macro_f1": met["val_macro_f1"], "val_accuracy": met["val_accuracy"],
                                 "fit_seconds": met["fit_seconds"], "n_iter": met["n_iter"]})
            del r, x_fit, x_val
            gc.collect()
        cv = pd.DataFrame(rows)
        best = {}
        for m in model_cfgs:
            t = cv[cv.model == m].groupby("params").val_macro_f1.agg(["mean", "std", "count"]).reset_index()
            # Ưu tiên mean cao; cùng mean thì std thấp hơn (độ ổn định giữa fold).
            t = t.sort_values(["mean", "std"], ascending=[False, True])
            best[m] = json.loads(t.iloc[0]["params"])
        return rows, best

    def _learning_curve(self, p, model, params, met, x_fit, y_fit, x_val, y_val, split, rep, d):
        rows = []
        for frac in p["learning_curve"].get("train_sizes", [0.1, 0.25, 0.5, 0.75, 1.0]):
            sub = np.arange(len(x_fit)) if frac >= 1 else None
            if sub is None:
                # train_subsample nhận chỉ số tuyệt đối; ở đây dùng chỉ số tương đối trong x_fit.
                from sklearn.model_selection import train_test_split
                take, _ = train_test_split(np.arange(len(x_fit)), train_size=float(frac), stratify=y_fit,
                                           random_state=self.params["seed"])
                sub = np.sort(take)
            est, m2 = fit_model(model, params, self.params["models"][model], self.params["seed"],
                                x_fit[sub], y_fit[sub], x_val, y_val)
            rows.append({"protocol": split.protocol, "split_name": split.name, "representation": rep,
                         "model": model, "d": _d(d), "train_fraction": float(frac), "n_train": int(len(sub)),
                         "val_macro_f1": m2["val_macro_f1"], "val_accuracy": m2["val_accuracy"],
                         "fit_seconds": m2["fit_seconds"]})
        return rows

    # ------------------------------------------------------------------ outputs
    def _tables(self, res, summaries, per_class, confusions, cv_all, preds, curves, costs):
        s = pd.DataFrame(summaries)
        # Dòng train và val cùng một cấu hình; đưa val lên trước, nhưng giữ cả hai để tính gap.
        res.add_table("summary", s.sort_values(["protocol", "split_name", "representation", "model", "split"]))
        res.add_table("per_class", pd.concat(per_class, ignore_index=True) if per_class else pd.DataFrame())
        res.add_table("confusion", pd.concat(confusions, ignore_index=True) if confusions else pd.DataFrame())
        res.add_table("cv_results", pd.DataFrame(cv_all))
        res.add_table("predictions_val", pd.concat(preds, ignore_index=True) if preds else pd.DataFrame())
        res.add_table("learning_curve", pd.DataFrame(curves))
        res.add_table("cost", pd.DataFrame(costs))

    def _figures(self, res):
        s = res.tables["summary"]
        v = s[s.split == "val"].copy()
        if v.empty:
            return
        # 1) Macro-F1 validation.
        labels = v.protocol + " / " + v.representation + " / " + v.model
        fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(labels)), 4.2))
        col = [OKABE[0] if m == "logistic_regression" else OKABE[4] for m in v.model]
        ax.bar(np.arange(len(v)), v.val_macro_f1, color=col)
        ax.set_xticks(np.arange(len(v)), labels, rotation=60, ha="right", fontsize=7)
        ax.set(ylabel="Macro-F1 validation", ylim=(0, 1))
        ax.axhline(0, color="0.5", lw=0.8)
        suptitle(fig, "Macro-F1 validation theo protocol / biểu diễn / mô hình", int(v.n_val.sum()), "outer validation")
        res.add_figure("macro_f1_validation", fig, "Cột là Macro-F1 trên outer validation; không dùng để chọn siêu tham số.")

        # 2) Generalization gap.
        fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(labels)), 4.0))
        col = [OKABE[0] if m == "logistic_regression" else OKABE[4] for m in v.model]
        ax.bar(np.arange(len(v)), v.generalization_gap_macro_f1, color=col)
        ax.set_xticks(np.arange(len(v)), labels, rotation=60, ha="right", fontsize=7)
        ax.set(ylabel="Macro-F1 train − validation")
        ax.axhline(0, color="0.5", lw=0.8)
        suptitle(fig, "Generalization gap (Macro-F1)", int(v.n_val.sum()), "outer validation")
        res.add_figure("generalization_gap", fig, "Gap càng lớn càng gợi ý quá khớp; so sánh trong cùng protocol.")

        # 3) Per-class F1 trên donor validation.
        pc = res.tables["per_class"]
        donor = pc[(pc.split == "val") & (pc.get("protocol", "") == "donor")] if "protocol" in pc else pd.DataFrame()
        if len(donor):
            m = donor.pivot_table(index=["representation", "model"], columns="cell_type", values="f1_score")
            fig, ax = plt.subplots(figsize=(16, max(2.5, 0.55 * len(m))))
            im = ax.imshow(m.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set(xticks=range(m.shape[1]), xticklabels=m.columns)
            ax.set(yticks=range(len(m)), yticklabels=[" / ".join(x) for x in m.index])
            ax.tick_params(axis="x", rotation=90, labelsize=6)
            ax.tick_params(axis="y", labelsize=7)
            suptitle(fig, "F1 từng lớp trên donor validation", int(donor.support.sum()), "donor")
            res.add_figure("per_class_f1_donor", fig, "F1 theo lớp; hàng là biểu diễn / mô hình, cột là 33 lớp.")

        # 4) Confusion matrix của cấu hình donor tốt nhất.
        cm = res.tables["confusion"]
        dcm = cm[(cm.split_name == "donor_7_1_1") & (cm.protocol == "donor")]
        if len(dcm):
            best = v[v.protocol == "donor"].sort_values("val_macro_f1", ascending=False).iloc[0]
            z = dcm[(dcm.representation == best.representation) & (dcm.model == best.model)]
            classes = list(pd.unique(z.true_cell_type))
            mat = z.pivot(index="true_cell_type", columns="pred_cell_type", values="row_normalized").reindex(
                index=classes, columns=classes).fillna(0).to_numpy()
            fig, ax = plt.subplots(figsize=(10, 9))
            im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
            ax.set(xlabel="Dự đoán", ylabel="Nhãn thật", xticks=range(len(classes)), yticks=range(len(classes)),
                   xticklabels=classes, yticklabels=classes)
            ax.tick_params(axis="x", rotation=90, labelsize=6)
            ax.tick_params(axis="y", labelsize=6)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Tỷ lệ theo hàng")
            suptitle(fig, f"Confusion matrix: {best.representation} / {best.model}", int(best.n_val), "donor validation")
            res.add_figure("confusion_best_donor", fig, "Chuẩn hóa theo nhãn thật; đường chéo là recall.")

        # 5) Learning curve.
        lc = res.tables["learning_curve"]
        if len(lc):
            fig, axes = plt.subplots(1, max(1, lc.representation.nunique()), figsize=(4.5 * max(1, lc.representation.nunique()), 3.8),
                                     squeeze=False)
            for ax, (rep, t) in zip(axes[0], lc.groupby("representation")):
                for m, q in t.groupby("model"):
                    ax.plot(q.train_fraction, q.val_macro_f1, "o-", label=MODEL_NAMES.get(m, m),
                            color=OKABE[0] if m == "logistic_regression" else OKABE[4])
                ax.set(title=rep, xlabel="Tỷ lệ train dùng để fit", ylabel="Macro-F1 validation", ylim=(0, 1))
                ax.legend(fontsize=7)
            suptitle(fig, "Learning curve trên donor", int(lc.n_train.max()), "donor")
            res.add_figure("learning_curve", fig, "Điểm validation khi tăng dần số mẫu train (siêu tham số đã khóa).")

        # 6) Chọn d.
        dim = res.tables.get("dimension_selection", pd.DataFrame())
        if len(dim) and "val_macro_f1_mean" in dim:
            q = dim[dim.representation != "combined"]
            if len(q):
                fig, ax = plt.subplots(figsize=(6, 3.8))
                for (rep, t), c in zip(q.groupby("representation"), OKABE):
                    ax.plot(t.d, t.val_macro_f1_mean, "o-", label=rep, color=c)
                ax.set(xlabel="d", ylabel="Macro-F1 trung bình trên fold", ylim=(0, 1))
                ax.legend(fontsize=8)
                suptitle(fig, "Chọn d cho PCA/totalVI", int(dim.n_folds.max()), "GroupKFold donor train")
                res.add_figure("dimension_selection", fig, "Macro-F1 của Logistic Regression theo d trên các fold donor.")

    def _interpret(self, res):
        s = res.tables["summary"]
        v = s[s.split == "val"]
        if v.empty:
            return
        best = v.sort_values("val_macro_f1", ascending=False).iloc[0]
        res.add_finding(f"Macro-F1 validation cao nhất: {best.val_macro_f1:.4f} ({best.protocol}/{best.split_name}, "
                        f"{best.representation}, {best.model}, d={best.selected_d}).")
        for protocol, t in v.groupby("protocol"):
            q = t.sort_values("val_macro_f1", ascending=False)
            res.add_interpretation(f"{protocol}: tốt nhất {q.iloc[0].model} trên {q.iloc[0].representation} "
                                   f"({q.iloc[0].val_macro_f1:.4f}); gap Macro-F1 train−val trung bình "
                                   f"{t.generalization_gap_macro_f1.mean():.3f}.")
        res.add_interpretation("Random split dùng lại donor cho cả train và validation nên điểm thường lạc quan hơn donor split; "
                               "chênh lệch phản ánh cả dịch chuyển donor/site, không chỉ overfitting (§6).")
        res.add_interpretation("MLP có early stopping trên validation nội bộ của train (10%), không dùng outer validation; "
                               "Logistic Regression dùng L2 với C và trọng số lớp chọn bằng CV trong train.")
