"""
Kiểm tra độ nhạy theo Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.1 (và §5.3 cho phạm vi A/B); cấu hình
configs/sensitivity.yaml; lý thuyết docs/preprocessing_sensitivity.md, docs/modality_weighting.md.

- `PreprocessingSensitivityStep`: HVG 1.000/3.000, CLR pseudocount 0,5/2, target_sum 5.000/20.000, mỗi lần đổi một yếu
  tố quanh baseline (2.000 / 1 / 10.000); ma trận P đặc trưng + Softmax–Logistic siêu tham số cố định.
- `ModalityWeightingStep`: A (ghép hai khối z-score) vs B (mỗi khối × 1/sqrt(Tr Σ̂_train)); PCA-90 + Softmax–Logistic.
- `PCADimensionStep` (§5.2): PCA-80/90/95 (trọng số khối đã khóa) + Softmax–Logistic; giữ PCA-90 trừ khi mức khác cải thiện.
Chung: 3 fold donor CV trong 7 donor train, tập lớp C^(f)_train, seed 30; HVG, chuẩn hóa, scaler, trọng số, PCA chỉ fit
trên fold-train. Không đọc donor validation 13272 lẫn donor test 28045.
"""

from __future__ import annotations

import json
import math
import time
from itertools import combinations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from src.classification.data import build_splits, load_assignments
from src.classification.models import fit_model, minority_classes, param_text, per_class, scores
from src.eda.base import ROOT, TRAIN_DONORS, EDAContext, EDAResult, EDAStep, clr, lognorm
from src.eda.plots import GREY, OKABE, heatmap_text, suptitle
from src.preprocessing.pipeline import ASSIGNMENTS, Preprocessor
from src.reduction.pca import modality_weights

CONFIG = ROOT / "configs" / "sensitivity.yaml"
CLS_CONFIG = ROOT / "configs" / "classification.yaml"
PREP_CONFIG = ROOT / "configs" / "preprocessing.yaml"
PCA_CONFIG = ROOT / "configs" / "pca.yaml"
CLS_TABLES = ROOT / "results" / "classification" / "tables"
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["sensitivity"]
COMMON = {k: v for k, v in CFG.items() if k != "preprocessing"}
DEPENDS = [ASSIGNMENTS, CLS_CONFIG, PREP_CONFIG, PCA_CONFIG, CLS_TABLES / "summary.csv", CLS_TABLES / "cv_results.csv",
           ROOT / "src" / "preprocessing" / "pipeline.py", ROOT / "src" / "reduction" / "pca.py",
           *(ROOT / "src" / "classification").glob("*.py")]


def _yaml(path, key):
    return yaml.safe_load(path.read_text(encoding="utf-8"))[key]


class SensitivityPreprocessor(Preprocessor):
    """`Preprocessor` + pseudocount c của CLR. clr(x/c) = log(x+c) − mean log(x+c) (hằng log c triệt tiêu), nên c = 1
    cho đúng từng bit kết quả của `Preprocessor` gốc."""

    def __init__(self, pseudocount: float = 1.0, **kw):
        super().__init__(**kw)
        self.pseudocount = pseudocount

    def _unscaled(self, ctx, rows, logn=None) -> np.ndarray:
        logn = lognorm(ctx.counts_gex[rows], self.target_sum) if logn is None else logn
        return np.hstack([logn[:, self.hvg].toarray(), clr(ctx.counts_adt[rows] / self.pseudocount)]).astype(np.float32)


def donor_folds(ctx: EDAContext):
    """3 fold donor CV trong 7 donor train, tập lớp C^(f)_train (đúng như bước classification)."""
    return build_splits(ctx, load_assignments(ctx), {"protocols": ["donor"]})[0].folds


def fixed_params(p: dict, rep: str) -> tuple[dict, str]:
    """Siêu tham số Softmax–Logistic bước classification đã chọn bằng CV (donor / rep); chưa có thì fallback."""
    path = CLS_TABLES / "summary.csv"
    if path.exists():
        s = pd.read_csv(path)
        r = s[(s.protocol == "donor") & (s.representation == rep) & (s.model == p["model"])]
        if len(r):
            return json.loads(r.params.iloc[0]), f"cấu hình bước classification chọn bằng CV (donor / {rep})"
    return p["fallback_params"], f"FALLBACK (chưa có {path.relative_to(ROOT).as_posix()})"


def _evaluate(model, params, mcfg, seed, xf, yf, xv, yv, labels):
    """Fit một biến thể trên fold-train, đánh giá fold-val: scores §6 + recall từng lớp."""
    est, info = fit_model(model, params, mcfg, seed, xf, yf)
    t0 = time.perf_counter()
    pred = est.predict(xv)
    info["predict_seconds"] = time.perf_counter() - t0
    return scores(yv, pred, labels, minority_classes(yf, labels)) | info, per_class(yv, pred, labels)[0]


def fit_all(p: dict, params: dict, jobs: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]):
    """jobs = [(tag, X_fit, y_fit, X_val, y_val, labels)] → (bảng metric, bảng recall từng lớp); chạy song song."""
    mcfg = _yaml(CLS_CONFIG, "classification")["models"][p["model"]]
    out = joblib.Parallel(n_jobs=p["n_jobs"])(joblib.delayed(_evaluate)(p["model"], params, mcfg, p["seed"], *j[1:]) for j in jobs)
    return [j[0] | s for j, (s, _) in zip(jobs, out)], [pc.assign(**j[0]) for j, (_, pc) in zip(jobs, out)]


def verdict(d: pd.DataFrame, th: dict) -> str:
    """§5.1: cải thiện nhất quán = ΔMacro-F1 ≥ 0,01 ở ≥ 2/3 fold, không fold nào giảm quá 0,01, recall lớp ít mẫu không
    giảm quá 0,02 ở ≥ 2/3 fold; tương đương = |ΔMacro-F1| ≤ 0,01 và cùng điều kiện recall. d: các fold của một biến thể."""
    need = math.ceil(th["fold_fraction"] * len(d))
    minority_ok = (d.d_minority_recall >= -th["minority_recall"]).sum() >= need
    if (d.d_macro_f1 >= th["macro_f1"]).sum() >= need and d.d_macro_f1.min() >= -th["macro_f1"] and minority_ok:
        return "cải thiện nhất quán"
    if (d.d_macro_f1.abs() <= th["macro_f1"]).sum() >= need and minority_ok:
        return "tương đương"
    return "khác biệt (trade-off)"


def compare(folds: pd.DataFrame, base: str, th: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thêm Δ so với baseline theo fold; tóm tắt mỗi biến thể (mean ± SD qua fold, số fold cải thiện, kết luận)."""
    b = folds[folds.variant == base].set_index("fold")
    folds = folds.assign(d_macro_f1=folds.macro_f1 - folds.fold.map(b.macro_f1),
                         d_minority_recall=folds.minority_recall - folds.fold.map(b.minority_recall))
    summ = folds.groupby("variant", sort=False).agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"), d_macro_f1_mean=("d_macro_f1", "mean"),
        d_macro_f1_min=("d_macro_f1", "min"), minority_recall_mean=("minority_recall", "mean"),
        d_minority_recall_mean=("d_minority_recall", "mean"),
        n_folds_improved=("d_macro_f1", lambda x: int((x >= th["macro_f1"]).sum())), n_folds=("fold", "size"),
        fit_seconds_mean=("fit_seconds", "mean"), converged=("converged", "all")).reset_index()
    summ["verdict"] = [("baseline" if v == base else verdict(g, th)) for v, g in folds.groupby("variant", sort=False)]
    return folds, summ


def check_common(res: EDAResult, ctx: EDAContext, cv_folds, folds: pd.DataFrame, rep: str, ref: str, params: dict, model: str):
    """Kiểm chung; `ref` = biến thể trùng đúng pipeline của bước classification (phải tái lập Macro-F1 CV của bước đó)."""
    used = set(ctx.donor.iloc[np.concatenate([r for f in cv_folds for r in (f.fit, f.val)])])
    res.add_check("Chỉ dùng tế bào 7 donor train (không validation 13272, không test 28045; §6)", used <= set(TRAIN_DONORS),
                  f"donor dùng: {sorted(used)}")
    res.add_check("Metric hữu hạn, Macro-F1 ∈ [0, 1]", bool(folds.macro_f1.between(0, 1).all()), f"{len(folds)} lần fit")
    nc = folds[~folds.converged.astype(bool)]
    res.add_check("Softmax–Logistic hội tụ (tối đa 1 lần nhân đôi max_iter, §5.3)", nc.empty,
                  "; ".join(f"{r.fold}/{r.variant}" for r in nc.itertuples()) or "tất cả hội tụ")
    path = CLS_TABLES / "cv_results.csv"
    if not path.exists():
        res.add_finding(f"Chưa có {path.relative_to(ROOT).as_posix()}: bỏ qua đối chiếu baseline với bước classification.")
        return
    cv = pd.read_csv(path)
    cv_ref = cv[(cv.protocol == "donor") & (cv.representation == rep) & (cv.model == model) & (cv.params == param_text(params))]
    mine = folds[folds.variant == ref].set_index("fold").macro_f1
    diff = (mine - cv_ref.set_index("fold").macro_f1.reindex(mine.index)).abs()
    res.add_check(f"{ref} tái lập Macro-F1 CV của bước classification ({rep}, cùng fold/siêu tham số)",
                  len(cv_ref) == len(mine) and bool((diff <= 1e-6).all()), f"max |Δ| = {diff.max():.1e}")


class PreprocessingSensitivityStep(EDAStep):
    name = "preprocessing_sensitivity"
    title = "Độ nhạy tiền xử lý: số HVG, pseudocount CLR, target_sum (§5.1)"
    default_params = CFG
    depends = DEPENDS

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        base = {**_yaml(PREP_CONFIG, "preprocessing"), "pseudocount": p["preprocessing"]["pseudocount"]}
        variants = [("baseline", "baseline", base)] + [(f, f"{f}={v:g}", base | {f: v})
                                                     for f, levels in p["preprocessing"]["levels"].items() for v in levels]
        params, source = fixed_params(p, "raw")
        pcfg = _yaml(PCA_CONFIG, "pca")
        cv_folds = donor_folds(ctx)
        rows, pcs, dist, hvgs = [], [], [], {}
        for fold in cv_folds:
            jobs, ref = [], None
            for factor, name, cfg in variants:
                print(f"[{self.name}] {fold.name} / {name}", flush=True)
                t0 = time.perf_counter()
                prep = SensitivityPreprocessor(**cfg).fit(ctx, fold.fit)
                u = prep._unscaled(ctx, fold.fit)
                xf, xv = prep.scaler.transform(u).astype(np.float32), prep.transform(ctx, fold.val)
                sec = time.perf_counter() - t0
                ref = ref or prep
                if factor in ("baseline", "n_hvg"):
                    hvgs.setdefault(name, []).append(prep.hvg)
                tag = {"fold": fold.name, "factor": factor, "variant": name, **{k: cfg[k] for k in ("n_hvg", "pseudocount", "target_sum")},
                       "n_features": xf.shape[1], "n_fit": len(fold.fit), "n_val": len(fold.val),
                       "hvg_jaccard": len(np.intersect1d(prep.hvg, ref.hvg)) / len(np.union1d(prep.hvg, ref.hvg)),
                       "adt_var_spearman": spearmanr(prep.scaler.var_[prep.n_hvg:], ref.scaler.var_[ref.n_hvg:]).statistic,
                       "pca_d": PCA(n_components=pcfg["evr_target"], svd_solver="covariance_eigh").fit(
                           xf * modality_weights(xf, prep.n_hvg, pcfg["modality_weighting"])).n_components_,
                       "preprocess_seconds": sec, "matrix_mb": (xf.nbytes + xv.nbytes) / 2**20}
                for block, b in (("RNA log1p", u[:, :prep.n_hvg]), ("ADT CLR", u[:, prep.n_hvg:])):
                    q = np.percentile(b, [1, 25, 50, 75, 99])
                    dist.append({"fold": fold.name, "variant": name, "block": block, "mean": b.mean(), "sd": b.std(),
                                 "zero_fraction": (b == 0).mean(), **dict(zip(["q01", "q25", "q50", "q75", "q99"], q))})
                jobs.append((tag, xf, y[fold.fit], xv, y[fold.val], fold.labels))
                del u
            r, pc = fit_all(p, params, jobs)
            rows += r
            pcs += pc
            del jobs
        folds, summ = compare(pd.DataFrame(rows), "baseline", p["thresholds"])
        res.add_table("folds", folds)
        res.add_table("summary", summ)
        res.add_table("per_class_recall", pd.concat(pcs, ignore_index=True))
        res.add_table("per_class_delta", self._per_class_delta(res.tables["per_class_recall"]))
        res.add_table("distribution", pd.DataFrame(dist))
        res.add_table("hvg_stability", pd.DataFrame([  # §5.1 "danh sách gene kém ổn định": Jaccard giữa các fold cùng n_hvg
            {"variant": v, "n_hvg": len(h[0]), **dict(zip(("jaccard_between_folds_mean", "jaccard_between_folds_min"), (np.mean(j), np.min(j))))}
            for v, h in hvgs.items() for j in [[len(np.intersect1d(a, b)) / len(np.union1d(a, b)) for a, b in combinations(h, 2)]]]))
        self._checks(res, ctx, cv_folds, folds, params, p)
        res.add_finding(f"Softmax–Logistic cố định {param_text(params)} — {source}; {len(cv_folds)} fold donor CV, seed {p['seed']}.")
        self._interpret(res, folds, summ)
        self._figure(res, folds, cv_folds)
        self._fig_class_delta(res, res.tables["per_class_delta"])
        return res

    def _checks(self, res, ctx, cv_folds, folds, params, p):
        check_common(res, ctx, cv_folds, folds, "raw", "baseline", params, p["model"])
        res.add_check("P = n_hvg + 134 ADT ở mọi biến thể (§5.1)", bool((folds.n_features == folds.n_hvg + 134).all()),
                      ", ".join(f"{v}: {n}" for v, n in folds.groupby("variant", sort=False).n_features.first().items()))
        same = folds[folds.factor.isin(["pseudocount", "target_sum"])]
        res.add_check("HVG seurat_v3 chọn trên counts nên không đổi theo pseudocount/target_sum (Jaccard = 1)",
                      bool((same.hvg_jaccard == 1).all()), f"min Jaccard = {same.hvg_jaccard.min():.3f}")

    def _interpret(self, res, folds, summ):
        """Bằng chứng §5.1 (chỉ tóm tắt dữ liệu bước đã tính): Δ so với dao động giữa fold, recall từng lớp, phân phối CLR/log1p,
        ổn định phương sai protein, ổn định HVG; kết luận theo từng yếu tố. Một yếu tố mỗi lần, siêu tham số cố định, 3 fold:
        mô tả, không phải kiểm định thống kê."""
        sd0 = float(summ.loc[summ.variant == "baseline", "macro_f1_sd"].iloc[0])  # dao động Macro-F1 baseline giữa fold
        for r in summ.itertuples():
            res.add_finding(f"{r.variant}: Macro-F1 {r.macro_f1_mean:.3f} ± {r.macro_f1_sd:.3f}, Δ {r.d_macro_f1_mean:+.3f} "
                            f"(min {r.d_macro_f1_min:+.3f}), recall lớp ít mẫu Δ {r.d_minority_recall_mean:+.3f}, cải thiện "
                            f"≥ 0,01 ở {r.n_folds_improved}/{r.n_folds} fold, fit {r.fit_seconds_mean:.0f}s → {r.verdict}.")
        dv = summ[summ.variant != "baseline"]
        res.add_finding(f"Dao động giữa fold (SD Macro-F1 baseline qua 3 fold) = {sd0:.3f}; |ΔMacro-F1| trung bình từng biến thể: " + ", ".join(
            f"{r.variant} {abs(r.d_macro_f1_mean):.3f} (≈ {abs(r.d_macro_f1_mean) / sd0:.2f} SD)" for r in dv.itertuples())
                        + f"; lớn nhất {dv.d_macro_f1_mean.abs().max():.3f} ≈ 1/{sd0 / max(dv.d_macro_f1_mean.abs().max(), 1e-9):.0f} SD.")
        pcd = res.tables["per_class_delta"]
        th = 0.05
        for v, t in pcd.groupby("variant", sort=False):
            big = t[t.d_recall_mean.abs() > th]
            res.add_finding(f"Recall từng lớp {v} − baseline (TB fold, lớp có mặt ở fold-val): min {t.d_recall_mean.min():+.3f}, max "
                            f"{t.d_recall_mean.max():+.3f}; {len(big)} lớp |Δ| > {th}" + (f" ({', '.join(f'{c} {d:+.3f}' for c, d in zip(big.cell_type, big.d_recall_mean))})" if len(big) else "") + ".")
        d = res.tables["distribution"].groupby(["variant", "block"], sort=False)[["q01", "q50", "q99", "zero_fraction"]].mean()
        for factor, block in (("pseudocount", "ADT CLR"), ("target_sum", "RNA log1p")):
            vs = ["baseline", *folds.loc[folds.factor == factor, "variant"].unique()]
            res.add_finding(f"Phân phối {block} theo {factor} (§5.1; TB fold, trước z-score): " + "; ".join(
                f"{v} q01/q50/q99 = {d.loc[(v, block), 'q01']:.2f}/{d.loc[(v, block), 'q50']:.2f}/{d.loc[(v, block), 'q99']:.2f}" for v in vs)
                            + " — biến đổi dịch/co giãn thang đo; z-score theo đặc trưng sau đó đưa mọi biến thể về cùng thang.")
        sp = folds[folds.factor != "baseline"].groupby("variant", sort=False).adt_var_spearman.min()
        res.add_finding("Ổn định thứ hạng phương sai protein (Spearman phương sai CLR từng protein so với baseline, min qua fold): "
                        + ", ".join(f"{v} {x:.3f}" for v, x in sp.items()) + f" (thấp nhất {sp.min():.3f}).")
        hv = folds[folds.factor == "n_hvg"].groupby("variant").hvg_jaccard.mean()
        res.add_finding("Jaccard HVG so với 2.000 cùng fold: " + ", ".join(f"{v} {j:.3f}" for v, j in hv.items())
                        + " — seurat_v3 xếp hạng gene theo cùng một phương sai chuẩn hóa nên các danh sách lồng nhau (= 1.000/2.000, "
                          "2.000/3.000): con số tầm thường, không đo độ ổn định.")
        st = res.tables["hvg_stability"]
        res.add_finding("Ổn định danh sách HVG giữa 3 fold donor CV (Jaccard từng cặp fold, cùng n_hvg): " + ", ".join(
            f"{r.variant} {r.jaccard_between_folds_mean:.3f} (min {r.jaccard_between_folds_min:.3f})" for r in st.itertuples()) + ".")
        keep = {"n_hvg": "giữ 2.000 HVG — quyết định nhóm, lệch có chủ đích mệnh đề \"nhiều cấu hình tương đương thì chọn cấu hình ít "
                         "feature hơn\" của §5.1: 1.000 HVG chỉ tương đương (nằm trong dao động giữa fold), không cải thiện nhất quán; "
                         "2.000 là baseline đăng ký trước và đổi sang 1.000 kéo theo train lại totalVI cùng mọi bước downstream",
                "pseudocount": "giữ pseudocount 1 (§5.1 baseline)", "target_sum": "giữ target_sum 10.000 (§5.1 baseline)"}
        fmap = folds.drop_duplicates("variant").set_index("variant").factor
        for factor, t in summ[summ.variant != "baseline"].assign(factor=lambda x: x.variant.map(fmap)).groupby("factor", sort=False):
            pc = pcd[pcd.variant.isin(t.variant)]
            worst = pc.loc[pc.d_recall_mean.abs().idxmax()]
            res.add_interpretation(
                f"Kết luận {factor}: " + ", ".join(f"{r.variant} → {r.verdict}" for r in t.itertuples()) + " theo quy tắc §5.1. Bằng chứng: "
                f"|ΔMacro-F1| ≤ {t.d_macro_f1_mean.abs().max():.3f} (≈ {t.d_macro_f1_mean.abs().max() / sd0:.2f} SD giữa fold), fold xấu nhất "
                f"Δ {t.d_macro_f1_min.min():+.3f}, recall lớp ít mẫu Δ {t.d_minority_recall_mean.min():+.3f}…{t.d_minority_recall_mean.max():+.3f}, "
                f"lớp lệch nhiều nhất {worst.cell_type} ({worst.variant}, Δrecall {worst.d_recall_mean:+.3f}). Quyết định: {keep.get(factor, 'giữ baseline')}.")
        res.add_interpretation("Giới hạn: đổi một yếu tố mỗi lần, siêu tham số Softmax–Logistic cố định, 3 fold donor → kết quả mô tả, "
                               "không phải kiểm định thống kê; ngưỡng 0,01 / 0,02 / 2/3 fold là quy tắc vận hành đặt trước (§5.1).")

    def _per_class_delta(self, pcr: pd.DataFrame) -> pd.DataFrame:
        """Recall từng lớp biến thể − baseline cùng fold (chỉ lớp có mặt ở fold-val), trung bình qua fold."""
        t = pcr[pcr.support > 0]
        base = t[t.variant == "baseline"].set_index(["fold", "cell_type"]).recall
        t = t[t.variant != "baseline"].assign(d=lambda x: x.recall - pd.MultiIndex.from_frame(x[["fold", "cell_type"]]).map(base))
        return t.groupby(["variant", "cell_type"], sort=False).agg(d_recall_mean=("d", "mean"), n_folds=("d", "size")).reset_index()

    def _fig_class_delta(self, res, pcd):
        m = pcd.pivot(index="cell_type", columns="variant", values="d_recall_mean")[list(pd.unique(pcd.variant))]
        lim = max(float(np.nanmax(np.abs(m.to_numpy()))), 1e-6)
        fig, ax = plt.subplots(figsize=(1.3 * m.shape[1] + 3, 0.28 * len(m) + 1.5))
        im = ax.imshow(m.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        heatmap_text(ax, im, np.round(m.fillna(0).to_numpy(), 2), fmt="{:+.2f}", fontsize=6)
        ax.set(xticks=range(m.shape[1]), yticks=range(len(m)), yticklabels=m.index)
        ax.set_xticklabels(m.columns, rotation=30, ha="right", fontsize=8)
        ax.tick_params(axis="y", labelsize=6)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Δ recall (biến thể − baseline)")
        ax.set_title(f"Δ recall từng lớp so với baseline (trung bình 3 fold donor CV), {len(m)} lớp", fontsize=11)
        res.add_figure("per_class_delta", fig, "Recall từng lớp của biến thể trừ baseline cùng fold, trung bình qua fold (chỉ lớp có mặt ở "
                                               "fold-val); màu phân kỳ tâm 0 (đỏ = biến thể tốt hơn, xanh = kém hơn).")

    def _figure(self, res, folds, cv_folds):
        factors = [f for f in folds.factor.unique() if f != "baseline"]
        fig, axes = plt.subplots(2, len(factors), figsize=(4 * len(factors), 6.5), sharey="row")
        base = folds[folds.factor == "baseline"]
        for j, f in enumerate(factors):
            t = pd.concat([folds[folds.factor == f], base]).sort_values(f)
            for i, (col, lab) in enumerate((("macro_f1", "Macro-F1 fold-val (C^(f)_train)"), ("minority_recall", "Recall lớp ít mẫu"))):
                ax = axes[i, j]
                for k, (fold, g) in enumerate(t.groupby("fold")):
                    ax.plot(g[f].astype(str), g[col], marker="o", color=OKABE[k], label=fold)
                m = t.groupby(f)[col].mean()
                ax.plot(m.index.astype(str), m.to_numpy(), color=GREY, ls="--", lw=2, label="trung bình")
                ax.set(xlabel=f if i else "", ylabel=lab if j == 0 else "")
        axes[0, 0].legend(fontsize=7)
        suptitle(fig, "Độ nhạy tiền xử lý (một yếu tố mỗi lần), Softmax–Logistic cố định",
                 int(sum(len(f.fit) + len(f.val) for f in cv_folds) / len(cv_folds)), "trung bình tế bào/fold, donor CV")
        res.add_figure("sensitivity", fig, "Mỗi cột một yếu tố (mức giữa = baseline 2.000 / 1 / 10.000); đường màu = từng fold donor CV, "
                                           "đứt = trung bình. Đường phẳng (|Δ| ≤ 0,01) nghĩa là kết quả không nhạy với yếu tố đó.")


class ModalityWeightingStep(EDAStep):
    name = "modality_weighting"
    title = "Cân bằng hai modality A vs B trên PCA-90 + Softmax–Logistic (§5.1)"
    default_params = COMMON
    depends = DEPENDS

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        params, source = fixed_params(p, "pca")
        pc = _yaml(PCA_CONFIG, "pca")
        evr = pc["evr_target"]
        cv_folds = donor_folds(ctx)
        jobs, wcheck = [], []
        for fold in cv_folds:
            print(f"[{self.name}] {fold.name}", flush=True)
            prep = Preprocessor(**_yaml(PREP_CONFIG, "preprocessing")).fit(ctx, fold.fit)
            xf, xv = prep.transform(ctx, fold.fit), prep.transform(ctx, fold.val)
            blocks = {"rna": slice(0, prep.n_hvg), "adt": slice(prep.n_hvg, None)}
            wb = modality_weights(xf, prep.n_hvg, "B")  # §5.1: w_m = 1/sqrt(Tr Σ̂_m), mẫu số n − 1, học trên fold-train
            tr = {"rna": float(wb[0]) ** -2, "adt": float(wb[-1]) ** -2}
            for v in ("A", "B"):
                wv = modality_weights(xf, prep.n_hvg, v)
                w = {"rna": float(wv[0]), "adt": float(wv[-1])}
                xfw, xvw = xf * wv, xv * wv
                pca = PCA(n_components=evr, svd_solver="covariance_eigh").fit(xfw)
                lv = pca.components_ ** 2 * pca.explained_variance_[:, None]  # phương sai giữ lại phân theo đặc trưng
                trw = {m: w[m] ** 2 * tr[m] for m in blocks}
                tag = {"fold": fold.name, "variant": v, "w_rna": w["rna"], "w_adt": w["adt"],
                       "var_share_rna_before": tr["rna"] / sum(tr.values()), "var_share_rna_after": trw["rna"] / sum(trw.values()),
                       "pca_d": pca.n_components_, "evr_cumulative": pca.explained_variance_ratio_.sum(),
                       "pca_share_rna": lv[:, blocks["rna"]].sum() / lv.sum(), "pca_share_adt": lv[:, blocks["adt"]].sum() / lv.sum(),
                       "n_fit": len(fold.fit), "n_val": len(fold.val)}
                if v == "B":
                    wcheck += [np.var(xfw[:, s], axis=0, ddof=1, dtype=np.float64).sum() for s in blocks.values()]
                jobs.append((tag, pca.transform(xfw).astype(np.float32), y[fold.fit], pca.transform(xvw).astype(np.float32),
                             y[fold.val], fold.labels))
            del xf, xv
        rows, _ = fit_all(p, params, jobs)
        folds, summ = compare(pd.DataFrame(rows), "A", p["thresholds"])
        res.add_table("folds", folds)
        res.add_table("summary", summ)
        check_common(res, ctx, cv_folds, folds, "pca", pc["modality_weighting"], params, p["model"])
        res.add_check("B: tổng phương sai mẫu mỗi khối sau nhân trọng số ≈ 1 (§5.1)", bool(np.allclose(wcheck, 1, atol=1e-3)),
                      f"Tr = {', '.join(f'{t:.4f}' for t in wcheck)}")
        res.add_finding(f"Softmax–Logistic cố định {param_text(params)} — {source} (bước classification đang dùng "
                        f"{pc['modality_weighting']} cho PCA nên siêu tham số chọn dưới {pc['modality_weighting']}); {len(cv_folds)} fold donor CV, seed {p['seed']}.")
        for r in folds.itertuples():
            res.add_finding(f"{r.fold} / {r.variant}: w_RNA {r.w_rna:.4f}, w_ADT {r.w_adt:.4f}; tỷ trọng phương sai RNA "
                            f"{r.var_share_rna_before:.1%} → {r.var_share_rna_after:.1%}; PCA-90 d = {r.pca_d}, đóng góp RNA/ADT vào "
                            f"phương sai PCA {r.pca_share_rna:.1%}/{r.pca_share_adt:.1%}; Macro-F1 {r.macro_f1:.3f}, coverage {r.coverage:.0%}.")
        b = summ[summ.variant == "B"].iloc[0]
        res.add_interpretation(f"B so với A: ΔMacro-F1 trung bình {b.d_macro_f1_mean:+.3f}, cải thiện ≥ 0,01 ở {b.n_folds_improved}/"
                               f"{b.n_folds} fold, recall lớp ít mẫu Δ {b.d_minority_recall_mean:+.3f} → {b.verdict}. "
                               + (f"B đạt điều kiện chuyển A → B của §5.1; nhánh PCA đã khóa {pc['modality_weighting']} (configs/pca.yaml), raw giữ A (§5.3)." if b.verdict == "cải thiện nhất quán"
                                  else "Giữ A làm baseline (§5.1: B chỉ cân bằng tổng phương sai, không chứng minh cân bằng thông tin sinh học)."))
        self._figure(res, folds, cv_folds)
        return res

    def _figure(self, res, folds, cv_folds):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        t = folds.pivot(index="fold", columns="variant", values="macro_f1")
        t.plot.bar(ax=axes[0], color=[OKABE[4], OKABE[1]], rot=0)
        axes[0].set(ylabel="Macro-F1 fold-val (C^(f)_train)", ylim=(max(0, t.min().min() - 0.1), min(1, t.max().max() + 0.05)))
        s = folds.groupby("variant")[["var_share_rna_after", "pca_share_rna"]].mean()
        s.plot.bar(ax=axes[1], color=[OKABE[0], OKABE[2]], rot=0)
        axes[1].set(ylabel="Tỷ trọng RNA", ylim=(0, 1))
        axes[1].legend(["tổng phương sai đầu vào", "phương sai giữ lại trong PCA-90"], fontsize=8)
        suptitle(fig, "Cân bằng modality A vs B: PCA-90 + Softmax–Logistic",
                 int(sum(len(f.fit) + len(f.val) for f in cv_folds) / len(cv_folds)), "trung bình tế bào/fold, donor CV")
        res.add_figure("modality_weighting", fig, "Trái: Macro-F1 từng fold donor CV với A (ghép khối) và B (cân bằng tổng phương sai). "
                                                  "Phải: tỷ trọng RNA trong tổng phương sai đầu vào và trong phương sai PCA-90 giữ lại "
                                                  "(trung bình fold); B đưa tỷ trọng đầu vào về 50%.")


class PCADimensionStep(EDAStep):
    name = "pca_dimension"
    title = "Độ nhạy số chiều PCA-80/90/95 theo Macro-F1 donor CV, Softmax–Logistic (§5.2)"
    default_params = COMMON
    depends = DEPENDS

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        y = ctx.obs["cell_type"].astype(str).to_numpy()
        params, source = fixed_params(p, "pca")
        pc = _yaml(PCA_CONFIG, "pca")
        name = {t: f"PCA-{t * 100:.0f}" for t in pc["evr_thresholds"]}
        base = name[pc["evr_target"]]
        cv_folds = donor_folds(ctx)
        jobs = []
        for fold in cv_folds:
            print(f"[{self.name}] {fold.name}", flush=True)
            prep = Preprocessor(**_yaml(PREP_CONFIG, "preprocessing")).fit(ctx, fold.fit)
            xf, xv = prep.transform(ctx, fold.fit), prep.transform(ctx, fold.val)
            w = modality_weights(xf, prep.n_hvg, pc["modality_weighting"])  # cùng trọng số khối đã khóa như bước classification
            xf, xv = xf * w, xv * w
            for t in pc["evr_thresholds"]:  # cùng fold, seed, classifier, siêu tham số; chỉ đổi ngưỡng EVR (§5.2)
                pca = PCA(n_components=t, svd_solver="covariance_eigh").fit(xf)
                tag = {"fold": fold.name, "variant": name[t], "evr_threshold": t, "pca_d": pca.n_components_,
                       "evr_cumulative": pca.explained_variance_ratio_.sum(), "n_fit": len(fold.fit), "n_val": len(fold.val)}
                jobs.append((tag, pca.transform(xf).astype(np.float32), y[fold.fit], pca.transform(xv).astype(np.float32), y[fold.val], fold.labels))
            del xf, xv
        rows, _ = fit_all(p, params, jobs)
        folds, summ = compare(pd.DataFrame(rows), base, p["thresholds"])
        res.add_table("folds", folds)
        res.add_table("summary", summ)
        check_common(res, ctx, cv_folds, folds, "pca", base, params, p["model"])
        res.add_finding(f"Softmax–Logistic cố định {param_text(params)} — {source}; trọng số khối {pc['modality_weighting']}; "
                        f"{len(cv_folds)} fold donor CV, seed {p['seed']}.")
        for r in summ.itertuples():
            d = folds[folds.variant == r.variant].pca_d
            res.add_finding(f"{r.variant}: d = {d.min()}–{d.max()}, Macro-F1 {r.macro_f1_mean:.3f} ± {r.macro_f1_sd:.3f}, Δ so với {base} "
                            f"{r.d_macro_f1_mean:+.3f} (min {r.d_macro_f1_min:+.3f}), recall lớp ít mẫu Δ {r.d_minority_recall_mean:+.3f}, "
                            f"cải thiện ≥ 0,01 ở {r.n_folds_improved}/{r.n_folds} fold, fit {r.fit_seconds_mean:.0f}s → {r.verdict}.")
        better = summ[summ.verdict == "cải thiện nhất quán"]
        res.add_interpretation(f"Giữ {base} (§5.2: chỉ đổi nếu 80%/95% tăng ≥ 0,01 Macro-F1 ở ≥ 2/3 fold mà recall lớp ít mẫu không giảm "
                               "quá 0,02); các mức khác là phân tích độ nhạy." if better.empty else
                               f"{', '.join(better.variant)} đạt điều kiện cải thiện của §5.2 → nhóm phải quyết định và khóa bằng train-CV trước "
                               "khi mở test; báo cáo trade-off số chiều/chi phí.")
        self._figure(res, folds, summ, cv_folds)
        return res

    def _figure(self, res, folds, summ, cv_folds):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, col, lab in zip(axes, ("macro_f1", "minority_recall"), ("Macro-F1 fold-val (C^(f)_train)", "Recall lớp ít mẫu")):
            for k, (fold, g) in enumerate(folds.groupby("fold")):
                ax.plot(g.pca_d, g[col], marker="o", color=OKABE[k], label=fold)
            m = folds.groupby("variant", sort=False)[["pca_d", col]].mean()
            ax.plot(m.pca_d, m[col], color=GREY, ls="--", lw=2, label="trung bình")
            ax.set(xlabel="Số PC (80/90/95% EVR của fold-train)", ylabel=lab)
        axes[0].legend(fontsize=7)
        suptitle(fig, "PCA-80/90/95 + Softmax–Logistic cố định", int(sum(len(f.fit) + len(f.val) for f in cv_folds) / len(cv_folds)),
                 "trung bình tế bào/fold, donor CV")
        res.add_figure("pca_dimension", fig, "Macro-F1 và recall lớp ít mẫu theo số PC đạt 80/90/95% EVR trên từng fold donor CV; "
                                             "đứt = trung bình fold. Đường phẳng (|Δ| ≤ 0,01) = kết luận không nhạy với mức nén.")
