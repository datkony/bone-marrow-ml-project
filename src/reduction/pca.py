"""
PCA theo Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.2; cấu hình configs/pca.yaml; lý thuyết docs/pca.md.

Fit PCA đầy đủ trên ma trận P = 2.134 đặc trưng đã tiền xử lý của donor train, transform validation. Trọng số khối
(`modality_weighting`, §5.1): A = ghép hai khối z-score; B = mỗi khối × 1/sqrt(Tr Σ̂_train) — nhóm khóa B cho nhánh PCA vì
B đạt điều kiện chuyển A → B của §5.1 (bước `modality_weighting`).
d chính (PCA-90) = số PC nhỏ nhất đạt 90% EVR tích lũy; báo cáo thêm 80%, 95%. PC1–PC4: thống kê, 6 cặp scatter,
boxplot theo cell_type, mutual information (kNN) và silhouette trên mẫu tế bào chung.
"""

from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import silhouette_score

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep
from src.eda.plots import LINE_C, OKABE, scatter, suptitle
from src.preprocessing import pipeline
from src.preprocessing.pipeline import ASSIGNMENTS, fitted

CONFIG = ROOT / "configs" / "pca.yaml"
LABELS = ("cell_type", "DonorID", "Site")
KEYS = ("evr_thresholds", "evr_target", "n_show", "mi_neighbors", "n_plot_cells", "seed", "n_save", "modality_weighting")


def modality_weights(x: np.ndarray, n_rna: int, mode: str) -> np.ndarray:
    """§5.1 trọng số từng cột, học trên x (train/fold-train): A = 1; B = 1/sqrt(Tr Σ̂_m) của khối m chứa cột
    (RNA = n_rna cột đầu, ADT = phần còn lại; Tr = tổng phương sai mẫu, mẫu số n − 1)."""
    if mode == "A":
        return np.ones(x.shape[1], np.float32)
    if mode != "B":
        raise ValueError(f"modality_weighting không hợp lệ: {mode!r}")
    tr = [np.var(b, axis=0, ddof=1, dtype=np.float64).sum() for b in (x[:, :n_rna], x[:, n_rna:])]
    return np.repeat(1 / np.sqrt(tr), [n_rna, x.shape[1] - n_rna]).astype(np.float32)


def palette(cats) -> dict:
    """Màu phân biệt cho từng nhóm: Okabe–Ito khi ≤ 10 nhóm, tab20 + tab20b + tab20c (60 màu khác nhau) khi nhiều hơn."""
    return dict(zip(cats, OKABE if len(cats) <= len(OKABE) else [*plt.cm.tab20.colors, *plt.cm.tab20b.colors, *plt.cm.tab20c.colors]))


def fig_pairs(res, z, y, label, name, axis="PC", what="", note=""):
    """§5.2: mọi cặp trong các trục của z, tô theo nhãn y; dùng chung cho PCA và Z-PC của totalVI."""
    cats = np.unique(y)
    color = palette(cats)
    pairs = list(combinations(range(z.shape[1]), 2))
    fig, axes = plt.subplots(2, (len(pairs) + 1) // 2, figsize=(14, 8.5))
    for ax, (i, j) in zip(axes.flat, pairs):
        scatter(ax, z[:, i], z[:, j], color=[color[c] for c in y], s=2, alpha=0.5)
        ax.set(xlabel=f"{axis}{i + 1}", ylabel=f"{axis}{j + 1}")
    handles = [plt.Line2D([], [], marker="o", ls="", color=color[c], label=c) for c in cats]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, ncol=1 + len(cats) // 25)
    suptitle(fig, f"{what}{axis}1–{axis}{z.shape[1]}: {len(pairs)} cặp, tô theo {label}", len(z), "train (mẫu)")
    fig.tight_layout()
    res.add_figure(name, fig, f"{len(pairs)} cặp {axis}1–{axis}{z.shape[1]} tô theo {label}, {len(z):,} tế bào train{note}.")


def fig_box(res, z, y, name, axis="PC", what=""):
    """§5.2: boxplot điểm từng trục theo cell_type (sắp theo median trục 1, không vẽ outlier)."""
    order = pd.Series(z[:, 0]).groupby(y).median().sort_values().index
    fig, axes = plt.subplots(z.shape[1], 1, figsize=(14, 2.2 * z.shape[1]), sharex=True)
    for j, ax in enumerate(axes):
        ax.boxplot([z[y == c, j] for c in order], showfliers=False, widths=0.6)
        ax.set_ylabel(f"{axis}{j + 1}")
    axes[-1].set_xticks(range(1, len(order) + 1), order, rotation=90, fontsize=7)
    suptitle(fig, f"{what}Điểm {axis}1–{axis}{z.shape[1]} theo cell_type", len(z), "train")
    res.add_figure(name, fig, f"Boxplot điểm {axis}1–{axis}{z.shape[1]} theo cell_type (sắp theo median {axis}1, "
                              f"không vẽ outlier), train n = {len(z):,}.")


def score_stats(z: np.ndarray, split: str) -> pd.DataFrame:
    """§5.2: mean, median, variance, SD, min, max, tứ phân vị của điểm chiếu từng thành phần."""
    q = np.percentile(z, [25, 50, 75], axis=0)
    return pd.DataFrame({"component": np.arange(1, z.shape[1] + 1), "split": split, "mean": z.mean(0),
                         "median": q[1], "variance": z.var(0, ddof=1), "sd": z.std(0, ddof=1),
                         "min": z.min(0), "q1": q[0], "q3": q[2], "max": z.max(0)})


def association(z: np.ndarray, lab: dict[str, np.ndarray], seed: int, ks=(3, 5, 10)) -> pd.DataFrame:
    """§5.2: MI kNN (`mutual_info_classif`, discrete_features=False) giữa từng trục và từng nhãn, mỗi n_neighbors một cột."""
    rows = []
    for k, y in lab.items():
        mi = {n: mutual_info_classif(z, y, discrete_features=False, n_neighbors=n, random_state=seed) for n in ks}
        rows += [{"label": k, "component": j + 1, **{f"mi_k{n}": mi[n][j] for n in ks}} for j in range(z.shape[1])]
    return pd.DataFrame(rows)


def evr_dims(evr_cumulative: np.ndarray, thresholds) -> dict[float, int]:
    """Số thành phần nhỏ nhất đạt từng ngưỡng EVR tích lũy (§5.2)."""
    return {t: int(np.searchsorted(evr_cumulative, t) + 1) for t in thresholds}


class PCAStep(EDAStep):
    name = "pca"
    title = "PCA trên P = 2.134 đặc trưng (fit trên donor train, trọng số khối theo configs/pca.yaml)"
    default_params = {k: yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["pca"][k] for k in KEYS}
    depends = [ASSIGNMENTS, pipeline.CONFIG, ROOT / "src" / "preprocessing" / "pipeline.py"]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        prep, xtr, xva, rows = fitted(ctx)
        w = modality_weights(xtr, prep.n_hvg, p["modality_weighting"])  # §5.1: học trên train, áp nguyên cho validation
        xtr, xva = xtr * w, xva * w
        res.add_finding(f"Trọng số khối {p['modality_weighting']} (§5.1): w_RNA = {w[0]:.4f}, w_ADT = {w[-1]:.4f}.")
        pca = PCA(svd_solver="covariance_eigh").fit(xtr)  # mọi thành phần: EVR đúng định nghĩa §5.2
        k = max(p["n_save"], p["n_show"])
        ztr, zva = pca.transform(xtr)[:, :k], pca.transform(xva)[:, :k]
        lab = {c: ctx.obs[c].astype(str).to_numpy()[rows["train"]] for c in LABELS}
        sample = np.random.default_rng(p["seed"]).choice(len(ztr), min(p["n_plot_cells"], len(ztr)), replace=False)
        dims = self._variance(res, pca, len(ztr))
        self._scores(res, ztr[:, :p["n_show"]], zva[:, :p["n_show"]])
        self._association(res, ztr[:, :p["n_show"]], lab)
        self._silhouette(res, pca, xtr[sample], {c: v[sample] for c, v in lab.items()}, dims)
        res.add_table("plot_sample_cells", pd.DataFrame({"cell_id": ctx.adata.obs_names[rows["train"][sample]]}))
        f = ctx.out_dir / self.name / "embeddings" / "pca.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, z_train=ztr[:, :p["n_save"]].astype(np.float32), z_val=zva[:, :p["n_save"]].astype(np.float32),
                 cell_id_train=ctx.adata.obs_names[rows["train"]].to_numpy(str), cell_id_val=ctx.adata.obs_names[rows["val"]].to_numpy(str))
        for c in LABELS:
            fig_pairs(res, ztr[sample, :p["n_show"]], lab[c][sample], c, f"pca_pairs_{c}",
                      note=f" (mẫu chung, seed {p['seed']}, `tables/plot_sample_cells.csv`)")
        fig_box(res, ztr[:, :p["n_show"]], lab["cell_type"], "pca_box_by_celltype")
        self._interpret(res)
        return res

    def _variance(self, res, pca, n) -> dict[float, int]:
        evr = pca.explained_variance_ratio_
        cum = np.cumsum(evr)
        res.add_table("components", pd.DataFrame({"component": np.arange(1, len(evr) + 1), "eigenvalue": pca.explained_variance_,
                                                  "evr": evr, "evr_cumulative": cum}))
        dims = evr_dims(cum, self.params["evr_thresholds"])
        res.add_table("evr_thresholds", pd.DataFrame({"threshold": list(dims), "d": list(dims.values()),
                                                      "evr_cumulative": [cum[d - 1] for d in dims.values()],
                                                      "main": [t == self.params["evr_target"] for t in dims]}))
        res.add_check("EVR giảm dần, tổng = 1 khi giữ mọi thành phần", bool(np.all(np.diff(evr) <= 1e-12) and abs(cum[-1] - 1) < 1e-4),
                      f"{len(evr)} thành phần, EVR tích lũy = {cum[-1]:.4f}")
        res.add_finding(f"PCA-{self.params['evr_target']:.0%} (d chính) = {dims[self.params['evr_target']]} PC; "
                        + ", ".join(f"{t:.0%}: d = {d}" for t, d in dims.items())
                        + f" trên P = {len(evr)}; PC1–PC{self.params['n_show']} giữ {cum[self.params['n_show'] - 1]:.1%} (train n = {n:,}).")
        self._fig_scree(res, evr, cum, dims, n)
        return dims

    def _scores(self, res, ztr, zva):
        res.add_table("score_stats", pd.concat([score_stats(ztr, "train"), score_stats(zva, "val")]))
        m = np.abs(ztr.mean(0)) / ztr.std(0)
        res.add_check("Điểm chiếu train có mean ≈ 0 (§5.2)", m.max() < 1e-4, f"max|mean|/SD = {m.max():.1e}")

    def _association(self, res, z, lab):
        ks = self.params["mi_neighbors"]
        t = association(z, lab, self.params["seed"], ks)
        res.add_table("mutual_info_pc_labels", t)
        ranks = {n: tuple(t[t.label == "cell_type"].sort_values(f"mi_k{n}", ascending=False).component) for n in ks}
        res.add_finding("MI với cell_type (k=5): " + ", ".join(f"PC{r.component} = {r.mi_k5:.2f}"
                                                              for r in t[t.label == "cell_type"].itertuples())
                        + ("; thứ hạng các PC không đổi với n_neighbors " if len(set(ranks.values())) == 1
                           else "; thứ hạng các PC THAY ĐỔI theo n_neighbors ") + "/".join(map(str, ks)) + ".")

    def _silhouette(self, res, pca, xs, lab, dims):
        zs = pca.transform(xs)
        t = pd.DataFrame([{"threshold": th, "d": d, "label": c, "silhouette": silhouette_score(zs[:, :d], lab[c])}
                          for th, d in dims.items() for c in LABELS])
        res.add_table("silhouette", t)
        res.add_finding(f"Silhouette ({len(xs):,} tế bào train chung): " + ", ".join(
            f"d={r.d} {r.label} {r.silhouette:.3f}" for r in t.itertuples()) + ".")

    def _interpret(self, res):
        """Ý nghĩa kết quả, sinh từ các bảng đã tính."""
        th = res.tables["evr_thresholds"].set_index("threshold")
        d90 = int(th.d[self.params["evr_target"]])
        P = len(res.tables["components"])
        res.add_interpretation(f"PCA-90 cần {d90}/{P} thành phần ({d90 / P:.0%} số chiều): sau z-score (trọng số khối {self.params['modality_weighting']}) phương sai "
                               "trải đều trên nhiều chiều, "
                               "nên PCA-90 nén ít; đây là tiêu chí giữ phương sai đã đăng ký, khả năng phân lớp được đánh giá ở bước phân loại (§5.2).")
        mi = res.tables["mutual_info_pc_labels"].groupby("label").mi_k5.max()
        res.add_interpretation(f"MI lớn nhất của PC1–PC{self.params['n_show']}: cell_type {mi['cell_type']:.2f}, DonorID {mi['DonorID']:.2f}, "
                               f"Site {mi['Site']:.2f} nat: các trục đầu mang thông tin loại tế bào"
                               + (" và cả nguồn mẫu (cần lưu ý confounding, §5.2)." if max(mi["DonorID"], mi["Site"]) > 0.1 * mi["cell_type"]
                                  else ", ít phản ánh nguồn mẫu.") + " MI không diễn giải như quan hệ nhân quả.")
        sil = res.tables["silhouette"].set_index(["d", "label"]).silhouette
        res.add_interpretation(f"Silhouette tại d={d90}: cell_type {sil[(d90, 'cell_type')]:.2f}, DonorID {sil[(d90, 'DonorID')]:.2f}; "
                               "là phân tích hậu nghiệm, không dùng để fit PCA hay chọn d (§5.2).")

    def _fig_scree(self, res, evr, cum, dims, n):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
        k = min(100, len(evr))
        a1.plot(np.arange(1, k + 1), evr[:k], "o-", ms=2.5, lw=1)
        a1.set(xlabel="Thành phần", ylabel="EVR", title=f"Scree plot ({k} PC đầu)")
        a2.plot(np.arange(1, len(cum) + 1), cum, lw=1.5)
        for t, d in dims.items():
            a2.axvline(d, color=LINE_C, ls="--", lw=0.8)
            a2.annotate(f"{t:.0%}: d={d}", (d, t), fontsize=7, xytext=(-60, 5), textcoords="offset points")
        a2.set(xlabel="Số thành phần", ylabel="EVR tích lũy", title="EVR tích lũy", ylim=(0, 1.02))
        suptitle(fig, "PCA: phương sai giải thích", n, "train")
        res.add_figure("pca_scree_cumulative", fig, f"EVR từng thành phần và EVR tích lũy; đường đứt = số PC đạt "
                                                    f"{', '.join(f'{t:.0%}' for t in dims)}; train n = {n:,}.")
