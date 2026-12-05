"""
PCA theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.2 + Bảng 3 (TN2); cấu hình configs/pca.yaml; lý thuyết docs/pca.md.

Fit PCA trên ma trận 2.134 đặc trưng đã tiền xử lý của train (donor split), transform validation.
Giữ max(dims, floor(P/3)) thành phần (PCA lồng nhau: d nhỏ = tiền tố của d lớn).
"""

from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import silhouette_score

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep
from src.eda.plots import LINE_C, OKABE, heatmap_text, scatter, suptitle
from src.preprocessing import pipeline
from src.preprocessing.pipeline import ASSIGNMENTS, fitted

CONFIG = ROOT / "configs" / "pca.yaml"
LABELS = ("cell_type", "DonorID", "Site")
ETA2_LEVELS = ((0.14, "lớn"), (0.06, "trung bình"), (0.01, "nhỏ"), (0.0, "không đáng kể"))  # Cohen (1988)
SIL_LEVELS = ((0.5, "cấu trúc rõ"), (0.25, "cấu trúc yếu"), (-1.0, "cụm chồng lấn nhiều"))   # Kaufman & Rousseeuw (1990)


def level(x: float, levels) -> str:
    return next(name for cut, name in levels if x >= cut)


def score_stats(z: np.ndarray, split: str) -> pd.DataFrame:
    """§5.2: mean, median, variance, SD, min, max, tứ phân vị của điểm chiếu từng thành phần."""
    q = np.percentile(z, [25, 50, 75], axis=0)
    return pd.DataFrame({"component": np.arange(1, z.shape[1] + 1), "split": split, "mean": z.mean(0),
                         "median": q[1], "variance": z.var(0, ddof=1), "sd": z.std(0, ddof=1),
                         "min": z.min(0), "q1": q[0], "q3": q[2], "max": z.max(0)})


def association(z: np.ndarray, lab: dict[str, np.ndarray], seed: int) -> pd.DataFrame:
    """§5.2: MI, η² (ANOVA một yếu tố), Kruskal–Wallis + η²_H của từng chiều với từng nhãn (dùng chung PCA/totalVI)."""
    rows = []
    for k, y in lab.items():
        groups = [np.flatnonzero(y == g) for g in np.unique(y)]
        mi = mutual_info_classif(z, y, random_state=seed)
        for j in range(z.shape[1]):
            f, pf = stats.f_oneway(*[z[g, j] for g in groups])
            h, ph = stats.kruskal(*[z[g, j] for g in groups])
            dfb, dfw = len(groups) - 1, len(y) - len(groups)
            rows.append({"label": k, "component": j + 1, "mutual_info": mi[j], "anova_F": f, "anova_p": pf,
                         "eta2": f * dfb / (f * dfb + dfw), "kruskal_H": h, "kruskal_p": ph,
                         "eta2_H": (h - len(groups) + 1) / (len(y) - len(groups))})
    return pd.DataFrame(rows)


class PCAStep(EDAStep):
    name = "pca"
    title = "PCA trên 2.134 đặc trưng (fit trên train donor split)"
    default_params = {k: yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["pca"][k]  # khối pca dùng chung với notebook
                      for k in ("dims", "n_show", "n_plot_cells", "seed")}
    depends = [ASSIGNMENTS, pipeline.CONFIG, ROOT / "src" / "preprocessing" / "pipeline.py"]

    def run(self, ctx: EDAContext) -> EDAResult:
        res, p = EDAResult(), self.params
        _, xtr, xva, rows = fitted(ctx)
        d_reg = xtr.shape[1] // 3
        pca = PCA(n_components=max(*p["dims"], d_reg), svd_solver="covariance_eigh").fit(xtr)
        ztr, zva = pca.transform(xtr), pca.transform(xva)
        lab = {k: ctx.obs[k].astype(str).to_numpy()[rows["train"]] for k in LABELS}
        sample = np.random.default_rng(p["seed"]).choice(len(ztr), min(p["n_plot_cells"], len(ztr)), replace=False)

        self._variance(res, pca, d_reg)
        self._scores(res, ztr, zva)
        self._association(res, ztr[:, :p["n_show"]], lab)
        self._silhouette(res, ztr, lab, sample)
        res.add_table("plot_sample_cells", pd.DataFrame({"cell_id": ctx.adata.obs_names[rows["train"][sample]]}))
        k, f = max(p["dims"]), ctx.out_dir / self.name / "embeddings" / "pca.npz"  # cho đánh giá/phân loại; d nhỏ = tiền tố
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, z_train=ztr[:, :k].astype(np.float32), z_val=zva[:, :k].astype(np.float32),
                 cell_id_train=ctx.adata.obs_names[rows["train"]].to_numpy(str), cell_id_val=ctx.adata.obs_names[rows["val"]].to_numpy(str))
        self._fig_scree(res, pca, d_reg, len(ztr))
        for k in LABELS:
            self._fig_pairs(res, ztr[sample, :p["n_show"]], lab[k][sample], k)
        self._fig_box(res, ztr[:, :p["n_show"]], lab["cell_type"])
        self._interpret(res)
        return res

    def _variance(self, res, pca, d_reg):
        evr = pca.explained_variance_ratio_
        cum = np.cumsum(evr)
        res.add_table("components", pd.DataFrame({"component": np.arange(1, len(evr) + 1), "eigenvalue": pca.explained_variance_,
                                                  "evr": evr, "evr_cumulative": cum}))
        dims = [*self.params["dims"], self.params["n_show"], d_reg]
        res.add_table("evr_by_d", pd.DataFrame({"d": dims, "evr_cumulative": cum[np.array(dims) - 1]}))
        res.add_check("EVR giảm dần, tổng ≤ 1", bool(np.all(np.diff(evr) <= 1e-12) and cum[-1] <= 1 + 1e-9),
                      f"EVR tích lũy tại {len(evr)} thành phần = {cum[-1]:.3f}")
        res.add_finding("EVR tích lũy: " + ", ".join(f"d={d}: {cum[d - 1]:.1%}" for d in dims) + ".")

    def _scores(self, res, ztr, zva):
        res.add_table("score_stats", pd.concat([score_stats(ztr, "train"), score_stats(zva, "val")]))
        m = np.abs(ztr.mean(0)) / ztr.std(0)
        res.add_check("Điểm chiếu train có mean ≈ 0 (§5.2)", m.max() < 1e-4, f"max|mean|/SD = {m.max():.1e}")

    def _association(self, res, z, lab):
        t = association(z, lab, self.params["seed"])
        res.add_table("association_pc_labels", t)
        self._fig_assoc(res, t, len(z))
        best = t.loc[t.groupby("label").eta2.idxmax()]
        res.add_finding("η² lớn nhất: " + ", ".join(f"{r.label} PC{r.component} = {r.eta2:.2f}" for r in best.itertuples()) + ".")

    def _silhouette(self, res, ztr, lab, sample):
        rows = [{"d": d, "label": k, "silhouette": silhouette_score(ztr[sample, :d], lab[k][sample])}
                for d in self.params["dims"] for k in LABELS]
        t = pd.DataFrame(rows)
        res.add_table("silhouette", t)
        res.add_finding("Silhouette (mẫu train): " + ", ".join(f"d={r.d} {r.label} {r.silhouette:.3f}" for r in t.itertuples()) + ".")

    def _interpret(self, res):
        """Ý nghĩa kết quả, sinh từ các bảng đã tính (ngưỡng: docs/pca.md)."""
        evr = res.tables["evr_by_d"].set_index("d").evr_cumulative
        dims, k = self.params["dims"], self.params["n_show"]
        res.add_interpretation(f"{k} PC đầu giữ {evr[k]:.0%}, {max(dims)} PC giữ {evr[max(dims)]:.0%} phương sai: phương sai trải "
                               f"trên rất nhiều chiều, nên chọn d bằng hiệu quả phân loại trên validation (§5.2) thay vì theo EVR.")
        best = res.tables["association_pc_labels"].groupby("label").eta2.max()
        res.add_interpretation(f"η² lớn nhất với cell_type = {best['cell_type']:.2f} ({level(best['cell_type'], ETA2_LEVELS)}); với DonorID "
                               f"= {best['DonorID']:.2f} ({level(best['DonorID'], ETA2_LEVELS)}), Site = {best['Site']:.2f} "
                               f"({level(best['Site'], ETA2_LEVELS)}): các PC đầu chủ yếu mã hóa loại tế bào"
                               + (", nhưng vẫn mang một phần khác biệt nguồn mẫu." if max(best["DonorID"], best["Site"]) >= 0.06 else "."))
        sil = res.tables["silhouette"].pivot(index="d", columns="label", values="silhouette")
        d0 = min(dims)
        res.add_interpretation(f"Silhouette theo cell_type tại d={d0} là {sil.loc[d0, 'cell_type']:.2f} ({level(sil.loc[d0, 'cell_type'], SIL_LEVELS)}), "
                               f"cao hơn DonorID ({sil.loc[d0, 'DonorID']:.2f}): tế bào gần nhau theo loại hơn theo donor, nhưng các lớp "
                               "vẫn chồng lấn nên cần bộ phân loại có giám sát thay vì chỉ dựa vào khoảng cách.")
        if sil["cell_type"].is_monotonic_decreasing:
            res.add_interpretation(f"Silhouette giảm khi tăng d ({' → '.join(f'{v:.2f}' for v in sil['cell_type'])}): các chiều thêm vào ít "
                                   "thông tin về cell_type và làm loãng khoảng cách; gợi ý d nhỏ có lợi cho K-Means.")

    def _fig_scree(self, res, pca, d_reg, n):
        evr, cum = pca.explained_variance_ratio_, np.cumsum(pca.explained_variance_ratio_)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
        k = max(self.params["dims"])
        a1.plot(np.arange(1, k + 1), evr[:k], "o-", ms=2.5, lw=1)
        a1.set(xlabel="Thành phần", ylabel="EVR", title="Scree plot")
        a2.plot(np.arange(1, len(cum) + 1), cum, lw=1.5)
        for d in [*self.params["dims"], d_reg]:
            a2.axvline(d, color=LINE_C, ls="--", lw=0.8)
            a2.annotate(f"d={d}", (d, cum[d - 1]), fontsize=7, xytext=(3, -10), textcoords="offset points")
        a2.set(xlabel="Số thành phần", ylabel="EVR tích lũy", title="Phương sai giải thích tích lũy", ylim=(0, 1))
        suptitle(fig, "PCA: phương sai giải thích", n, "train")
        res.add_figure("pca_scree_cumulative", fig, f"EVR từng thành phần và EVR tích lũy đến d = {len(cum)}, train n = {n:,}.")

    def _fig_pairs(self, res, z, y, label):
        cats = np.unique(y)
        cmap = OKABE if len(cats) <= len(OKABE) else [*plt.cm.tab20.colors, *plt.cm.tab20b.colors]
        color = dict(zip(cats, cmap))
        pairs = list(combinations(range(z.shape[1]), 2))
        fig, axes = plt.subplots(3, 5, figsize=(17, 10))
        for ax, (i, j) in zip(axes.flat, pairs):
            scatter(ax, z[:, i], z[:, j], color=[color[c] for c in y], s=2, alpha=0.5)
            ax.set(xlabel=f"PC{i + 1}", ylabel=f"PC{j + 1}")
        handles = [plt.Line2D([], [], marker="o", ls="", color=color[c], label=c) for c in cats]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7, ncol=1 + len(cats) // 25)
        suptitle(fig, f"PC1–PC6: 15 cặp, tô theo {label}", len(z), "train (mẫu)")
        fig.tight_layout()
        res.add_figure(f"pca_pairs_{label}", fig, f"15 cặp PC1–PC6 tô theo {label}, {len(z):,} tế bào train (seed {self.params['seed']}).")

    def _fig_box(self, res, z, y):
        order = pd.Series(z[:, 0]).groupby(y).median().sort_values().index
        fig, axes = plt.subplots(z.shape[1], 1, figsize=(14, 2.2 * z.shape[1]), sharex=True)
        for j, ax in enumerate(axes):
            ax.boxplot([z[y == c, j] for c in order], showfliers=False, widths=0.6)
            ax.set_ylabel(f"PC{j + 1}")
        axes[-1].set_xticks(range(1, len(order) + 1), order, rotation=90, fontsize=7)
        suptitle(fig, "Điểm PC1–PC6 theo cell_type", len(z), "train")
        res.add_figure("pca_box_by_celltype", fig, f"Boxplot điểm PC1–PC6 theo cell_type (sắp theo median PC1), train n = {len(z):,}.")

    def _fig_assoc(self, res, t, n):
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
        for ax, col in zip(axes, ("eta2", "mutual_info")):
            m = t.pivot(index="label", columns="component", values=col).loc[list(LABELS)]
            im = ax.imshow(m.to_numpy(), cmap="Blues", aspect="auto")
            heatmap_text(ax, im, m.to_numpy(), fmt="{:.2f}")
            ax.set(xticks=range(m.shape[1]), xticklabels=[f"PC{c}" for c in m.columns], yticks=range(3),
                   yticklabels=m.index, title={"eta2": "η² (ANOVA)", "mutual_info": "Mutual information"}[col])
        suptitle(fig, "Liên hệ PC1–PC6 với nhãn", n, "train")
        res.add_figure("pca_association", fig, f"η² và mutual information của PC1–PC6 với cell_type/DonorID/Site, train n = {n:,}.")
