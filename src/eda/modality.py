"""Bước EDA `modality`: so sánh RNA (GEX) với protein (ADT) và kiểm chứng ý nghĩa sinh học của nhãn.

Gồm: (1) độ thưa/tổng counts/số feature phát hiện; (2) Spearman cặp gene–protein trùng tên; (3) marker kinh điển
theo lớp; (4) embedding nhà cung cấp (cấu trúc theo batch, UMAP, silhouette). Lý thuyết: docs/eda/modality.md.
"""

from __future__ import annotations

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score

from .base import EDAContext, EDAResult, EDAStep, clr, lognorm, register
from .plots import ADT_C, GEX_C, OKABE, VERMIL, scatter, tag

# Nhóm dòng tế bào (lineage) suy từ tên nhãn; dùng để sắp lớp và tô màu khi có 45 lớp.
LINEAGES = ["Tiền thân", "Hồng cầu", "Mono", "DC", "B/Plasma", "T CD4", "T CD8", "T khác", "NK/ILC"]
LIN_C = {g: OKABE[i] for i, g in enumerate(LINEAGES + ["Khác"])}
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]

T_TOKENS = ["T ", "T reg", "MAIT", "dnT", "gdT"]
B_TOKENS = ["B IGKC", "Transitional B"]
ERY_TOKENS = ["Proerythroblast", "Erythroblast", "Normoblast", "Reticulocyte"]
PROG_TOKENS = ["HSC", "Lymph prog", "G/M prog", "MK/E prog"]

# (modality, feature, mô tả kỳ vọng, các chuỗi con nhận diện lớp kỳ vọng)
MARKERS = [
    ("ADT", "CD14", "Mono CD14+", ["CD14+ Mono"]),
    ("ADT", "CD16", "Mono CD16+ / NK", ["CD16+ Mono", "NK"]),
    ("ADT", "CD19", "B", B_TOKENS + ["Plasma"]),
    ("ADT", "CD20", "B", B_TOKENS),
    ("ADT", "IgD", "B naive/B1", B_TOKENS),
    ("ADT", "CD38", "Plasma / B chuyển tiếp", ["Plasma", "Transitional B"]),
    ("ADT", "CD3", "T", T_TOKENS),
    ("ADT", "CD4", "T CD4", ["CD4+ T", "T reg"]),
    ("ADT", "CD8", "T CD8", ["CD8+ T"]),
    ("ADT", "TCRVa7.2", "MAIT", ["MAIT"]),
    ("ADT", "TCRVd2", "gdT", ["gdT TCRVD2+"]),
    ("ADT", "CD56", "NK/ILC", ["NK", "ILC"]),
    ("ADT", "CD123", "pDC", ["pDC"]),
    ("ADT", "CD1c", "cDC2", ["cDC2"]),
    ("ADT", "CD71", "Hồng cầu sớm", ERY_TOKENS[:2] + ["MK/E prog", "Normoblast"]),
    ("GEX", "CD34", "Tiền thân", PROG_TOKENS),
    ("GEX", "MPO", "G/M prog", ["G/M prog"]),
    ("GEX", "HBB", "Hồng cầu", ERY_TOKENS),
    ("GEX", "LYZ", "Mono/cDC2/G-M", ["Mono", "cDC2", "G/M prog"]),
    ("GEX", "CD14", "Mono CD14+", ["CD14+ Mono"]),
    ("GEX", "FCGR3A", "Mono CD16+ / NK", ["CD16+ Mono", "NK"]),
    ("GEX", "MS4A1", "B", B_TOKENS),
    ("GEX", "CD79A", "B/Plasma", B_TOKENS + ["Plasma"]),
    ("GEX", "IGKC", "B/Plasma IGKC+", ["IGKC+"]),
    ("GEX", "CD3E", "T", T_TOKENS),
    ("GEX", "CD8A", "T CD8", ["CD8+ T", "gdT"]),
    ("GEX", "NKG7", "NK/T độc tế bào", ["NK", "ILC1", "CD57+", "gdT", "MAIT"]),
]
UMAPS = (("GEX_X_umap", "UMAP RNA (GEX)"), ("ADT_X_umap", "UMAP protein (ADT)"))


def _lineage(name: str) -> str:
    if any(t in name for t in PROG_TOKENS):
        return "Tiền thân"
    if any(t in name for t in ERY_TOKENS):
        return "Hồng cầu"
    if "Mono" in name:
        return "Mono"
    if name in ("cDC1", "cDC2", "pDC"):
        return "DC"
    if any(t in name for t in B_TOKENS) or "Plasma" in name:
        return "B/Plasma"
    if name.startswith("CD4+ T") or name == "T reg":
        return "T CD4"
    if name.startswith("CD8+ T"):
        return "T CD8"
    if any(t in name for t in T_TOKENS):
        return "T khác"
    if "NK" in name or "ILC" in name:
        return "NK/ILC"
    return "Khác"


def _ordered_classes(names) -> list[str]:
    rank = {g: i for i, g in enumerate(LINEAGES)}
    return sorted(names, key=lambda n: (rank.get(_lineage(n), len(LINEAGES)), n))


def _rna(ctx: EDAContext, rows: np.ndarray, cols: list[int], chunk: int = 10000) -> np.ndarray:
    """base.lognorm trên MỌI gene GEX của tế bào (library size đầy đủ) rồi mới lấy cột chọn; theo khối hàng."""
    return np.vstack([lognorm(ctx.counts_gex[rows[i:i + chunk]])[:, cols].toarray() for i in range(0, len(rows), chunk)])


def _adt(ctx: EDAContext, rows: np.ndarray, cols: list[int] | None = None) -> np.ndarray:
    """base.clr trên toàn bộ panel ADT (134 protein) rồi lấy cột chọn."""
    C = clr(ctx.counts_adt[rows])
    return C if cols is None else C[:, cols]


@register
class ModalityStep(EDAStep):
    name = "modality"
    title = "So sánh RNA–protein và kiểm chứng ý nghĩa sinh học của nhãn"
    default_params = {
        "scope": "train",  # tế bào dùng cho mọi thống kê (protocol §8.3)
        "n_plot": 20000,  # số tế bào lấy mẫu để vẽ scatter/UMAP (cùng một danh sách cho mọi hình)
        "n_silhouette": 3000,  # số tế bào lấy mẫu ngẫu nhiên (độc lập nhãn) để tính silhouette gộp
        "min_class_cells": 20,  # lớp ít hơn ngưỡng này trong scope không tham gia kiểm tra marker
        "n_silhouette_batch": 1000,  # số tế bào tối đa mỗi batch cho silhouette trong-batch
    }

    def run(self, ctx: EDAContext) -> EDAResult:
        p, res = self.params, EDAResult()
        rows = np.flatnonzero(ctx.scope_mask(p["scope"]))
        self.tag = tag(len(rows), p["scope"])
        plot_rows = np.sort(np.random.default_rng(ctx.seed).choice(rows, min(p["n_plot"], len(rows)), replace=False))
        self.ptag = f"{len(plot_rows):,} tế bào lấy mẫu, scope = {p['scope']}"
        self._modality(ctx, res, rows)
        self._pairs(ctx, res, rows, plot_rows)
        self._markers(ctx, res, rows)
        batch = ctx.obs["batch"].astype(str).to_numpy()
        self._embedding_structure(ctx, res, rows, batch)
        self._fig_umap_cell_type(ctx, res, plot_rows, batch)
        self._fig_umap_by_batch(ctx, res, plot_rows, batch)
        self._fig_umap_donor_site(ctx, res, plot_rows)
        self._silhouette(ctx, res, rows, batch)
        return res

    # ------------------------------------------------------- 1. modality
    def _modality(self, ctx, res, rows):
        q = ctx.qc_metrics.iloc[rows]
        per_cell, recs = {}, []
        for mod, F, tot, det in (("GEX", len(ctx.gex_names), q.rna_total, q.rna_n_genes),
                                 ("ADT", len(ctx.adt_names), q.adt_total, q.adt_n)):
            per_cell[mod] = (tot.to_numpy(), det.to_numpy() / F, F)
            recs.append({"modality": mod, "n_features": F, "n_cells": len(rows), "sparsity": 1 - det.sum() / (len(rows) * F),
                         "total_median": tot.median(), "total_q1": tot.quantile(.25), "total_q3": tot.quantile(.75),
                         "detected_median": det.median(), "detected_frac_median": (det / F).median(),
                         "cells_zero_total": int((tot == 0).sum())})
        df = pd.DataFrame(recs).set_index("modality")
        res.add_table("modality_summary", df.reset_index())
        g, a = df.loc["GEX"], df.loc["ADT"]
        res.add_check("ADT ít thưa hơn GEX", a.sparsity < g.sparsity, f"sparsity GEX={g.sparsity:.3f}, ADT={a.sparsity:.3f}")
        rho = stats.spearmanr(q.rna_total, q.adt_total).statistic
        res.add_finding(f"Độ thưa RNA {g.sparsity:.1%} vs ADT {a.sparsity:.1%}; trung vị mỗi tế bào phát hiện "
                        f"{g.detected_frac_median:.1%} gene và {a.detected_frac_median:.1%} protein ({self.tag}).")
        res.add_finding(f"Spearman tổng counts RNA – ADT theo tế bào ρ = {rho:.2f} ({self.tag}).")
        self._fig_modality(res, df, per_cell)

    def _fig_modality(self, res, df, per_cell):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        names = {"GEX": "RNA (GEX)", "ADT": "Protein (ADT)"}
        ax[0].bar(list(names.values()), df.sparsity, color=[GEX_C, ADT_C])
        for i, v in enumerate(df.sparsity):
            ax[0].text(i, v + 0.01, f"{v:.1%}", ha="center")
        ax[0].set(ylim=(0, 1.05), ylabel="Tỷ lệ giá trị 0", title="Độ thưa")
        for mod, col in (("GEX", GEX_C), ("ADT", ADT_C)):
            tot, frac, F = per_cell[mod]
            ax[1].hist(np.log10(tot + 1), bins=80, color=col, alpha=.6, label=names[mod])
            step = max(1, int(np.ceil(F / 80)))  # mỗi bin chứa đúng `step` giá trị k/F (tránh răng cưa với panel nhỏ)
            ax[2].hist(frac, bins=(np.arange(0, F + step + 1, step) - .5) / F, color=col, alpha=.6, label=names[mod])
        ax[1].set(xlabel=r"$\log_{10}$(tổng counts + 1)", ylabel="Số tế bào", title="Tổng counts mỗi tế bào")
        ax[2].set(xlabel="Tỷ lệ feature có count > 0", ylabel="Số tế bào", title="Feature phát hiện mỗi tế bào")
        ax[2].legend(frameon=False)
        fig.suptitle(f"RNA và protein — {self.tag}", y=1.02)
        res.add_figure("modality_overview", fig, f"Độ thưa, tổng counts và tỷ lệ feature phát hiện theo modality, {self.tag}.")

    # ------------------------------------------------- 2. matched pairs
    def _pairs(self, ctx, res, rows, plot_rows):
        shared = [nm for nm in ctx.adt_names if nm in set(ctx.gex_names)]
        acols = [ctx.adt_names.get_loc(nm) for nm in shared]
        R = _rna(ctx, rows, [ctx.gex_names.get_loc(nm) for nm in shared])
        C = _adt(ctx, rows, acols)
        rhos = np.array([stats.spearmanr(R[:, i], C[:, i]).statistic for i in range(len(shared))])
        df = pd.DataFrame({
            "feature": shared, "spearman_rho": rhos, "rna_zero_frac": (R == 0).mean(0),
            "adt_zero_count_frac": 1 - ctx.counts_adt[rows][:, acols].getnnz(axis=0) / len(rows),
            "rna_mean_logcp10k": R.mean(0), "adt_mean_clr": C.mean(0), "n_cells": len(rows),
        }).sort_values("spearman_rho", ascending=False, ignore_index=True)
        res.add_table("matched_pairs", df)
        med = float(np.nanmedian(rhos))
        res.add_check("Trung vị ρ RNA–protein > 0", med > 0, f"trung vị ρ={med:.3f} trên {len(shared)} cặp")
        res.add_finding(f"{len(shared)} cặp gene–protein trùng tên: trung vị ρ = {med:.2f}, "
                        f"{int((rhos > 0.3).sum())} cặp ρ > 0,3, {int((rhos < 0).sum())} cặp ρ < 0.")
        res.add_finding(f"Spearman giữa tỷ lệ 0 của RNA và ρ theo cặp = {stats.spearmanr(df.rna_zero_frac, df.spearman_rho).statistic:.2f}.")
        self._fig_pairs_rho(res, df, med)
        self._fig_pairs_scatter(ctx, res, df, R, C, shared, np.searchsorted(rows, plot_rows))

    def _fig_pairs_rho(self, res, df, med):
        fig, ax = plt.subplots(figsize=(7, max(5, 0.22 * len(df))))
        d = df[::-1]
        ax.barh(d.feature, d.spearman_rho, color=np.where(d.spearman_rho >= 0, GEX_C, VERMIL))
        ax.axvline(med, ls="--", c="k", lw=1, label=f"trung vị ρ = {med:.2f}")
        ax.axvline(0, c="grey", lw=.8)
        ax.set(xlabel="Spearman ρ (RNA log1p CP10k vs ADT CLR)", ylabel="Cặp gene–protein",
               title=f"Tương quan RNA–protein theo cặp trùng tên\n{self.tag}")
        ax.legend(frameon=False, loc="lower right")
        res.add_figure("matched_pairs_rho", fig, f"Spearman ρ của {len(df)} cặp gene–protein trùng tên, {self.tag}.")

    def _fig_pairs_scatter(self, ctx, res, df, R, C, shared, pi):
        picks = list(df.feature.head(3)) + list(df.feature.tail(3))
        jit = np.random.default_rng(ctx.seed).uniform(-.04, .04, len(pi))
        fig, axs = plt.subplots(2, 3, figsize=(13, 8))
        for axx, nm in zip(axs.ravel(), picks):
            i = shared.index(nm)
            scatter(axx, R[pi, i] + jit, C[pi, i], s=1, alpha=.15, color=GEX_C)
            axx.set(title=f"{nm}: ρ = {df.set_index('feature').spearman_rho[nm]:.2f}", xlabel="RNA log1p(CP10k) + nhiễu",
                    ylabel="ADT CLR")
        fig.suptitle(f"RNA vs protein: 3 cặp ρ cao nhất (trên), 3 cặp thấp nhất (dưới) — {self.ptag}", y=1.0)
        fig.tight_layout()
        res.add_figure("matched_pairs_scatter", fig, f"RNA vs protein cho 6 cặp ρ cao/thấp nhất, {self.ptag}.")

    # ------------------------------------------------------- 3. markers
    def _markers(self, ctx, res, rows):
        labels = ctx.obs["cell_type"].astype(str).to_numpy()[rows]
        counts = pd.Series(labels).value_counts()
        classes = _ordered_classes(counts.index[counts >= self.params["min_class_cells"]])
        avail = [m for m in MARKERS if m[1] in (ctx.adt_names if m[0] == "ADT" else ctx.gex_names)]
        vals = {}
        for mod, fn, names in (("GEX", _rna, ctx.gex_names), ("ADT", _adt, ctx.adt_names)):
            ms = [m for m in avail if m[0] == mod]
            V = fn(ctx, rows, [names.get_loc(m[1]) for m in ms])
            vals.update({f"{mod} {m[1]}": V[:, i] for i, m in enumerate(ms)})
        means = pd.DataFrame(vals).groupby(labels).mean().loc[classes, [f"{m[0]} {m[1]}" for m in avail]]
        Z = np.nan_to_num(stats.zscore(means.to_numpy(), axis=0)).T  # z giữa các lớp; marker hằng ⇒ 0
        recs, expected = self._marker_checks(res, avail, classes, means.to_numpy().T, Z)
        long = means.T.reset_index(names="feature")
        res.add_table("marker_class_means", long)
        tested = [r for r in recs if r["passed"] is not None]
        res.add_finding(f"Marker: {sum(r['passed'] for r in tested)}/{len(tested)} có lớp trung bình cao nhất thuộc dòng kỳ vọng "
                        f"({len(classes)} lớp có ≥ {self.params['min_class_cells']} tế bào, {self.tag}).")
        self._fig_markers(res, avail, classes, Z, expected, recs)

    @staticmethod
    def _marker_checks(res, avail, classes, means, Z):
        recs, expected = [], np.zeros_like(Z, dtype=bool)
        for r, (mod, feat, desc, toks) in enumerate(avail):
            expected[r] = [any(t in c for t in toks) for c in classes]
            o = np.argsort(-means[r])
            ok = bool(expected[r, o[0]]) if expected[r].any() else None  # lớp kỳ vọng bị loại ⇒ không kiểm được
            recs.append({"modality": mod, "feature": feat, "expected": desc, "top1": classes[o[0]], "top2": classes[o[1]],
                         "top3": classes[o[2]], "top1_mean": means[r, o[0]], "top1_z": Z[r, o[0]], "passed": ok})
            if ok is not None:
                res.add_check(f"Marker {mod} {feat} cao nhất ở {desc}", ok,
                              f"lớp cao nhất: {classes[o[0]]} (z={Z[r, o[0]]:.2f}); tiếp theo: {classes[o[1]]}, {classes[o[2]]}")
        res.add_table("marker_checks", pd.DataFrame(recs))
        return recs, expected

    def _fig_markers(self, res, avail, classes, Z, expected, recs):
        fig, ax = plt.subplots(figsize=(max(12, 0.36 * len(classes) + 4), 0.36 * len(avail) + 3.5))
        im = ax.imshow(np.clip(Z, -3, 3), cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
        for r in range(len(avail)):
            for c in np.flatnonzero(expected[r]):
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False, ec="k", lw=.7))
            ok = recs[r]["passed"] is not False
            ax.text(classes.index(recs[r]["top1"]), r, "●" if ok else "✕", ha="center", va="center",
                    fontsize=8 if ok else 12, fontweight="bold", path_effects=HALO)
        ax.set_xticks(range(len(classes)), [f"{c}  [{_lineage(c)}]" for c in classes], rotation=90, fontsize=8)
        ax.set_yticks(range(len(avail)), [f"{m[0]} {m[1]}  → {m[2]}" for m in avail], fontsize=8)
        ax.set(xlabel="Lớp cell_type [nhóm dòng]", ylabel="Marker → dòng kỳ vọng",
               title=f"Trung bình marker theo lớp (z giữa các lớp) — {self.tag}\nkhung = lớp kỳ vọng · ● đúng · ✕ sai")
        fig.colorbar(im, ax=ax, fraction=.02, pad=.01, label="z (cắt ±3)")
        res.add_figure("marker_heatmap", fig, f"z-score trung bình {len(avail)} marker theo {len(classes)} lớp, {self.tag}.")

    # ---------------------------------------------------- 4. embeddings
    def _embedding_structure(self, ctx, res, rows, batch):
        """Phát hiện (không phải kiểm chứng): R² CLR → ADT_X_pca[:,0] trong từng batch so với gộp."""
        C, obsm = _adt(ctx, rows), ctx.adata.obsm
        Ea, Eg = np.asarray(obsm["ADT_X_pca"])[rows, 0], np.asarray(obsm["GEX_X_pca"])[rows, 0]
        b = batch[rows]
        r2 = lambda s: LinearRegression().fit(C[s], Ea[s]).score(C[s], Ea[s])
        groups = [(x, b == x) for x in sorted(np.unique(b))] + [("GỘP mọi batch", np.ones(len(rows), bool))]
        bdf = pd.DataFrame([{"batch": x, "n_cells": int(s.sum()), "r2_clr_to_ADT_pc1": r2(s),
                             "ADT_pc1_mean_over_sd": Ea[s].mean() / Ea.std(), "GEX_pc1_mean_over_sd": Eg[s].mean() / Eg.std()}
                            for x, s in groups])
        res.add_table("embedding_batch_structure", bdf)
        within, pooled = bdf.r2_clr_to_ADT_pc1.iloc[:-1], bdf.r2_clr_to_ADT_pc1.iloc[-1]
        res.add_finding(f"R² CLR → ADT_X_pca[:,0]: trong batch {within.min():.4f}–{within.max():.4f}, gộp {pooled:.2f} ⇒ "
                        + ("embedding obsm tính riêng từng batch, chỉ đọc trong batch." if within.min() > 0.99 and pooled < 0.9
                           else "không thấy dấu hiệu tính riêng từng batch."))

    def _fig_umap_cell_type(self, ctx, res, plot_rows, batch):
        pb = batch[plot_rows]
        ref_b = pd.Series(pb).value_counts().index[0]  # batch có nhiều tế bào mẫu nhất
        rr = plot_rows[pb == ref_b]
        ct = ctx.obs["cell_type"].astype(str).to_numpy()
        classes = _ordered_classes(np.unique(ct[plot_rows]))
        num = {c: i + 1 for i, c in enumerate(classes)}
        fig, axs = plt.subplots(1, 2, figsize=(16, 7.5))
        for axx, (k, t) in zip(axs, UMAPS):
            E = np.asarray(ctx.adata.obsm[k])[rr]
            scatter(axx, E[:, 0], E[:, 1], color=[LIN_C[_lineage(c)] for c in ct[rr]], s=4, alpha=.6)
            for c in np.unique(ct[rr]):
                sel = ct[rr] == c
                if sel.sum() >= 5:
                    axx.text(*np.median(E[sel], 0), str(num[c]), fontsize=8, ha="center", va="center", fontweight="bold",
                             path_effects=HALO)
            axx.set(title=f"{t} — batch {ref_b}", xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
        fig.legend(handles=[Line2D([], [], marker="o", ls="", color=LIN_C[_lineage(c)], label=f"{num[c]:>2}. {c}") for c in classes],
                   loc="center left", bbox_to_anchor=(1.0, .5), fontsize=7.5, ncol=1 if len(classes) <= 25 else 2,
                   frameon=False, title="Lớp (màu = nhóm dòng)", handletextpad=.2, columnspacing=.8)
        fig.suptitle(f"Embedding nhà cung cấp theo cell_type — batch {ref_b}, {len(rr):,} tế bào", y=1.0)
        fig.tight_layout()
        res.add_figure("umap_cell_type", fig, f"UMAP RNA và protein của batch {ref_b} ({len(rr):,} tế bào), màu theo dòng tế bào.")

    def _fig_umap_by_batch(self, ctx, res, plot_rows, batch):
        batches = sorted(np.unique(batch[plot_rows]))
        ct, donor, E = ctx.obs["cell_type"].astype(str).to_numpy(), ctx.donor.to_numpy(), np.asarray(ctx.adata.obsm["GEX_X_umap"])
        nr = int(np.ceil(len(batches) / 4))
        fig, axs = plt.subplots(nr, 4, figsize=(16, 3.8 * nr), squeeze=False)
        for axx, b in zip(axs.ravel(), batches):
            rb = plot_rows[batch[plot_rows] == b]
            scatter(axx, E[rb, 0], E[rb, 1], color=[LIN_C[_lineage(c)] for c in ct[rb]], s=1.5, alpha=.6)
            axx.set(title=f"{b} (donor {donor[rb][0]}, n={len(rb):,})", xticks=[], yticks=[])
        for axx in axs.ravel()[len(batches):]:
            axx.axis("off")
        fig.legend(handles=[Line2D([], [], marker="o", ls="", color=LIN_C[g], label=g) for g in LINEAGES],
                   loc="center left", bbox_to_anchor=(1.0, .5), frameon=False, title="Nhóm dòng")
        fig.supxlabel("UMAP RNA 1"); fig.supylabel("UMAP RNA 2")
        fig.suptitle(f"GEX_X_umap theo từng batch — {self.ptag}", y=1.0)
        fig.tight_layout()
        res.add_figure("umap_by_batch", fig, f"GEX_X_umap của {len(batches)} batch, màu theo dòng tế bào, {self.ptag}.")

    def _fig_umap_donor_site(self, ctx, res, plot_rows):
        order = np.random.default_rng(ctx.seed).permutation(len(plot_rows))  # tránh nhóm vẽ sau che nhóm vẽ trước
        fig, axs = plt.subplots(2, 2, figsize=(14, 13))
        for r, (k, t) in enumerate(UMAPS):
            E = np.asarray(ctx.adata.obsm[k])[plot_rows][order]
            for c, key in enumerate(("DonorID", "Site")):
                v = ctx.obs[key].astype(str).to_numpy()[plot_rows][order]
                cmap = {x: OKABE[i] for i, x in enumerate(sorted(np.unique(v)))}
                scatter(axs[r, c], E[:, 0], E[:, 1], color=[cmap[x] for x in v], s=1.5, alpha=.5)
                axs[r, c].legend(handles=[Line2D([], [], marker="o", ls="", color=col, label=x) for x, col in cmap.items()],
                                 loc="center left", bbox_to_anchor=(1, .5), frameon=False, title=key, fontsize=8)
                axs[r, c].set(title=f"{t} gộp mọi batch — {key}", xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
        fig.suptitle(f"Embedding nhà cung cấp gộp các batch — {self.ptag}", y=1.0)
        fig.tight_layout()
        res.add_figure("umap_donor_site", fig, f"UMAP RNA/protein gộp mọi batch, màu theo DonorID và Site, {self.ptag}.")

    def _silhouette(self, ctx, res, rows, batch):
        p, obsm, rng = self.params, ctx.adata.obsm, np.random.default_rng(ctx.seed)
        sil_rows = np.sort(rng.choice(rows, min(p["n_silhouette"], len(rows)), replace=False))
        lab = {k: ctx.obs[k].astype(str).to_numpy() for k in ("cell_type", "DonorID", "Site")}
        per_batch = [np.sort(rng.choice(rb, min(p["n_silhouette_batch"], len(rb)), replace=False))
                     for rb in (rows[batch[rows] == b] for b in sorted(np.unique(batch[rows])))]
        recs = []
        for k in ("GEX_X_pca", "ADT_X_pca"):
            E = np.asarray(obsm[k])
            recs += [{"embedding": k, "mode": "gộp", "batch": "ALL", "label": key, "n_cells": len(sil_rows),
                      "silhouette": silhouette_score(E[sil_rows], lab[key][sil_rows])} for key in lab]
            recs += [{"embedding": k, "mode": "trong batch", "batch": batch[rb[0]], "label": "cell_type", "n_cells": len(rb),
                      "silhouette": silhouette_score(E[rb], lab["cell_type"][rb]) if len(set(lab["cell_type"][rb])) > 1 else np.nan}
                     for rb in per_batch]
        sdf = pd.DataFrame(recs)
        res.add_table("silhouette", sdf)
        for emb, g in sdf.groupby("embedding", sort=False):
            wb, pooled = g[g["mode"] == "trong batch"].silhouette, g[g["mode"] == "gộp"].set_index("label").silhouette
            res.add_check(f"{emb}: silhouette cell_type trong từng batch > 0", wb.min() > 0,
                          f"min={wb.min():.3f}, trung bình={wb.mean():.3f}, max={wb.max():.3f} trên {len(wb)} batch")
            res.add_finding(f"Silhouette {emb} theo cell_type: trong batch trung bình {wb.mean():.3f}; gộp {pooled['cell_type']:.3f} "
                            f"(gộp không diễn giải được vì tọa độ khác nhau giữa batch).")
        self._fig_silhouette(res, sdf, len(per_batch), len(sil_rows))

    def _fig_silhouette(self, res, sdf, n_batch, n_sil):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        w = .38
        for i, (emb, col, hatch) in enumerate((("GEX_X_pca", GEX_C, ""), ("ADT_X_pca", ADT_C, "//"))):
            g = sdf[sdf.embedding == emb]
            wb, pooled = g[g["mode"] == "trong batch"].silhouette, g[g["mode"] == "gộp"].set_index("label").silhouette
            v = [wb.mean(), pooled["cell_type"], pooled["DonorID"], pooled["Site"]]
            xs = np.arange(4) + (i - .5) * w
            ax.bar(xs, v, w, color=col, hatch=hatch, label=emb)
            ax.errorbar(xs[0], v[0], yerr=[[v[0] - wb.min()], [wb.max() - v[0]]], color="k", capsize=4, lw=1)
        ax.axhline(0, c="grey", lw=.8)
        ax.set_xticks(range(4), ["cell_type\n(trong batch)", "cell_type\n(gộp)", "DonorID\n(gộp)", "Site\n(gộp)"])
        ax.set(ylabel="Silhouette (Euclid)", title=f"Silhouette trên PCA nhà cung cấp — scope = {self.params['scope']}")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        res.add_figure("silhouette", fig, f"Silhouette trong batch (TB {n_batch} batch, min–max) và gộp ({n_sil:,} tế bào).")
