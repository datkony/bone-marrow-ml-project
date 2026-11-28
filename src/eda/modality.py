"""
Bước EDA `modality`: so sánh RNA (GEX) với protein (ADT) và kiểm chứng ý nghĩa sinh học của nhãn.

Gồm 4 phần: (1) độ thưa/tổng counts/số feature phát hiện theo modality; (2) tương quan Spearman
giữa cặp gene–protein trùng tên; (3) kiểm tra marker kinh điển theo lớp; (4) embedding do nhà cung
cấp tính sẵn (UMAP/PCA) + silhouette theo cell_type, DonorID, Site. Lý thuyết: docs/eda/modality.md.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score

from .base import EDAContext, EDAResult, EDAStep, clr, lognorm, register

GEX_COLOR, ADT_COLOR = "#0072B2", "#E69F00"
# Okabe–Ito (an toàn cho người mù màu) + xám cho nhóm thứ 9.
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442", "#000000", "#999999"]

# Nhóm dòng tế bào (lineage) suy từ tên nhãn; dùng để sắp lớp và tô màu khi có 45 lớp.
LINEAGES = ["Tiền thân", "Hồng cầu", "Mono", "DC", "B/Plasma", "T CD4", "T CD8", "T khác", "NK/ILC"]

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
    ("ADT", "CD141", "cDC1", ["cDC1"]),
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
    """base.lognorm trên MỌI gene GEX của tế bào (library size đầy đủ) rồi mới lấy cột chọn; theo khối hàng để tiết kiệm RAM."""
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
        "n_silhouette": 3000,  # số tế bào lấy mẫu ngẫu nhiên (độc lập nhãn) để tính silhouette
        "min_class_cells": 20,  # lớp ít hơn ngưỡng này trong scope không tham gia kiểm tra marker
        "n_silhouette_batch": 1000,  # số tế bào tối đa mỗi batch cho silhouette trong-batch
    }

    # ------------------------------------------------------------------ run
    def run(self, ctx: EDAContext) -> EDAResult:
        p = self.params
        res = EDAResult()
        scope = p["scope"]
        mask = ctx.scope_mask(scope)
        rows = np.flatnonzero(mask)
        n = len(rows)
        tag = f"scope={scope}, n={n:,} tế bào"
        rng = np.random.default_rng(ctx.seed)
        plot_rows = np.sort(rng.choice(rows, min(p["n_plot"], n), replace=False))
        sil_rows = np.sort(np.random.default_rng(ctx.seed).choice(rows, min(p["n_silhouette"], n), replace=False))

        self._modality(ctx, res, rows, tag)
        self._pairs(ctx, res, rows, plot_rows, tag)
        self._markers(ctx, res, rows, tag)
        self._embeddings(ctx, res, rows, plot_rows, sil_rows, scope)
        return res

    # ------------------------------------------------------- 1. modality
    def _modality(self, ctx, res, rows, tag):
        recs, per_cell = [], {}
        for mod, M in (("GEX", ctx.counts_gex), ("ADT", ctx.counts_adt)):
            explicit_zeros = M.nnz - int(np.count_nonzero(M.data))
            res.add_check(
                f"{mod}: không lưu số 0 tường minh",
                explicit_zeros == 0,
                f"{explicit_zeros} số 0 tường minh trong {M.nnz:,} phần tử lưu; nếu >0 thì số feature phát hiện bị đếm sai",
            )
            det = np.diff(M.indptr)[rows]
            tot = np.asarray(M.sum(axis=1)).ravel()[rows]
            F = M.shape[1]
            sparsity = 1 - det.sum() / (len(rows) * F)
            per_cell[mod] = (tot, det / F)
            recs.append({
                "modality": mod, "n_features": F, "n_cells": len(rows), "sparsity": sparsity,
                "total_median": np.median(tot), "total_q1": np.quantile(tot, .25), "total_q3": np.quantile(tot, .75),
                "detected_median": np.median(det), "detected_frac_median": np.median(det / F),
                "cells_zero_total": int((tot == 0).sum()),
            })
        df = pd.DataFrame(recs)
        res.add_table("modality_summary", df)
        g, a = df.set_index("modality").loc["GEX"], df.set_index("modality").loc["ADT"]
        res.add_check("ADT ít thưa hơn GEX", a.sparsity < g.sparsity,
                      f"sparsity GEX={g.sparsity:.3f}, ADT={a.sparsity:.3f}")
        rho_tot = stats.spearmanr(per_cell["GEX"][0], per_cell["ADT"][0])[0]
        res.add_finding(
            f"Trên {tag}: RNA có {g.sparsity:.1%} giá trị 0 ({int(g.n_features):,} gene), ADT chỉ {a.sparsity:.1%} "
            f"({int(a.n_features)} protein). Trung vị mỗi tế bào phát hiện {g.detected_median:.0f} gene "
            f"({g.detected_frac_median:.1%}) và {a.detected_median:.0f} protein ({a.detected_frac_median:.1%}); "
            f"trung vị tổng counts RNA={g.total_median:.0f}, ADT={a.total_median:.0f}."
        )
        res.add_finding(f"Spearman giữa tổng counts RNA và ADT theo tế bào: ρ={rho_tot:.2f} "
                        "(độ sâu hai modality liên quan nhưng không đồng nhất → chuẩn hóa riêng từng modality).")

        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ax[0].bar(["RNA (GEX)", "Protein (ADT)"], [g.sparsity, a.sparsity], color=[GEX_COLOR, ADT_COLOR])
        for i, v in enumerate([g.sparsity, a.sparsity]):
            ax[0].text(i, v + 0.01, f"{v:.1%}", ha="center")
        ax[0].set(ylim=(0, 1.05), ylabel="Tỷ lệ giá trị 0", title="Độ thưa theo modality")
        for mod, col in (("GEX", GEX_COLOR), ("ADT", ADT_COLOR)):
            tot, frac = per_cell[mod]
            lab = "RNA (GEX)" if mod == "GEX" else "Protein (ADT)"
            ax[1].hist(np.log10(tot + 1), bins=80, color=col, alpha=.6, label=lab)
            F = ctx.counts_gex.shape[1] if mod == "GEX" else ctx.counts_adt.shape[1]
            step = max(1, int(np.ceil(F / 80)))  # bin chứa đúng `step` giá trị k/F để tránh răng cưa với panel nhỏ
            ax[2].hist(frac, bins=(np.arange(0, F + step + 1, step) - .5) / F, color=col, alpha=.6, label=lab)
        ax[1].set(xlabel=r"$\log_{10}$(tổng counts + 1)", ylabel="Số tế bào", title="Tổng counts mỗi tế bào")
        ax[2].set(xlabel="Tỷ lệ feature phát hiện (count > 0)", ylabel="Số tế bào", title="Feature phát hiện mỗi tế bào")
        ax[2].legend(frameon=False)
        fig.suptitle(f"So sánh RNA và protein — {tag}", y=1.02)
        res.add_figure("modality_overview", fig,
                       f"So sánh hai modality trên {tag}. Trái: tỷ lệ giá trị 0 của toàn khối; giữa: phân phối "
                       "log10 tổng counts mỗi tế bào; phải: tỷ lệ feature có count>0 mỗi tế bào (chia cho số feature "
                       "của modality để so sánh được). Dữ liệu CITE-seq hợp lệ: ADT ít thưa hơn RNA rất nhiều và mỗi "
                       "tế bào phát hiện phần lớn panel protein, trong khi chỉ phát hiện một phần nhỏ gene.")

    # ------------------------------------------------- 2. matched pairs
    def _pairs(self, ctx, res, rows, plot_rows, tag):
        gex_names, adt_names = ctx.gex_names, ctx.adt_names
        shared = [nm for nm in adt_names if nm in set(gex_names)]
        if not shared:
            res.add_check("Có cặp gene–protein trùng tên", False, "không tìm thấy tên chung")
            return
        gcols = [gex_names.get_loc(nm) for nm in shared]
        acols = [adt_names.get_loc(nm) for nm in shared]

        R = _rna(ctx, rows, gcols)
        C = _adt(ctx, rows, acols)
        rhos = np.array([stats.spearmanr(R[:, i], C[:, i])[0] for i in range(len(shared))])

        df = pd.DataFrame({
            "feature": shared, "spearman_rho": rhos,
            "rna_zero_frac": (R == 0).mean(0), "adt_zero_count_frac": np.asarray((ctx.counts_adt[:, acols][rows] == 0).mean(0)).ravel(),
            "rna_mean_logcp10k": R.mean(0), "adt_mean_clr": C.mean(0), "n_cells": len(rows),
        }).sort_values("spearman_rho", ascending=False, ignore_index=True)
        res.add_table("matched_pairs", df)
        med = float(np.nanmedian(rhos))
        res.add_check("Trung vị ρ RNA–protein > 0", med > 0, f"trung vị ρ={med:.3f} trên {len(shared)} cặp")
        rz = stats.spearmanr(df.rna_zero_frac, df.spearman_rho)[0]
        res.add_finding(
            f"{len(shared)} tên xuất hiện ở cả GEX và ADT. Spearman RNA log1p(CP10k) – ADT CLR trên {tag}: trung vị "
            f"ρ={med:.2f} (min {np.nanmin(rhos):.2f}, max {np.nanmax(rhos):.2f}); {int((rhos > 0.3).sum())}/{len(shared)} "
            f"cặp ρ>0,3, {int((rhos < 0).sum())} cặp ρ<0. Mạnh nhất: {', '.join(f'{r.feature} ({r.spearman_rho:.2f})' for r in df.head(3).itertuples())}; "
            f"yếu nhất: {', '.join(f'{r.feature} ({r.spearman_rho:.2f})' for r in df.tail(3).itertuples())}."
        )
        res.add_finding(f"Tương quan (Spearman) giữa tỷ lệ 0 của RNA và ρ theo cặp = {rz:.2f}: "
                        "gene càng nhiều dropout thì tương quan RNA–protein càng "
                        f"{'yếu' if rz < 0 else 'không yếu hơn'}.")

        fig, ax = plt.subplots(figsize=(7, max(5, 0.22 * len(df))))
        colors = [GEX_COLOR if r >= 0 else "#D55E00" for r in df.spearman_rho]
        ax.barh(df.feature[::-1], df.spearman_rho[::-1], color=colors[::-1])
        ax.axvline(med, ls="--", c="k", lw=1, label=f"trung vị ρ = {med:.2f}")
        ax.axvline(0, c="grey", lw=.8)
        ax.set(xlabel="Spearman ρ (RNA log1p CP10k vs ADT CLR)", ylabel="Cặp gene–protein",
               title=f"Tương quan RNA–protein theo cặp trùng tên\n{tag}")
        ax.legend(frameon=False, loc="lower right")
        res.add_figure("matched_pairs_rho", fig,
                       f"Spearman ρ giữa mức RNA (log1p CP10k) và protein (CLR) của {len(shared)} cặp gene–protein trùng "
                       f"tên, tính trên {tag}; sắp giảm dần, đường đứt là trung vị. Kỳ vọng: phần lớn ρ dương nhưng vừa "
                       "phải (điều hòa dịch mã, thời gian bán hủy protein, dropout RNA); ρ gần 0 thường gặp ở gene có "
                       "RNA rất thưa hoặc protein có nền kháng thể cao.")

        pi = np.searchsorted(rows, plot_rows)  # vị trí của tế bào vẽ trong mảng R/C
        picks = list(df.feature.head(3)) + list(df.feature.tail(3))
        fig, axs = plt.subplots(2, 3, figsize=(13, 8))
        jit = np.random.default_rng(ctx.seed).uniform(-.04, .04, len(pi))
        for axx, nm in zip(axs.ravel(), picks):
            i = shared.index(nm)
            axx.scatter(R[pi, i] + jit, C[pi, i], s=1, alpha=.15, color=GEX_COLOR, rasterized=True)
            axx.set(title=f"{nm}: ρ = {rhos[i]:.2f}", xlabel="RNA log1p(CP10k) (+ nhiễu ±0,04)", ylabel="ADT CLR")
        axs[0, 0].annotate("Tương quan mạnh nhất", (0, 1.15), xycoords="axes fraction", fontweight="bold")
        axs[1, 0].annotate("Tương quan yếu nhất", (0, 1.15), xycoords="axes fraction", fontweight="bold")
        fig.suptitle(f"RNA vs protein — {len(pi):,} tế bào lấy mẫu từ {tag}", y=1.0)
        fig.tight_layout()
        res.add_figure("matched_pairs_scatter", fig,
                       f"Scatter RNA (trục x) vs protein (trục y) cho 3 cặp có ρ cao nhất (hàng trên) và thấp nhất (hàng "
                       f"dưới); {len(pi):,} tế bào lấy mẫu ngẫu nhiên (seed {ctx.seed}) từ {tag}, thêm nhiễu nhỏ trục x để "
                       "thấy mật độ. Dải dọc tại x≈0 là tế bào có RNA = 0 (dropout) nhưng protein vẫn đo được — nguyên nhân "
                       "chính làm ρ chỉ ở mức vừa phải. Cặp tốt: protein tăng theo RNA.")

    # ------------------------------------------------------- 3. markers
    def _markers(self, ctx, res, rows, tag):
        p = self.params
        labels = ctx.obs["cell_type"].astype(str).to_numpy()[rows]
        counts = pd.Series(labels).value_counts()
        classes = _ordered_classes([c for c in counts.index if counts[c] >= p["min_class_cells"]])
        dropped = sorted(set(counts.index) - set(classes))
        avail = [m for m in MARKERS if m[1] in (ctx.adt_names if m[0] == "ADT" else ctx.gex_names)]
        missing = [f"{m[0]} {m[1]}" for m in MARKERS if m not in avail]

        vals = {}
        ga = [m for m in avail if m[0] == "GEX"]
        aa = [m for m in avail if m[0] == "ADT"]
        if ga:
            V = _rna(ctx, rows, [ctx.gex_names.get_loc(m[1]) for m in ga])
            vals.update({("GEX", m[1]): V[:, i] for i, m in enumerate(ga)})
        if aa:
            V = _adt(ctx, rows, [ctx.adt_names.get_loc(m[1]) for m in aa])
            vals.update({("ADT", m[1]): V[:, i] for i, m in enumerate(aa)})

        lab_codes = pd.Categorical(labels, categories=classes)
        keep = lab_codes.codes >= 0
        codes = lab_codes.codes[keep]
        ncls = np.bincount(codes, minlength=len(classes))
        means = np.vstack([np.bincount(codes, weights=vals[(m[0], m[1])][keep], minlength=len(classes)) / ncls for m in avail])
        sd = means.std(1, keepdims=True)
        Z = (means - means.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)

        recs, n_pass, untestable = [], 0, []
        expected_mask = np.zeros_like(Z, dtype=bool)
        for r, (mod, feat, desc, toks) in enumerate(avail):
            exp = [any(t in c for t in toks) for c in classes]
            expected_mask[r] = exp
            if not any(exp):  # lớp kỳ vọng bị loại vì < min_class_cells: không kiểm được, không tính là sai
                untestable.append(f"{mod} {feat}")
            order = np.argsort(-means[r])
            top = classes[order[0]]
            ok = bool(exp[order[0]])
            n_pass += ok
            recs.append({"modality": mod, "feature": feat, "expected": desc, "top1": top,
                         "top2": classes[order[1]], "top3": classes[order[2]], "top1_mean": means[r, order[0]],
                         "top1_z": Z[r, order[0]], "passed": ok if any(exp) else None})
            if any(exp):
                res.add_check(f"Marker {mod} {feat} cao nhất ở {desc}", ok,
                              f"lớp cao nhất: {top} (z={Z[r, order[0]]:.2f}); tiếp theo: {classes[order[1]]}, {classes[order[2]]}")
        res.add_table("marker_checks", pd.DataFrame(recs))
        long = pd.DataFrame(means, columns=classes)
        long.insert(0, "feature", [f"{m[0]} {m[1]}" for m in avail])
        res.add_table("marker_class_means", long)
        res.add_finding(
            f"Kiểm tra marker: {n_pass}/{len(avail) - len(untestable)} marker có lớp trung bình cao nhất thuộc dòng tế bào kỳ vọng "
            f"(trên {len(classes)} lớp có ≥{p['min_class_cells']} tế bào trong {tag}"
            + (f"; bỏ {len(dropped)} lớp ít tế bào: {', '.join(dropped)}" if dropped else "")
            + (f"; marker không có trong dữ liệu: {', '.join(missing)}" if missing else "")
            + (f"; không kiểm được vì lớp kỳ vọng bị loại: {', '.join(untestable)}" if untestable else "") + ")."
        )
        fails = [r for r in recs if r["passed"] is False]
        if fails:
            res.add_finding("Marker không đạt: " + "; ".join(f"{r['modality']} {r['feature']} cao nhất ở {r['top1']} "
                                                              f"(kỳ vọng {r['expected']})" for r in fails) + ".")

        fig, ax = plt.subplots(figsize=(max(12, 0.36 * len(classes) + 4), 0.36 * len(avail) + 3.5))
        im = ax.imshow(np.clip(Z, -3, 3), cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
        for r in range(Z.shape[0]):
            for c in np.flatnonzero(expected_mask[r]):
                ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False, ec="k", lw=.7))
            c = int(np.argmax(means[r]))
            ok = recs[r]["passed"] is not False
            ax.text(c, r, "●" if ok else "✕", ha="center", va="center", fontsize=8 if ok else 12,
                    color="k", fontweight="bold", path_effects=[pe.withStroke(linewidth=2, foreground="white")])
        ax.set_xticks(range(len(classes)), [f"{c}  [{_lineage(c)}]" for c in classes], rotation=90, fontsize=8)
        ax.set_yticks(range(len(avail)), [f"{m[0]} {m[1]}  → {m[2]}" for m in avail], fontsize=8)
        ax.set(xlabel="Lớp cell_type [nhóm dòng tế bào]", ylabel="Marker (modality, tên → dòng kỳ vọng)",
               title=f"Trung bình marker theo lớp (z-score giữa các lớp) — {tag}\n"
                     f"RNA: log1p(CP10k), ADT: CLR · khung đen = lớp kỳ vọng · ● = lớp cao nhất đúng kỳ vọng, ✕ = sai")
        fig.colorbar(im, ax=ax, fraction=.02, pad=.01, label="z-score giữa các lớp (cắt ±3)")
        res.add_figure("marker_heatmap", fig,
                       f"Heatmap trung bình theo lớp của {len(avail)} marker kinh điển (RNA log1p CP10k / ADT CLR) trên {tag}, "
                       "chuẩn hóa z theo hàng (giữa các lớp); cột sắp theo nhóm dòng tế bào. Khung đen đánh dấu lớp kỳ vọng "
                       "biểu hiện marker, ký hiệu ● (đúng) hoặc ✕ (sai) đặt tại lớp có trung bình cao nhất. Nếu nhãn có ý nghĩa "
                       "sinh học, ô đỏ đậm nhất mỗi hàng nằm trong khung đen (vd. CD14 ở Mono CD14+, HBB ở dòng hồng cầu).")

    # ---------------------------------------------------- 4. embeddings
    def _embeddings(self, ctx, res, rows, plot_rows, sil_rows, scope):
        p, obsm = self.params, ctx.adata.obsm
        if not all(k in obsm for k in ("GEX_X_pca", "ADT_X_pca", "GEX_X_umap", "ADT_X_umap")):
            res.add_check("Có đủ embedding obsm của nhà cung cấp", False, f"obsm hiện có: {list(obsm)}")
            return
        lab = {k: ctx.obs[k].astype(str).to_numpy() for k in ("cell_type", "DonorID", "Site", "batch")}
        batch = lab["batch"]
        batches = sorted(np.unique(batch[rows]))
        tagp = f"scope={scope}, {len(plot_rows):,} tế bào lấy mẫu (seed {ctx.seed})"

        # --- A. Embedding là hệ tọa độ chung hay tính riêng từng batch?
        # Nếu ADT_X_pca là PCA tính riêng mỗi batch trên CLR thì trong batch nó là hàm tuyến tính chính xác của CLR (R²≈1),
        # còn gộp các batch thì không (mỗi batch một cơ sở PC khác nhau).
        C = _adt(ctx, rows)
        Ea = np.asarray(obsm["ADT_X_pca"])[rows, 0]
        Eg = np.asarray(obsm["GEX_X_pca"])[rows, 0]
        pooled_r2 = LinearRegression().fit(C, Ea).score(C, Ea)
        recs = []
        for b in batches:
            s_ = batch[rows] == b
            recs.append({"batch": b, "n_cells": int(s_.sum()),
                         "r2_clr_to_ADT_pc1": LinearRegression().fit(C[s_], Ea[s_]).score(C[s_], Ea[s_]),
                         "ADT_pc1_mean_over_sd": Ea[s_].mean() / Ea.std(), "GEX_pc1_mean_over_sd": Eg[s_].mean() / Eg.std()})
        bdf = pd.DataFrame(recs)
        bdf.loc[len(bdf)] = {"batch": "GỘP mọi batch", "n_cells": len(rows), "r2_clr_to_ADT_pc1": pooled_r2,
                             "ADT_pc1_mean_over_sd": Ea.mean() / Ea.std(), "GEX_pc1_mean_over_sd": Eg.mean() / Eg.std()}
        res.add_table("embedding_batch_structure", bdf)
        r2w = bdf.r2_clr_to_ADT_pc1.iloc[:-1]
        per_batch = r2w.min() > 0.99 and pooled_r2 < 0.9
        res.add_finding(
            f"ADT_X_pca[:,0] là hàm tuyến tính của CLR với R² trong từng batch từ {r2w.min():.4f} đến {r2w.max():.4f}, nhưng chỉ "
            f"R²={pooled_r2:.2f} khi gộp {len(batches)} batch; trung bình PC1 của mỗi batch ≈ 0 (|mean|/SD tối đa "
            f"GEX {bdf.GEX_pc1_mean_over_sd.iloc[:-1].abs().max():.2f}, ADT {bdf.ADT_pc1_mean_over_sd.iloc[:-1].abs().max():.2f}). "
            + ("⇒ Embedding obsm được nhà cung cấp tính RIÊNG cho từng batch (site×donor): tọa độ giữa các batch KHÔNG so sánh "
               "được; UMAP/silhouette gộp nhiều batch không có ý nghĩa và chỉ được đọc trong từng batch."
               if per_batch else "⇒ Không thấy dấu hiệu embedding tính riêng từng batch.")
        )

        # --- B. UMAP theo cell_type trong một batch tham chiếu (batch có nhiều tế bào mẫu nhất).
        pb = batch[plot_rows]
        ref_b = pd.Series(pb).value_counts().index[0]
        rr = plot_rows[pb == ref_b]
        ct = lab["cell_type"][rr]
        classes = _ordered_classes(np.unique(lab["cell_type"][plot_rows]))
        num = {c: i + 1 for i, c in enumerate(classes)}
        lin_col = {g: OKABE[i % len(OKABE)] for i, g in enumerate(LINEAGES + ["Khác"])}
        fig, axs = plt.subplots(1, 2, figsize=(16, 7.5))
        for axx, (k, t) in zip(axs, (("GEX_X_umap", "UMAP RNA (GEX)"), ("ADT_X_umap", "UMAP protein (ADT)"))):
            E = np.asarray(obsm[k])[rr]
            axx.scatter(E[:, 0], E[:, 1], c=[lin_col[_lineage(c)] for c in ct], s=4, alpha=.6, lw=0, rasterized=True)
            for c in np.unique(ct):
                sel = ct == c
                if sel.sum() >= 5:
                    mx, my = np.median(E[sel], 0)
                    axx.text(mx, my, str(num[c]), fontsize=8, ha="center", va="center", fontweight="bold",
                             path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
            axx.set(title=f"{t} — batch {ref_b}, tô theo cell_type", xlabel="UMAP 1", ylabel="UMAP 2", xticks=[], yticks=[])
        handles = [Line2D([], [], marker="o", ls="", color=lin_col[_lineage(c)], label=f"{num[c]:>2}. {c}") for c in classes]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, .5), fontsize=7.5, ncol=1 if len(classes) <= 25 else 2,
                   frameon=False, title="Lớp (màu = nhóm dòng tế bào)", handletextpad=.2, columnspacing=.8)
        fig.suptitle(f"Embedding nhà cung cấp (tính riêng từng batch, chỉ để trực quan hóa) — batch {ref_b}: {len(rr):,} tế bào "
                     f"trong mẫu {tagp}", y=1.0)
        fig.tight_layout()
        res.add_figure("umap_cell_type", fig,
                       f"UMAP RNA (trái) và UMAP protein (phải) do nhà cung cấp tính sẵn, chỉ vẽ batch {ref_b} ({len(rr):,} tế bào thuộc "
                       f"mẫu {tagp}) vì embedding được tính riêng từng batch nên không vẽ gộp. Màu = nhóm dòng tế bào (Okabe–Ito), "
                       "số = thứ tự lớp trong chú thích, đặt tại trung vị các điểm của lớp (chỉ lớp có ≥5 điểm). Nhãn hợp lý: các lớp "
                       "chiếm vùng riêng, lớp cùng dòng nằm cạnh nhau; lớp con rất giống nhau (vd. các nhóm CD8+ T) có thể chồng lấn.")

        # --- C. UMAP RNA từng batch (cùng mẫu tế bào).
        nc = 4
        nr = int(np.ceil(len(batches) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 3.8 * nr), squeeze=False)
        for axx, b in zip(axs.ravel(), batches):
            rb = plot_rows[pb == b]
            E = np.asarray(obsm["GEX_X_umap"])[rb]
            axx.scatter(E[:, 0], E[:, 1], c=[lin_col[_lineage(c)] for c in lab["cell_type"][rb]], s=1.5, alpha=.6, lw=0, rasterized=True)
            axx.set(title=f"{b} (donor {lab['DonorID'][rb][0]}, n={len(rb):,})", xticks=[], yticks=[])
        for axx in axs.ravel()[len(batches):]:
            axx.axis("off")
        fig.legend(handles=[Line2D([], [], marker="o", ls="", color=lin_col[g], label=g) for g in LINEAGES],
                   loc="center left", bbox_to_anchor=(1.0, .5), frameon=False, title="Nhóm dòng tế bào")
        fig.supxlabel("UMAP RNA 1")
        fig.supylabel("UMAP RNA 2")
        fig.suptitle(f"UMAP RNA (GEX_X_umap) theo từng batch — {tagp}", y=1.0)
        fig.tight_layout()
        res.add_figure("umap_by_batch", fig,
                       f"GEX_X_umap vẽ riêng cho từng batch (site×donor) trong {tagp}, màu = nhóm dòng tế bào. Mỗi batch có hệ tọa độ "
                       "riêng (hình dạng và vị trí cụm khác nhau giữa các ô) — bằng chứng embedding được tính riêng từng batch. Dữ liệu "
                       "và nhãn hợp lý: trong MỖI ô, các nhóm dòng tạo cụm tách biệt và cấu trúc tương tự nhau giữa các batch.")

        # --- D. UMAP gộp theo DonorID và Site (minh họa việc gộp embedding riêng từng batch là sai).
        fig, axs = plt.subplots(2, 2, figsize=(14, 13), squeeze=False)
        for r, (k, t) in enumerate((("GEX_X_umap", "UMAP RNA (GEX)"), ("ADT_X_umap", "UMAP protein (ADT)"))):
            E = np.asarray(obsm[k])[plot_rows]
            for cidx, key in enumerate(("DonorID", "Site")):
                axx = axs[r, cidx]
                v = lab[key][plot_rows]
                lv = sorted(np.unique(v))
                cmap = {x: OKABE[i % len(OKABE)] for i, x in enumerate(lv)}
                order = np.random.default_rng(ctx.seed).permutation(len(v))  # tránh nhóm vẽ sau che nhóm vẽ trước
                axx.scatter(E[order, 0], E[order, 1], c=[cmap[x] for x in v[order]], s=1.5, alpha=.5, lw=0, rasterized=True)
                axx.legend(handles=[Line2D([], [], marker="o", ls="", color=cmap[x], label=x) for x in lv],
                           loc="center left", bbox_to_anchor=(1, .5), frameon=False, title=key, fontsize=8)
                axx.set(title=f"{t} GỘP mọi batch — tô theo {key}", xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")
        fig.suptitle(f"Embedding nhà cung cấp vẽ gộp các batch (KHÔNG cùng hệ tọa độ) — {tagp}", y=1.0)
        fig.tight_layout()
        res.add_figure("umap_donor_site", fig,
                       f"Cùng mẫu tế bào ({tagp}), vẽ gộp mọi batch, tô theo DonorID (trái) và Site (phải); thứ tự vẽ được xáo trộn. "
                       "Vì embedding được tính riêng từng batch, các batch chồng lên cùng vùng tọa độ một cách ngẫu nhiên: màu trộn đều "
                       "ở đây KHÔNG chứng minh hiệu ứng lô yếu, và cũng không có cụm theo cell_type khi gộp. Hình chỉ để cảnh báo không "
                       "dùng tọa độ obsm gộp; đánh giá hiệu ứng donor/site phải làm trên biểu diễn do nhóm tự fit (PCA/totalVI trên train).")

        # --- E. Silhouette: gộp (3 nhãn) và trong từng batch (cell_type).
        recs = []
        for k in ("GEX_X_pca", "ADT_X_pca"):
            E = np.asarray(obsm[k])
            for key in ("cell_type", "DonorID", "Site"):
                y = lab[key][sil_rows]
                recs.append({"embedding": k, "mode": "gộp", "batch": "ALL", "label": key, "n_labels": len(np.unique(y)),
                             "n_cells": len(sil_rows), "silhouette": silhouette_score(E[sil_rows], y)})
            rng = np.random.default_rng(ctx.seed)
            for b in batches:
                rb = rows[batch[rows] == b]
                rb = np.sort(rng.choice(rb, min(p["n_silhouette_batch"], len(rb)), replace=False))
                y = lab["cell_type"][rb]
                recs.append({"embedding": k, "mode": "trong batch", "batch": b, "label": "cell_type", "n_labels": len(np.unique(y)),
                             "n_cells": len(rb), "silhouette": silhouette_score(E[rb], y) if len(np.unique(y)) > 1 else np.nan})
        sdf = pd.DataFrame(recs)
        res.add_table("silhouette", sdf)
        summary = {}
        for emb, g in sdf.groupby("embedding", sort=False):
            pooled = g[g["mode"] == "gộp"].set_index("label").silhouette
            wb = g[g["mode"] == "trong batch"].silhouette
            summary[emb] = (pooled, wb)
            res.add_check(f"{emb}: silhouette cell_type trong từng batch > 0", wb.min() > 0,
                          f"min={wb.min():.3f}, trung bình={wb.mean():.3f}, max={wb.max():.3f} trên {len(wb)} batch")
            res.add_finding(
                f"Silhouette {emb} (50 chiều, Euclid): trong từng batch theo cell_type trung bình {wb.mean():.3f} "
                f"[{wb.min():.3f}; {wb.max():.3f}] ({len(wb)} batch, ≤{p['n_silhouette_batch']} tế bào/batch); gộp {len(sil_rows):,} "
                f"tế bào ngẫu nhiên: cell_type={pooled['cell_type']:.3f}, DonorID={pooled['DonorID']:.3f}, Site={pooled['Site']:.3f} "
                "(giá trị gộp không diễn giải được vì tọa độ không chung giữa các batch; trong batch, donor/site là hằng nên không "
                "tính được silhouette theo donor/site — câu hỏi nhãn-vs-donor phải trả lời trên biểu diễn nhóm tự fit)."
            )

        fig, ax = plt.subplots(figsize=(9, 4.8))
        cats = ["cell_type\n(trong batch)", "cell_type\n(gộp)", "DonorID\n(gộp)", "Site\n(gộp)"]
        w = .38
        for i, (emb, col, hatch) in enumerate((("GEX_X_pca", GEX_COLOR, ""), ("ADT_X_pca", ADT_COLOR, "//"))):
            pooled, wb = summary[emb]
            v = [wb.mean(), pooled["cell_type"], pooled["DonorID"], pooled["Site"]]
            xs = np.arange(4) + (i - .5) * w
            ax.bar(xs, v, w, color=col, hatch=hatch, label=f"{'PCA RNA' if emb.startswith('GEX') else 'PCA protein'} ({emb})")
            ax.errorbar(xs[0], v[0], yerr=[[v[0] - wb.min()], [wb.max() - v[0]]], color="k", capsize=4, lw=1)
            for x_, y_ in zip(xs, v):
                ax.text(x_, y_ + (0.005 if y_ >= 0 else -0.005), f"{y_:.2f}", ha="center", va="bottom" if y_ >= 0 else "top", fontsize=8)
        ax.margins(y=.15)
        ax.axhline(0, c="grey", lw=.8)
        ax.axvline(.5, c="grey", ls=":", lw=1)
        ax.set_xticks(range(4), cats)
        ax.set(ylabel="Silhouette trung bình (Euclid)", xlabel="Nhãn (cách tính)",
               title=f"Silhouette trên PCA của nhà cung cấp — scope={scope}\n"
                     f"trong batch: TB {len(batches)} batch (thanh lỗi = min–max), gộp: {len(sil_rows):,} tế bào ngẫu nhiên")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        res.add_figure("silhouette", fig,
                       f"Silhouette trên GEX_X_pca và ADT_X_pca (50 chiều, tính sẵn bởi nhà cung cấp). Cột đầu: silhouette theo cell_type "
                       f"tính RIÊNG trong từng batch (≤{p['n_silhouette_batch']} tế bào ngẫu nhiên/batch, seed {ctx.seed}), cột cao = trung "
                       f"bình, thanh lỗi = min–max giữa {len(batches)} batch. Ba cột sau: silhouette trên {len(sil_rows):,} tế bào ngẫu nhiên "
                       "gộp mọi batch theo cell_type/DonorID/Site — không diễn giải được vì tọa độ mỗi batch khác nhau (giá trị ≈0 hoặc "
                       "âm là hệ quả kỹ thuật, không phải bằng chứng nhãn kém). Kỳ vọng nếu nhãn có ý nghĩa: cột trong batch dương rõ "
                       "(giá trị tuyệt đối vừa phải vì 45 lớp gồm nhiều lớp con rất giống nhau).")
