"""Bước EDA `qc`: chất lượng tế bào theo từng modality (chỉ BÁO CÁO cờ, không loại tế bào).

Lý thuyết: docs/eda/qc.md."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .base import DONOR_ORDER, DONOR_SPLIT, SPLIT_VI, EDAContext, EDAResult, EDAStep, register
from .plots import GREY, LINE_C, OKABE, SKY, SPLIT_COLOR, BLUE, log1p_axis, ref_lines, split_handles, tag

# (khóa, nhãn tiếng Việt, phía gắn cờ): "both" = cả hai đuôi, "upper" = chỉ đuôi trên.
METRICS = [
    ("rna_total", "Tổng UMI RNA", "both"),
    ("rna_n_genes", "Số gene RNA phát hiện", "both"),
    ("rna_pct_mt", "% UMI gene ty thể (MT-)", "upper"),
    ("adt_total", "Tổng count ADT (134 protein)", "both"),
    ("adt_n", "Số protein ADT phát hiện", "both"),
    ("iso_total", "Tổng count isotype control", "upper"),
]
KEYS = [k for k, _, _ in METRICS]
ETA2_BINS = [-np.inf, 0.01, 0.06, 0.14, np.inf]  # mốc η² nhỏ/trung bình/lớn (Tomczak & Tomczak 2014)
ETA2_LABELS = ["không đáng kể", "nhỏ", "trung bình", "lớn"]


def _limits(med: float, mad: float, side: str, k: float) -> tuple[float, float]:
    """Ngưỡng log1p [L, U] = median ± k·MAD; MAD = 0 ⇒ không gắn cờ (±∞); 'upper' ⇒ chỉ có U."""
    if mad == 0:
        return -np.inf, np.inf
    return (med - k * mad if side == "both" else -np.inf), med + k * mad


def _flag(robust: dict, key: str, k: float) -> np.ndarray:
    y, med, mad, side = robust[key]
    lo, hi = _limits(med, mad, side, k)
    return (y < lo) | (y > hi)


def _raw(thr) -> list[float]:
    """Ngưỡng log1p → thang gốc, bỏ ngưỡng vô hạn."""
    return [np.expm1(t) for t in thr if np.isfinite(t)]


def _fit_lim(ax, y, thr, axis: str) -> None:
    """Giới hạn trục theo dữ liệu (ngưỡng xa không kéo giãn trục); vẽ ngưỡng nằm trong khung."""
    pad = 0.05 * (y.max() - y.min() or 1)
    (ax.set_ylim if axis == "y" else ax.set_xlim)(y.min() - pad, y.max() + pad)
    ref_lines(ax, **{("ys" if axis == "y" else "xs"): thr}, lw=1.5)


@register
class QCStep(EDAStep):
    name = "qc"
    title = "Chất lượng tế bào (QC) theo từng modality"
    default_params = {"scope": "train", "mad_k": 5.0, "naive_ks": [3.0, 2.0], "scatter_n": 20000}

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        scope = ctx.scope_mask(self.params["scope"])
        M = ctx.qc_metrics[KEYS[:-1]].assign(iso_total=ctx.obs["ADT_iso_count"].to_numpy(float))
        self._summary(ctx, res, M)
        self._provider_adt(ctx, res, M)
        self._provider_gex(ctx, res)
        robust = self._robust(M, scope)
        thr = {k: _limits(*robust[k][1:], self.params["mad_k"]) for k in KEYS}
        flags = self._flags(ctx, res, M, robust, thr, scope)
        self._batch_shift(ctx, res, M, scope)
        sens, ks = self._sensitivity(ctx, res, M, robust, scope)
        self._fig_violin(res, ctx, M, thr)
        self._fig_hist(res, M, scope, thr)
        self._fig_scatter(res, ctx, M, thr)
        self._fig_box_ct(res, ctx, M, thr, scope)
        self._fig_adt_rna(res, M, thr)
        self._fig_flag_ct(res, sens, ks, int(scope.sum()))
        return res

    # ---------- 1. Chỉ số QC ----------
    def _summary(self, ctx, res, M) -> None:
        res.add_check("Chỉ số QC hữu hạn và không âm", bool(np.isfinite(M.values).all() and (M.values >= 0).all()),
                      f"{M.shape[0]:,} tế bào × {M.shape[1]} chỉ số; NaN xuất hiện nếu tế bào có tổng RNA = 0")
        split = ctx.split.to_numpy()
        rows = []
        for s in [*SPLIT_VI, "all"]:
            m = np.ones(len(M), bool) if s == "all" else split == s
            for key, lab, _ in METRICS:
                x = M.loc[m, key].to_numpy()
                q = np.quantile(x, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
                rows.append({"split": s, "chi_so": key, "mo_ta": lab, "n_te_bao": int(m.sum()), "mean": x.mean(),
                             **dict(zip(["min", "q01", "q25", "median", "q75", "q99", "max"], q))})
        res.add_table("qc_metrics_summary", pd.DataFrame(rows))
        n_mt = int(ctx.gex_names.str.upper().str.startswith("MT-").sum())
        res.add_finding(f"MT% tính lại từ counts trên {n_mt} gene tiền tố `MT-`.")

    # ---------- 2. Đối chiếu cột nhà cung cấp ----------
    def _provider_adt(self, ctx, res, M) -> None:
        obs = ctx.obs
        iso_det = (np.asarray(ctx.adata.obsm["ADT_isotype_controls"]) > 0).sum(1)
        cons = []
        for col, mine, extra, desc in (("ADT_total_counts", M.adt_total, M.iso_total, "tổng 134 ADT + ADT_iso_count"),
                                       ("ADT_n_antibodies_by_counts", M.adt_n, iso_det, "số ADT > 0 + số isotype > 0")):
            prov = obs[col].to_numpy(float)
            d = prov - (mine + extra)
            cons.append({"cot_nha_cung_cap": col, "so_sanh_voi": desc, "ty_le_khop_chinh_xac": np.mean(d == 0),
                         "max_lech_tuyet_doi": np.abs(d).max(), "ty_le_khop_khong_cong_isotype": np.mean(prov == mine)})
            res.add_check(f"{col} = {desc}", np.abs(d).max() == 0,
                          f"khớp {np.mean(d == 0):.2%}; không cộng isotype chỉ khớp {np.mean(prov == mine):.2%}")
        res.add_table("qc_consistency_adt", pd.DataFrame(cons))
        edge = pd.DataFrame([{"chi_so": c, "min": obs[c].min(), "max": obs[c].max()} for c in
                             ["GEX_n_genes_by_counts", "GEX_pct_counts_mt", "ADT_total_counts", "ADT_n_antibodies_by_counts", "ADT_iso_count"]]
                            + [{"chi_so": f"{k} (tự tính)", "min": M[k].min(), "max": M[k].max()} for k in M])
        res.add_table("qc_provider_range", edge)
        res.add_finding(f"Dấu vết lọc cứng của nhà cung cấp: min `ADT_total_counts` = {obs['ADT_total_counts'].min():,.0f}, "
                        f"max `GEX_pct_counts_mt` = {obs['GEX_pct_counts_mt'].max():.2f}%.")

    def _provider_gex(self, ctx, res) -> None:
        obs, q = ctx.obs, ctx.qc_metrics
        d_n = obs["GEX_n_genes_by_counts"].to_numpy(float) - q.rna_n_genes
        rho = stats.spearmanr(obs["GEX_n_genes_by_counts"], q.rna_n_genes).statistic
        res.add_check("GEX_n_genes_by_counts ≥ số gene tự tính (nhà cung cấp đếm trước khi lọc gene)",
                      bool((d_n >= 0).all() and rho > 0.99),
                      f"lệch ∈ [{d_n.min():.0f}, {d_n.max():.0f}], median {np.median(d_n):.0f}; Spearman {rho:.4f}")
        prov = obs["GEX_pct_counts_mt"].to_numpy(float)
        d_mt, pos = prov - q.rna_pct_mt, prov > 0
        ratio = q.rna_mt_total[pos] / (prov[pos] / 100) / q.rna_total[pos]  # tổng UMI ngầm của nhà cung cấp / tự tính
        res.add_check("GEX_pct_counts_mt ≤ MT% tự tính (mẫu số của nhà cung cấp gồm cả gene đã bị lọc)",
                      bool((d_mt <= 1e-3).all() and ratio.min() >= 1 - 1e-4),
                      f"lệch ∈ [{d_mt.min():.3f}, {d_mt.max():.3f}] điểm %; tổng UMI ngầm / tự tính: min {ratio.min():.4f}, "
                      f"median {np.median(ratio):.4f}")
        res.add_table("qc_consistency_gex", pd.DataFrame([
            {"cot_nha_cung_cap": "GEX_n_genes_by_counts", "median_lech": np.median(d_n), "max_lech": d_n.max(), "spearman": rho},
            {"cot_nha_cung_cap": "GEX_pct_counts_mt", "median_lech": np.median(d_mt), "max_lech": np.abs(d_mt).max(),
             "spearman": stats.spearmanr(prov, q.rna_pct_mt).statistic}]))
        res.add_finding(f"Cột GEX của nhà cung cấp tính trên bộ gene trước lọc: nhiều hơn trung vị {np.median(d_n):.0f} gene, "
                        f"tổng UMI ngầm lớn hơn trung vị {np.median(ratio) - 1:.2%}.")

    # ---------- 3. Gắn cờ median ± k·MAD (ước lượng trên scope) ----------
    @staticmethod
    def _robust(M, scope) -> dict:
        out = {}
        for key, _, side in METRICS:
            y = np.log1p(M[key].to_numpy(float))
            out[key] = (y, np.median(y[scope]), stats.median_abs_deviation(y[scope], scale="normal"), side)
        return out

    def _flags(self, ctx, res, M, robust, thr, scope) -> pd.DataFrame:
        k, split, donor = self.params["mad_k"], ctx.split.to_numpy(), ctx.donor.to_numpy()
        flags = pd.DataFrame({key: _flag(robust, key, k) for key in KEYS})
        flags["any"] = flags.any(axis=1)
        res.add_table("qc_mad_thresholds", pd.DataFrame([{
            "chi_so": key, "mo_ta": lab, "phia": side, "median_log1p": robust[key][1], "mad_log1p": robust[key][2],
            "nguong_duoi_goc": np.expm1(thr[key][0]), "nguong_tren_goc": np.expm1(thr[key][1]),
            "pct_tat_ca": 100 * flags[key].mean(), **{f"pct_{s}": 100 * flags[key][split == s].mean() for s in SPLIT_VI}}
            for key, lab, side in METRICS]))
        fl = flags.astype(float) * 100
        by_donor = fl.groupby(donor).mean().add_prefix("pct_").join(M.groupby(donor).median().add_prefix("median_"))
        by_donor.insert(0, "n_te_bao", pd.Series(donor).value_counts())
        by_donor.insert(0, "split", by_donor.index.map(DONOR_SPLIT))
        res.add_table("qc_by_donor", by_donor.reindex(DONOR_ORDER).reset_index(names="DonorID"))
        ct = ctx.obs["cell_type"].astype(str).to_numpy()[scope]
        by_ct = fl[scope].groupby(ct).mean().add_prefix("pct_").join(M[scope].groupby(ct).median().add_prefix("median_"))
        by_ct.insert(0, "n_te_bao", pd.Series(ct).value_counts())
        res.add_table("qc_by_cell_type", by_ct.sort_values("pct_any", ascending=False).reset_index(names="cell_type"))
        res.add_finding(f"Ngưỡng ±{k:g}·MAD (ước lượng trên {int(scope.sum()):,} tế bào scope '{self.params['scope']}') gắn cờ "
                        f"{flags['any'].mean():.2%} mọi tế bào ở ít nhất một chỉ số; chỉ báo cáo, không loại.")
        return flags

    # ---------- 4. Dịch chuyển batch: Kruskal–Wallis + η²_H ----------
    def _batch_shift(self, ctx, res, M, scope) -> None:
        rows = []
        for grp_name in ("DonorID", "Site"):
            g = ctx.obs[grp_name].astype(str).to_numpy()[scope]
            levels = np.unique(g)
            for key, lab, _ in METRICS:
                x = M.loc[scope, key].to_numpy(float)
                H, pv = stats.kruskal(*[x[g == u] for u in levels])
                k, n = len(levels), len(x)
                rows.append({"nhom": grp_name, "chi_so": key, "mo_ta": lab, "k": k, "n": n, "H": H, "p_value": pv,
                             "eta2_H": (H - k + 1) / (n - k)})
        kw = pd.DataFrame(rows)
        kw["muc_hieu_ung"] = pd.cut(kw.eta2_H, bins=ETA2_BINS, labels=ETA2_LABELS, right=False).astype(str)
        res.add_table("qc_batch_kruskal", kw)
        for grp_name, s in kw.groupby("nhom", sort=False):
            top = s.loc[s.eta2_H.idxmax()]
            res.add_finding(f"Dịch chuyển QC theo {grp_name} (scope '{self.params['scope']}'): η²_H lớn nhất ở {top.mo_ta} "
                            f"= {top.eta2_H:.3f} ({top.muc_hieu_ung}).")

    # ---------- 5. Độ nhạy theo k, theo cell_type (scope) ----------
    def _sensitivity(self, ctx, res, M, robust, scope):
        ks = sorted({float(self.params["mad_k"]), *map(float, self.params["naive_ks"])}, reverse=True)
        ct = ctx.obs["cell_type"].astype(str).to_numpy()[scope]
        anyk = {f"pct_any_k{k:g}": np.any([_flag(robust, key, k)[scope] for key in KEYS], axis=0) * 100.0 for k in ks}
        sens = pd.DataFrame(anyk).groupby(ct).mean()
        sens.insert(0, "n_te_bao", pd.Series(ct).value_counts())
        sens["median_rna_n_genes"] = M.rna_n_genes[scope].groupby(ct).median()
        col = f"pct_any_k{ks[-1]:g}"
        sens = sens.sort_values(col, ascending=False).reset_index(names="cell_type")
        res.add_table("qc_flag_sensitivity_by_cell_type", sens)
        top = sens.iloc[0]
        res.add_finding(f"Ngưỡng chặt k = {ks[-1]:g} gắn cờ {np.mean(anyk[col]):.1f}% tế bào scope, nhưng {top[col]:.0f}% lớp "
                        f"'{top.cell_type}' (median {top.median_rna_n_genes:,.0f} gene); "
                        f"{int((sens[col] >= 50).sum())}/{len(sens)} lớp bị gắn cờ ≥ 50%.")
        return sens, ks

    # ------------------------------------------------------------------ figures
    def _fig_violin(self, res, ctx, M, thr):
        donor, site = ctx.donor.to_numpy(), ctx.obs["Site"].astype(str).to_numpy()
        donors = [d for d in DONOR_ORDER if (donor == d).any()]
        fig, axes = plt.subplots(3, 2, figsize=(15, 13))
        for ax, (key, lab, _) in zip(axes.ravel(), METRICS):
            y = np.log1p(M[key].to_numpy(float))
            parts = ax.violinplot([y[donor == d] for d in donors], showmedians=True, widths=0.85)
            for b, d in zip(parts["bodies"], donors):
                b.set_facecolor(SPLIT_COLOR[DONOR_SPLIT[d]]); b.set_edgecolor("black"); b.set_alpha(0.75)
            for c in ("cmedians", "cmins", "cmaxes", "cbars"):
                parts[c].set_color("black"); parts[c].set_linewidth(0.8)
            _fit_lim(ax, y, thr[key], "y")
            ax.set_xticks(range(1, len(donors) + 1), [f"{d}\n({','.join(sorted(set(site[donor == d]))).replace('site', 's')})" for d in donors], fontsize=8)
            log1p_axis(ax, "y")
            ax.set(title=lab, ylabel=f"{lab} (log1p)")
            ax.grid(axis="y", alpha=0.3)
        h, l = split_handles()
        fig.legend(h + [plt.Line2D([], [], ls="--", color=LINE_C)], l + ["ngưỡng median ± k·MAD"], loc="upper right", ncol=4)
        fig.suptitle(f"Chỉ số QC theo donor (site) — {tag(len(M))}", fontsize=13, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        res.add_figure("qc_violin_by_donor", fig, f"Phân bố 6 chỉ số QC theo donor, màu theo split, {tag(len(M))}.")

    def _fig_hist(self, res, M, scope, thr):
        sc_name, k = self.params["scope"], self.params["mad_k"]
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
        for ax, (key, lab, _) in zip(axes.ravel(), METRICS):
            x = M[key].to_numpy(float)
            y = np.log1p(x)
            if np.all(x == np.round(x)):  # biến đếm nguyên: biên bin tại số nguyên ± 0,5 để không có khe rỗng
                e = np.unique(np.floor(np.expm1(np.linspace(0, np.log1p(x.max() + 1), 80))))
                bins = np.log1p(np.append(e, e[-1] + 1) - 0.5)
            else:
                bins = np.linspace(y.min(), y.max(), 80)
            ax.hist(y, bins=bins, color=GREY, alpha=0.6, label=f"tất cả (n={len(y):,})")
            ax.hist(y[scope], bins=bins, histtype="step", color=BLUE, lw=1.5, label=f"scope '{sc_name}' (n={scope.sum():,})")
            _fit_lim(ax, y, thr[key], "x")
            ax.plot([], [], ls="--", color=LINE_C, label=f"median ± {k:g}·MAD")
            log1p_axis(ax, "x")
            ax.tick_params(axis="x", labelsize=8)
            ax.set(xlabel=f"{lab} (log1p)", ylabel="Số tế bào", title=lab)
            ax.legend(fontsize=8, loc="upper left", framealpha=0.85)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        fig.suptitle(f"Histogram chỉ số QC, ngưỡng ước lượng trên scope '{sc_name}'", fontsize=13, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        res.add_figure("qc_hist_mad", fig, f"Histogram 6 chỉ số QC và ngưỡng median ± {k:g}·MAD, {tag(len(M))}.")

    def _fig_scatter(self, res, ctx, M, thr):
        n = len(M)
        idx = np.random.default_rng(ctx.seed).choice(n, size=min(self.params["scatter_n"], n), replace=False)
        idx = idx[np.argsort(M.rna_pct_mt.to_numpy()[idx])]  # MT% cao vẽ sau cùng
        fig, ax = plt.subplots(figsize=(9, 7))
        pts = ax.scatter(M.rna_total.to_numpy()[idx], M.rna_n_genes.to_numpy()[idx], c=M.rna_pct_mt.to_numpy()[idx],
                         cmap="viridis", s=3, alpha=0.6, rasterized=True)
        ax.set(xscale="log", yscale="log", xlabel="Tổng UMI RNA (log)", ylabel="Số gene RNA phát hiện (log)",
               title=f"Tổng UMI – số gene, màu = MT% ({len(idx):,}/{n:,} tế bào lấy mẫu)")
        ref_lines(ax, xs=_raw(thr["rna_total"]), ys=_raw(thr["rna_n_genes"]))
        fig.colorbar(pts, ax=ax, label="% UMI gene ty thể")
        ax.grid(alpha=0.3, which="both")
        res.add_figure("qc_scatter_umi_genes", fig, f"Tổng UMI vs số gene, màu MT%, {len(idx):,} tế bào lấy mẫu (seed {ctx.seed}).")

    def _fig_box_ct(self, res, ctx, M, thr, scope):
        df = pd.DataFrame({"ct": ctx.obs["cell_type"].astype(str).to_numpy()[scope], "g": M.rna_n_genes.to_numpy()[scope]})
        med, cnt = df.groupby("ct").g.median().sort_values(), df.ct.value_counts()
        fig, ax = plt.subplots(figsize=(10, max(6, 0.3 * len(med) + 1.5)))
        bp = ax.boxplot([df.g[df.ct == c] for c in med.index], vert=False, showfliers=False, patch_artist=True, widths=0.7,
                        medianprops={"color": "black"})
        for b in bp["boxes"]:
            b.set_facecolor(SKY)
        ax.set_xscale("log")
        ref_lines(ax, xs=_raw(thr["rna_n_genes"]), lw=1.5)
        ax.set_yticks(range(1, len(med) + 1), [f"{c} (n={cnt[c]:,})" for c in med.index], fontsize=8)
        ax.set(xlabel="Số gene RNA phát hiện (log)", title=f"Số gene theo cell_type — {tag(len(df), self.params['scope'])}")
        ax.grid(axis="x", alpha=0.3, which="both")
        fig.tight_layout()
        res.add_figure("qc_box_genes_by_celltype", fig, f"Số gene RNA theo cell_type và ngưỡng toàn cục, {tag(len(df), self.params['scope'])}.")

    def _fig_adt_rna(self, res, M, thr):
        fig, ax = plt.subplots(figsize=(9, 7))
        hb = ax.hexbin(M.rna_total, M.adt_total, xscale="log", yscale="log", bins="log", gridsize=70, cmap="cividis", mincnt=1)
        fig.colorbar(hb, ax=ax, label="Số tế bào trong ô (log)")
        ref_lines(ax, xs=_raw(thr["rna_total"]), ys=_raw(thr["adt_total"]))
        ax.set(xlabel="Tổng UMI RNA (log)", ylabel="Tổng count ADT, 134 protein (log)", title=f"Tổng ADT – tổng RNA ({tag(len(M))})")
        ax.grid(alpha=0.3, which="both")
        res.add_figure("qc_adt_vs_rna", fig, f"Mật độ tổng ADT vs tổng RNA và ngưỡng MAD, {tag(len(M))}.")

    def _fig_flag_ct(self, res, sens, ks, n_scope):
        d = sens.iloc[::-1]  # lớp bị gắn cờ nhiều nhất ở trên cùng
        yy, h = np.arange(len(d)), 0.8 / len(ks)
        fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * len(d) + 1.5)))
        for j, k in enumerate(ks):
            ax.barh(yy + (j - (len(ks) - 1) / 2) * h, d[f"pct_any_k{k:g}"], height=h, color=OKABE[j], label=f"k = {k:g}")
        ax.set_yticks(yy, [f"{c} (n={n:,})" for c, n in zip(d.cell_type, d.n_te_bao)], fontsize=8)
        ax.set(xlabel="% tế bào trong lớp bị gắn cờ", xlim=(0, 100),
               title=f"% bị gắn cờ theo cell_type, ngưỡng median ± k·MAD — {tag(n_scope, self.params['scope'])}")
        ax.legend(loc="lower right", title="k")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        res.add_figure("qc_flag_pct_by_celltype", fig, f"% tế bào mỗi cell_type bị gắn cờ với k ∈ {ks}, {tag(n_scope, self.params['scope'])}.")
