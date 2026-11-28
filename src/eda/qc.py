"""Bước EDA `qc`: chất lượng tế bào theo từng modality (chỉ BÁO CÁO cờ, không loại tế bào).

Lý thuyết: docs/eda/qc.md."""

from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import scanpy as sc
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy import stats

from .base import TEST_DONOR, TRAIN_DONORS, VAL_DONOR, EDAContext, EDAResult, EDAStep, register

SPLIT_COLOR = {"train": "#0072B2", "val": "#E69F00", "test": "#009E73"}  # Okabe–Ito
SPLIT_VI = {"train": "train", "val": "validation", "test": "test"}

# (khóa, nhãn tiếng Việt, phía gắn cờ): "both" = cả hai đuôi, "upper" = chỉ đuôi trên.
METRICS = [
    ("rna_total", "Tổng UMI RNA", "both"),
    ("rna_n_genes", "Số gene RNA phát hiện", "both"),
    ("rna_pct_mt", "% UMI gene ty thể (MT-)", "upper"),
    ("adt_total", "Tổng count ADT (134 protein)", "both"),
    ("adt_n", "Số protein ADT phát hiện", "both"),
    ("iso_total", "Tổng count isotype control", "upper"),
]
LABEL = {k: v for k, v, _ in METRICS}


def _log1p_axis(ax, axis: str):
    """Trục ở thang log1p nhưng nhãn hiển thị giá trị gốc; gọi SAU khi đặt giới hạn trục."""
    lo, hi = np.expm1(ax.get_ylim() if axis == "y" else ax.get_xlim())
    for steps in ([1], [1, 3], [1, 2, 5], [1, 1.5, 2, 3, 5, 7]):
        nice = np.array([0] + [m * 10.0**e for e in range(0, 7) for m in steps])
        nice = nice[(nice >= lo) & (nice <= hi)]
        if len(nice) >= 4:
            break
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(np.log1p(nice)))
    a.set_major_formatter(FuncFormatter(lambda t, _: f"{np.expm1(t):,.0f}"))


def _fit_lim(ax, y, thr, axis: str) -> str:
    """Giới hạn trục theo dữ liệu (không để ngưỡng xa kéo giãn trục); vẽ ngưỡng nằm trong khung, trả mô tả ngưỡng."""
    pad = 0.05 * (y.max() - y.min() or 1)
    lim = (y.min() - pad, y.max() + pad)
    (ax.set_ylim if axis == "y" else ax.set_xlim)(*lim)
    line = ax.axhline if axis == "y" else ax.axvline
    parts = []
    for t, nm in zip(thr, "LU"):
        if np.isfinite(t):
            inside = lim[0] <= t <= lim[1]
            if inside:
                line(t, ls="--", color="#D55E00", lw=1.5)
            parts.append(f"{nm}={np.expm1(t):,.0f}" + ("" if inside else " (ngoài khung)"))
    return ", ".join(parts)


@register
class QCStep(EDAStep):
    name = "qc"
    title = "Chất lượng tế bào (QC) theo từng modality"
    default_params = {"scope": "train", "mad_k": 5.0, "naive_ks": [3.0, 2.0], "scatter_n": 20000}
    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        p = self.params
        k_mad = float(p["mad_k"])
        obs = ctx.obs
        n_cells = ctx.adata.n_obs
        donor = ctx.donor.to_numpy()
        split = np.where(np.isin(donor, TRAIN_DONORS), "train", np.where(donor == VAL_DONOR, "val",
                         np.where(donor == TEST_DONOR, "test", "khác")))
        site = obs["Site"].astype(str).to_numpy()
        ctype = obs["cell_type"].astype(str).to_numpy()
        scope = ctx.scope_mask(p["scope"])

        # ---------- 1. Chỉ số QC từ counts ----------
        G, A = ctx.counts_gex, ctx.counts_adt
        mt_mask = np.asarray(ctx.gex_names.str.upper().str.startswith("MT-"))
        n_mt = int(mt_mask.sum())
        var_g = pd.DataFrame({"mt": mt_mask}, index=ctx.gex_names)
        qg = sc.pp.calculate_qc_metrics(ad.AnnData(X=G, var=var_g), qc_vars=["mt"] if n_mt else [],
                                        percent_top=None, log1p=False, inplace=False)[0]
        qa = sc.pp.calculate_qc_metrics(ad.AnnData(X=A, var=pd.DataFrame(index=ctx.adt_names)),
                                        percent_top=None, log1p=False, inplace=False)[0]
        rna_total = qg["total_counts"].to_numpy(float)
        rna_n = qg["n_genes_by_counts"].to_numpy()
        if n_mt:
            mt_counts = qg["total_counts_mt"].to_numpy(float)
            pct_mt = qg["pct_counts_mt"].to_numpy(float)
        else:
            pct_mt = obs["GEX_pct_counts_mt"].to_numpy(float)
        adt_total = qa["total_counts"].to_numpy(float)
        adt_n = qa["n_genes_by_counts"].to_numpy()
        iso_total = obs["ADT_iso_count"].to_numpy(float)
        M = pd.DataFrame({"rna_total": rna_total, "rna_n_genes": rna_n, "rna_pct_mt": pct_mt,
                          "adt_total": adt_total, "adt_n": adt_n, "iso_total": iso_total})

        res.add_check("Chỉ số QC hữu hạn và không âm", bool(np.isfinite(M.values).all() and (M.values >= 0).all()),
                      f"{M.shape[0]:,} tế bào × {M.shape[1]} chỉ số")
        res.add_check("Ràng buộc logic G ≤ T, G ≤ |gene|, P ≤ |ADT|, MT% ∈ [0,100]",
                      bool((rna_n <= rna_total).all() and (rna_n <= G.shape[1]).all() and (adt_n <= A.shape[1]).all()
                           and (pct_mt >= 0).all() and (pct_mt <= 100).all()),
                      f"max G={rna_n.max():,}/{G.shape[1]:,} gene; max P={adt_n.max()}/{A.shape[1]} protein; "
                      f"max MT%={pct_mt.max():.2f}")
        if n_mt:
            res.add_finding(f"Có {n_mt} gene ty thể (tiền tố `MT-`) trong {G.shape[1]:,} gene GEX; MT% được tính lại từ counts.")
        else:
            res.add_finding("Không có gene tiền tố `MT-` trong tập GEX; MT% dùng nguyên cột `GEX_pct_counts_mt` của nhà cung cấp.")

        # Bảng tóm tắt theo split
        rows = []
        for sp_name in ["train", "val", "test", "all"]:
            m = np.ones(n_cells, bool) if sp_name == "all" else split == sp_name
            for key, lab, _ in METRICS:
                x = M.loc[m, key].to_numpy()
                q = np.quantile(x, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
                rows.append({"split": sp_name, "chi_so": key, "mo_ta": lab, "n_te_bao": int(m.sum()), "mean": x.mean(),
                             "min": q[0], "q01": q[1], "q25": q[2], "median": q[3], "q75": q[4], "q99": q[5], "max": q[6]})
        res.add_table("qc_metrics_summary", pd.DataFrame(rows))

        # ---------- 2. Đối chiếu với cột nhà cung cấp ----------
        cons = []
        iso_df = ctx.adata.obsm["ADT_isotype_controls"]
        iso_vals = np.asarray(iso_df.values if hasattr(iso_df, "values") else iso_df, dtype=float)
        iso_is_int = bool(np.allclose(iso_vals, np.round(iso_vals)))
        iso_detected = (iso_vals > 0).sum(1)

        prov = obs["ADT_total_counts"].to_numpy(float)
        d = prov - (adt_total + iso_total)
        ok = np.abs(d).max() == 0
        cons.append({"cot_nha_cung_cap": "ADT_total_counts", "so_sanh_voi": "adt_total + ADT_iso_count",
                     "ty_le_khop_chinh_xac": np.mean(d == 0), "max_lech_tuyet_doi": np.abs(d).max(),
                     "ty_le_khop_khong_cong_isotype": np.mean(prov == adt_total)})
        res.add_check("ADT_total_counts = tổng 134 ADT + isotype", ok,
                      f"khớp chính xác {np.mean(d == 0):.2%}; chỉ tổng 134 ADT khớp {np.mean(prov == adt_total):.2%}")

        prov = obs["ADT_n_antibodies_by_counts"].to_numpy(float)
        d = prov - (adt_n + iso_detected)
        cons.append({"cot_nha_cung_cap": "ADT_n_antibodies_by_counts",
                     "so_sanh_voi": "adt_n + số isotype > 0 (obsm)", "ty_le_khop_chinh_xac": np.mean(d == 0),
                     "max_lech_tuyet_doi": np.abs(d).max(), "ty_le_khop_khong_cong_isotype": np.mean(prov == adt_n)})
        res.add_check("ADT_n_antibodies_by_counts = số ADT phát hiện + số isotype phát hiện", np.abs(d).max() == 0,
                      f"khớp chính xác {np.mean(d == 0):.2%}; không cộng isotype chỉ khớp {np.mean(prov == adt_n):.2%}")

        prov = obs["GEX_n_genes_by_counts"].to_numpy(float)
        d = prov - rna_n
        rho = stats.spearmanr(prov, rna_n).statistic
        cons.append({"cot_nha_cung_cap": "GEX_n_genes_by_counts", "so_sanh_voi": "rna_n_genes (13.953 gene)",
                     "ty_le_khop_chinh_xac": np.mean(d == 0), "max_lech_tuyet_doi": np.abs(d).max(),
                     "median_lech": np.median(d), "spearman": rho})
        res.add_check("GEX_n_genes_by_counts ≥ số gene tự tính (nhà cung cấp đếm trước khi lọc gene)",
                      bool((d >= 0).all() and rho > 0.99),
                      f"khớp chính xác {np.mean(d == 0):.2%}; lệch (cung cấp − tự tính) ∈ [{d.min():.0f}, {d.max():.0f}], "
                      f"median {np.median(d):.0f}; Spearman {rho:.4f}")

        if n_mt:
            prov = obs["GEX_pct_counts_mt"].to_numpy(float)
            d = prov - pct_mt
            # Nếu nhà cung cấp chia cho tổng UMI trên nhiều gene hơn thì T_ngầm = mt_counts/prov ≥ T_tự_tính.
            pos = prov > 0
            ratio = mt_counts[pos] / (prov[pos] / 100) / rna_total[pos]
            cons.append({"cot_nha_cung_cap": "GEX_pct_counts_mt", "so_sanh_voi": "rna_pct_mt",
                         "ty_le_khop_chinh_xac": np.mean(np.abs(d) < 1e-3), "max_lech_tuyet_doi": np.abs(d).max(),
                         "median_lech": np.median(d), "spearman": stats.spearmanr(prov, pct_mt).statistic,
                         "ty_so_tong_UMI_ngam_min": ratio.min(), "ty_so_tong_UMI_ngam_median": np.median(ratio)})
            res.add_check("GEX_pct_counts_mt ≤ MT% tự tính (mẫu số của nhà cung cấp gồm cả gene đã bị lọc)",
                          bool((d <= 1e-3).all() and ratio.min() >= 1 - 1e-4),
                          f"lệch (cung cấp − tự tính) ∈ [{d.min():.3f}, {d.max():.3f}] điểm %; tổng UMI ngầm của nhà cung cấp "
                          f"/ tổng tự tính: min {ratio.min():.4f}, median {np.median(ratio):.4f}, max {ratio.max():.3f}")
            res.add_finding(
                f"`GEX_n_genes_by_counts` và `GEX_pct_counts_mt` được nhà cung cấp tính trên bộ gene trước khi lọc: số gene "
                f"của họ lớn hơn số tự tính trung vị {np.median(obs['GEX_n_genes_by_counts'].to_numpy() - rna_n):.0f} gene "
                f"(tối đa {np.max(obs['GEX_n_genes_by_counts'].to_numpy() - rna_n):.0f}); tổng UMI ngầm của họ lớn hơn tổng "
                f"tự tính trung vị {np.median(ratio) - 1:.2%} (tối đa {ratio.max() - 1:.1%}).")
        res.add_finding(
            f"`ADT_total_counts` = tổng {A.shape[1]} ADT + `ADT_iso_count` (isotype) ở {np.mean(obs['ADT_total_counts'].to_numpy() == adt_total + iso_total):.2%} tế bào; "
            f"`ADT_n_antibodies_by_counts` cũng đếm cả isotype. `obsm['ADT_isotype_controls']` "
            f"{'là số nguyên' if iso_is_int else 'KHÔNG phải số nguyên (đã chuẩn hóa)'}, nên tổng isotype lấy từ `obs['ADT_iso_count']`.")
        res.add_table("qc_consistency", pd.DataFrame(cons))

        # Dấu vết lọc cứng của nhà cung cấp
        edge = pd.DataFrame([
            {"chi_so": c, "min": obs[c].min(), "max": obs[c].max()}
            for c in ["GEX_n_genes_by_counts", "GEX_pct_counts_mt", "ADT_total_counts", "ADT_n_antibodies_by_counts", "ADT_iso_count"]
        ] + [{"chi_so": f"{k} (tự tính)", "min": M[k].min(), "max": M[k].max()} for k in M])
        res.add_table("qc_provider_range", edge)
        res.add_finding(
            f"Dấu vết lọc cứng (dữ liệu đã được nhà cung cấp lọc): `ADT_total_counts` nhỏ nhất = {obs['ADT_total_counts'].min():,.0f}, "
            f"`GEX_pct_counts_mt` lớn nhất = {obs['GEX_pct_counts_mt'].max():.2f}%, `GEX_n_genes_by_counts` nhỏ nhất = "
            f"{obs['GEX_n_genes_by_counts'].min():,}, tổng UMI RNA tự tính nhỏ nhất = {rna_total.min():,.0f}. Giá trị biên sát một số "
            f"tròn kèm histogram bị cắt phẳng tại đó gợi ý ngưỡng lọc cứng.")

        # ---------- 3. Gắn cờ robust median ± k·MAD (ước lượng trên scope) ----------
        res.add_check(f"Tập ước lượng ngưỡng (scope='{p['scope']}') chỉ chứa donor hợp lệ, không rỗng",
                      bool(scope.sum() > 0 and (p["scope"] != "train" or set(donor[scope]) <= set(TRAIN_DONORS))),
                      f"{scope.sum():,} tế bào, donor: {', '.join(sorted(set(donor[scope])))}")
        flags = pd.DataFrame(index=range(n_cells))
        thr_rows = []
        thr, robust = {}, {}
        for key, lab, side in METRICS:
            y = np.log1p(M[key].to_numpy(float))
            ys = y[scope]
            med = np.median(ys)
            mad = stats.median_abs_deviation(ys, scale="normal")
            lo = med - k_mad * mad if side == "both" else -np.inf
            hi = med + k_mad * mad
            if mad == 0:  # MAD suy biến -> không gắn cờ (tránh gắn cờ mọi giá trị ≠ median)
                lo, hi = -np.inf, np.inf
            thr[key] = (lo, hi)
            robust[key] = (y, med, mad, side)
            low, high = y < lo, y > hi
            flags[key] = low | high
            r = {"chi_so": key, "mo_ta": lab, "phia": side, "median_log1p": med, "mad_log1p": mad,
                 "nguong_duoi_goc": np.expm1(lo) if np.isfinite(lo) else np.nan,
                 "nguong_tren_goc": np.expm1(hi) if np.isfinite(hi) else np.nan,
                 "n_duoi": int(low.sum()), "n_tren": int(high.sum()), "pct_tat_ca": flags[key].mean() * 100}
            for s in ["train", "val", "test"]:
                r[f"pct_{s}"] = flags.loc[split == s, key].mean() * 100
            thr_rows.append(r)
        flags["any"] = flags[[k for k, _, _ in METRICS]].any(axis=1)
        thr_df = pd.DataFrame(thr_rows)
        res.add_table("qc_mad_thresholds", thr_df)
        res.add_check("Không loại tế bào nào: bảng cờ có đủ mọi tế bào", len(flags) == n_cells,
                      f"{len(flags):,} dòng cờ / {n_cells:,} tế bào")

        flag_cols = [k for k, _, _ in METRICS] + ["any"]
        fl = flags[flag_cols].astype(float) * 100
        by_donor = fl.groupby(donor).mean().add_prefix("pct_")
        by_donor.insert(0, "n_te_bao", pd.Series(donor).value_counts())
        by_donor.insert(0, "site", pd.Series(site).groupby(donor).agg(lambda s: ",".join(sorted(set(s)))))
        by_donor.insert(0, "split", pd.Series(split).groupby(donor).first())
        med_donor = M.groupby(donor).median().add_prefix("median_")
        by_donor = by_donor.join(med_donor).reset_index(names="DonorID")
        order = {"train": 0, "val": 1, "test": 2}
        by_donor = by_donor.sort_values(["split", "DonorID"], key=lambda s: s.map(order) if s.name == "split" else s)
        res.add_table("qc_by_donor", by_donor)

        by_ct = fl.groupby(ctype).mean().add_prefix("pct_")
        by_ct.insert(0, "n_te_bao", pd.Series(ctype).value_counts())
        by_ct = by_ct.join(M.groupby(ctype).median().add_prefix("median_"))
        by_ct = by_ct.sort_values("pct_any", ascending=False).reset_index(names="cell_type")
        res.add_table("qc_by_cell_type", by_ct)

        for _, r in thr_df.iterrows():
            lo_s = "—" if np.isnan(r.nguong_duoi_goc) else f"{r.nguong_duoi_goc:,.1f}"
            res.add_finding(
                f"{r.mo_ta}: ngưỡng (ước lượng trên {scope.sum():,} tế bào scope '{p['scope']}', k={k_mad:g}) "
                f"[{lo_s}, {r.nguong_tren_goc:,.1f}]; gắn cờ {r.n_duoi + r.n_tren:,} tế bào ({r.pct_tat_ca:.2f}%: "
                f"train {r.pct_train:.2f}%, val {r.pct_val:.2f}%, test {r.pct_test:.2f}%).")
        res.add_finding(
            f"Tổng cộng {int(flags['any'].sum()):,}/{n_cells:,} tế bào ({flags['any'].mean():.2%}) bị gắn cờ ở ít nhất một chỉ số; "
            f"donor có tỷ lệ cao nhất là {by_donor.loc[by_donor.pct_any.idxmax(), 'DonorID']} "
            f"({by_donor.pct_any.max():.2f}%), thấp nhất {by_donor.loc[by_donor.pct_any.idxmin(), 'DonorID']} ({by_donor.pct_any.min():.2f}%). "
            f"Đây chỉ là cờ báo cáo, không loại tế bào.")

        # ---------- 4. Dịch chuyển batch: Kruskal–Wallis + epsilon² ----------
        kw_rows = []
        for grp_name, grp in [("DonorID", donor), ("Site", site)]:
            g = grp[scope]
            for key, lab, _ in METRICS:
                x = M.loc[scope, key].to_numpy(float)
                levels = np.unique(g)
                H, pv = stats.kruskal(*[x[g == u] for u in levels])
                k, n = len(levels), len(x)
                kw_rows.append({"nhom": grp_name, "chi_so": key, "mo_ta": lab, "k": k, "n": n, "H": H, "p_value": pv,
                                "epsilon2": (H - k + 1) / (n - k)})
        kw = pd.DataFrame(kw_rows)
        res.add_table("qc_batch_kruskal", kw)
        res.add_check("ε² nằm trong [−0,01; 1]", bool(kw.epsilon2.between(-0.01, 1).all()),
                      f"ε² ∈ [{kw.epsilon2.min():.4f}, {kw.epsilon2.max():.4f}]")
        for grp_name in ["DonorID", "Site"]:
            s = kw[kw.nhom == grp_name].sort_values("epsilon2", ascending=False)
            res.add_finding(
                f"Dịch chuyển QC theo {grp_name} (scope '{p['scope']}', số nhóm = {s.k.iloc[0]}): ε² lớn nhất ở {s.mo_ta.iloc[0]} "
                f"({s.epsilon2.iloc[0]:.3f}), nhỏ nhất ở {s.mo_ta.iloc[-1]} ({s.epsilon2.iloc[-1]:.3f}); "
                + "; ".join(f"{r.chi_so}={r.epsilon2:.3f}" for r in s.itertuples()) + ".")

        # ---------- 5. Cảnh báo sinh học theo cell_type: độ nhạy theo k ----------
        ks = sorted({k_mad, *map(float, p["naive_ks"])}, reverse=True)

        def any_flag(k):
            f = np.zeros(n_cells, bool)
            for y, med, mad, side in robust.values():
                if mad > 0:
                    f |= (y > med + k * mad) | ((y < med - k * mad) if side == "both" else False)
            return f

        sens = pd.DataFrame({"cell_type": ctype, **{f"pct_any_k{k:g}": any_flag(k) * 100.0 for k in ks}})
        overall = sens.drop(columns="cell_type").mean()
        sens = sens.groupby("cell_type").mean()
        sens.insert(0, "n_te_bao", pd.Series(ctype).value_counts())
        sens["median_rna_n_genes"] = pd.Series(rna_n).groupby(ctype).median()
        k_min = ks[-1]
        col = f"pct_any_k{k_min:g}"
        sens = sens.sort_values(col, ascending=False).reset_index()
        res.add_table("qc_flag_sensitivity_by_cell_type", sens)
        top = sens.head(5)
        res.add_finding(
            f"Ngưỡng toàn cục chặt hơn (k={k_min:g}) gắn cờ {overall[col]:.2f}% toàn bộ tế bào nhưng tập trung vào vài lớp: "
            + "; ".join(f"{r.cell_type} {getattr(r, col):.1f}% (n={r.n_te_bao:,}, median số gene {r.median_rna_n_genes:,.0f})"
                        for r in top.itertuples())
            + f" (median số gene toàn bộ {np.median(rna_n):,.0f}). Lọc theo ngưỡng toàn cục sẽ xóa có hệ thống các lớp này "
              f"vì đặc điểm sinh học, không phải vì tế bào lỗi.")
        res.add_finding(
            "Số lớp có ≥ 50% tế bào bị gắn cờ: " + ", ".join(
                f"k={k:g}: {int((sens[f'pct_any_k{k:g}'] >= 50).sum())}/{len(sens)}" for k in ks) + ".")
        res.add_check("Tỷ lệ cờ tăng đơn điệu khi k giảm (ngưỡng lồng nhau)",
                      bool(np.all(np.diff([overall[f"pct_any_k{k:g}"] for k in ks]) >= 0)),
                      ", ".join(f"k={k:g}: {overall[f'pct_any_k{k:g}']:.2f}%" for k in ks))

        # ---------- 6. Hình ----------
        self._fig_violin(res, ctx, M, donor, split, site, thr)
        self._fig_hist(res, M, scope, thr, p["scope"], k_mad)
        self._fig_scatter(res, ctx, M, thr, k_mad)
        self._fig_box_ct(res, M, ctype, thr, k_mad)
        rho_ar = self._fig_adt_rna(res, M, thr)
        res.add_finding(f"Tổng ADT và tổng UMI RNA tương quan Spearman ρ = {rho_ar:.3f} trên {n_cells:,} tế bào.")
        self._fig_flag_ct(res, sens, ks, n_cells, p["scope"])
        return res

    # ------------------------------------------------------------------ figures
    def _fig_violin(self, res, ctx, M, donor, split, site, thr):
        donors = [d for d in list(TRAIN_DONORS) + [VAL_DONOR, TEST_DONOR] if (donor == d).any()]
        sites = {d: ",".join(s.replace("site", "s") for s in sorted(set(site[donor == d]))) for d in donors}
        fig, axes = plt.subplots(3, 2, figsize=(15, 13))
        for ax, (key, lab, _) in zip(axes.ravel(), METRICS):
            y = np.log1p(M[key].to_numpy(float))
            data = [y[donor == d] for d in donors]
            parts = ax.violinplot(data, showmedians=True, widths=0.85)
            for b, d in zip(parts["bodies"], donors):
                sp = split[donor == d][0]
                b.set_facecolor(SPLIT_COLOR[sp]); b.set_edgecolor("black"); b.set_alpha(0.75)
            for c in ("cmedians", "cmins", "cmaxes", "cbars"):
                parts[c].set_color("black"); parts[c].set_linewidth(0.8)
            tdesc = _fit_lim(ax, y, thr[key], "y")
            ax.set_xticks(range(1, len(donors) + 1), [f"{d}\n({sites[d]})" for d in donors], fontsize=8)
            _log1p_axis(ax, "y")
            ax.set_title(f"{lab}\nngưỡng: {tdesc}", fontsize=10)
            ax.set_ylabel(f"{lab} (thang log1p)")
            ax.grid(axis="y", alpha=0.3)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75) for c in SPLIT_COLOR.values()]
        handles.append(plt.Line2D([], [], ls="--", color="#D55E00"))
        fig.legend(handles, [SPLIT_VI[s] for s in SPLIT_COLOR] + ["ngưỡng median ± k·MAD"], loc="upper right", ncol=4,
                   bbox_to_anchor=(0.99, 1.0))
        fig.suptitle(f"Phân bố chỉ số QC theo donor (n = {len(donor):,} tế bào, mọi split; nhãn: DonorID (site))",
                     fontsize=13, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        res.add_figure("qc_violin_by_donor", fig,
                       "Violin phân bố 6 chỉ số QC cho từng donor (trục dọc thang log1p, nhãn là giá trị gốc), màu theo split "
                       "train/validation/test; vạch ngang trong violin là median, đường đứt nét là ngưỡng (chỉ hiện khi nằm trong khung) median ± k·MAD ước lượng "
                       "trên scope. Đọc: so sánh vị trí median giữa các donor để thấy dịch chuyển batch. Nếu dữ liệu hợp lệ, các "
                       "donor có hình dạng tương tự, chênh lệch median vừa phải; đáy/đỉnh phẳng ở cùng giá trị cho mọi donor là dấu "
                       "vết lọc cứng của nhà cung cấp.")

    def _fig_hist(self, res, M, scope, thr, scope_name, k_mad):
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
        for ax, (key, lab, _) in zip(axes.ravel(), METRICS):
            y = np.log1p(M[key].to_numpy(float))
            x = M[key].to_numpy(float)
            if np.all(x == np.round(x)):  # biến đếm nguyên: biên bin tại số nguyên ± 0,5 để không có khe rỗng
                e = np.unique(np.floor(np.expm1(np.linspace(0, np.log1p(x.max() + 1), 80))))
                bins = np.log1p(np.append(e, e[-1] + 1) - 0.5)
            else:
                bins = np.linspace(y.min(), y.max(), 80)
            ax.hist(y, bins=bins, color="#999999", alpha=0.6, label=f"tất cả (n={len(y):,})")
            ax.hist(y[scope], bins=bins, histtype="step", color="#0072B2", lw=1.5,
                    label=f"scope '{scope_name}' (n={scope.sum():,})")
            tdesc = _fit_lim(ax, y, thr[key], "x")
            ax.plot([], [], ls="--", color="#D55E00", label=f"ngưỡng {tdesc}")
            _log1p_axis(ax, "x")
            ax.tick_params(axis="x", labelsize=8)
            ax.set_xlabel(f"{lab} (thang log1p)")
            ax.set_ylabel("Số tế bào")
            ax.set_title(lab, fontsize=11)
            ax.legend(fontsize=8, loc="upper left", framealpha=0.85)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # chừa chỗ cho chú giải
        fig.suptitle(f"Histogram chỉ số QC và ngưỡng median ± {k_mad:g}·MAD (ước lượng trên scope '{scope_name}', áp cho mọi tế bào)",
                     fontsize=13, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        res.add_figure("qc_hist_mad", fig,
                       "Histogram của từng chỉ số QC trên thang log1p (nhãn trục là giá trị gốc): cột xám là mọi tế bào, đường "
                       "xanh là tế bào thuộc scope dùng để ước lượng ngưỡng; đường đứt nét cam là ngưỡng L/U = median ± k·MAD. "
                       "Đọc: phần nằm ngoài L/U là tế bào bị gắn cờ. Nếu dữ liệu hợp lệ, phân bố một đỉnh, đuôi giảm dần; mép bị "
                       "cắt dựng đứng (ví dụ ở ADT tổng ≈ 200 hoặc MT% ≈ 20%) cho thấy nhà cung cấp đã lọc cứng.")

    def _fig_scatter(self, res, ctx, M, thr, k_mad):
        rng = np.random.default_rng(ctx.seed)
        n = len(M)
        idx = rng.choice(n, size=min(self.params["scatter_n"], n), replace=False)
        idx = idx[np.argsort(M["rna_pct_mt"].to_numpy()[idx])]  # vẽ MT% cao sau cùng để nổi lên trên
        fig, ax = plt.subplots(figsize=(9, 7))
        sc = ax.scatter(M["rna_total"].to_numpy()[idx], M["rna_n_genes"].to_numpy()[idx],
                        c=M["rna_pct_mt"].to_numpy()[idx], cmap="viridis", s=3, alpha=0.6, rasterized=True)
        ax.set_xscale("log"); ax.set_yscale("log")
        lims = ax.get_xlim(), ax.get_ylim()  # ngưỡng ngoài vùng dữ liệu không được kéo giãn trục
        for key, fn in (("rna_total", ax.axvline), ("rna_n_genes", ax.axhline)):
            for t in thr[key]:
                if np.isfinite(t):
                    fn(np.expm1(t), ls="--", color="#D55E00", lw=1)
        ax.set_xlim(lims[0]); ax.set_ylim(lims[1])
        fig.colorbar(sc, ax=ax, label="% UMI gene ty thể")
        ax.set_xlabel("Tổng UMI RNA (log)")
        ax.set_ylabel("Số gene RNA phát hiện (log)")
        ax.set_title(f"Tổng UMI – số gene, màu theo MT% (mẫu ngẫu nhiên {len(idx):,}/{n:,} tế bào, seed {ctx.seed})")
        ax.grid(alpha=0.3, which="both")
        res.add_figure("qc_scatter_umi_genes", fig,
                       f"Mỗi điểm là một tế bào (mẫu ngẫu nhiên cố định seed); trục log tổng UMI RNA và số gene phát hiện, màu là "
                       f"% UMI ty thể; đường đứt nét là ngưỡng (chỉ hiện khi nằm trong khung) median ± {k_mad:g}·MAD. Đọc: dữ liệu hợp lệ cho một dải hẹp gần "
                       f"tuyến tính trên thang log (số gene tăng chậm hơn tổng UMI do bão hòa); tế bào chất lượng kém nằm góc "
                       f"dưới-trái và có MT% cao (màu vàng).")

    def _fig_box_ct(self, res, M, ctype, thr, k_mad):
        df = pd.DataFrame({"ct": ctype, "g": M["rna_n_genes"].to_numpy()})
        med = df.groupby("ct").g.median().sort_values()
        cnt = df.ct.value_counts()
        data = [df.g[df.ct == c].to_numpy() for c in med.index]
        fig, ax = plt.subplots(figsize=(10, max(6, 0.3 * len(med) + 1.5)))
        bp = ax.boxplot(data, vert=False, showfliers=False, patch_artist=True, widths=0.7,
                        medianprops={"color": "black"})
        for b in bp["boxes"]:
            b.set_facecolor("#56B4E9")
        lo, hi = thr["rna_n_genes"]
        ax.set_xscale("log")
        xl = ax.get_xlim()
        for t in (lo, hi):
            if np.isfinite(t):
                ax.axvline(np.expm1(t), ls="--", color="#D55E00", lw=1.5)
        ax.axvline(np.median(df.g), ls=":", color="black", lw=1)
        ax.set_xlim(xl)
        ax.set_yticks(range(1, len(med) + 1), [f"{c} (n={cnt[c]:,})" for c in med.index], fontsize=8)
        ax.set_xlabel("Số gene RNA phát hiện (log)")
        ax.set_title(f"Số gene theo cell_type, sắp theo median (n = {len(df):,} tế bào, mọi split)\n"
                     f"đứt nét cam: ngưỡng toàn cục ± {k_mad:g}·MAD; chấm đen: median toàn bộ", fontsize=11)
        ax.grid(axis="x", alpha=0.3, which="both")
        fig.tight_layout()
        res.add_figure("qc_box_genes_by_celltype", fig,
                       "Boxplot số gene RNA phát hiện cho từng cell_type (hộp = Q1–Q3, vạch = median, râu = 1,5·IQR, không vẽ "
                       "outlier), sắp tăng dần theo median, trục log. Đường đứt nét là ngưỡng toàn cục. Đọc: lớp nằm sát/dưới "
                       "ngưỡng dưới có ít gene do bản chất sinh học (ví dụ hồng cầu lưới mất nhân). Nếu dữ liệu hợp lệ, khác "
                       "biệt giữa các lớp là có hệ thống và ổn định, nên ngưỡng toàn cục sẽ cắt lệch về các lớp này.")

    def _fig_adt_rna(self, res, M, thr) -> float:
        x, y = M["rna_total"].to_numpy(), M["adt_total"].to_numpy()
        rho = stats.spearmanr(x, y).statistic
        fig, ax = plt.subplots(figsize=(9, 7))
        hb = ax.hexbin(x, y, xscale="log", yscale="log", bins="log", gridsize=70, cmap="cividis", mincnt=1)
        fig.colorbar(hb, ax=ax, label="Số tế bào trong ô (log)")
        lims = ax.get_xlim(), ax.get_ylim()
        for key, fn in (("rna_total", ax.axvline), ("adt_total", ax.axhline)):
            for t in thr[key]:
                if np.isfinite(t):
                    fn(np.expm1(t), ls="--", color="#D55E00", lw=1)
        ax.set_xlim(lims[0]); ax.set_ylim(lims[1])
        ax.set_xlabel("Tổng UMI RNA (log)")
        ax.set_ylabel("Tổng count ADT, 134 protein (log)")
        ax.set_title(f"Tổng ADT – tổng RNA (n = {len(x):,} tế bào, mọi split; Spearman ρ = {rho:.3f})")
        ax.grid(alpha=0.3, which="both")
        res.add_figure("qc_adt_vs_rna", fig,
                       "Hexbin mật độ tế bào theo tổng UMI RNA (trục ngang) và tổng count ADT (trục dọc), cả hai thang log; màu "
                       "là số tế bào mỗi ô (log); đường đứt nét là ngưỡng (chỉ hiện khi nằm trong khung) MAD của từng modality. Đọc: hai modality đo cùng một tế "
                       "bào nên kỳ vọng tương quan dương vừa phải; một modality tốt nhưng modality kia rất thấp gợi ý lỗi gắn "
                       "kháng thể hoặc thu RNA. Dữ liệu hợp lệ: một khối chính, ít điểm rời.")
        return rho

    def _fig_flag_ct(self, res, sens, ks, n_cells, scope_name):
        d = sens.iloc[::-1]  # lớp bị gắn cờ nhiều nhất ở trên cùng
        yy = np.arange(len(d))
        h = 0.8 / len(ks)
        colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
        fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * len(d) + 1.5)))
        for j, k in enumerate(ks):
            ax.barh(yy + (j - (len(ks) - 1) / 2) * h, d[f"pct_any_k{k:g}"], height=h, color=colors[j % len(colors)],
                    label=f"k = {k:g}")
        ax.set_yticks(yy, [f"{c} (n={n:,})" for c, n in zip(d.cell_type, d.n_te_bao)], fontsize=8)
        ax.set_xlabel("% tế bào trong lớp bị gắn cờ (bất kỳ chỉ số nào)")
        ax.set_xlim(0, 100)
        ax.set_title(f"% tế bào bị gắn cờ theo cell_type với ngưỡng toàn cục median ± k·MAD\n"
                     f"(ước lượng trên scope '{scope_name}', áp cho n = {n_cells:,} tế bào)", fontsize=11)
        ax.legend(loc="lower right", title="hệ số k")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        res.add_figure("qc_flag_pct_by_celltype", fig,
                       "Thanh ngang: % tế bào của mỗi cell_type bị gắn cờ bởi ít nhất một chỉ số QC, với các hệ số k khác nhau "
                       "(k lớn = ngưỡng lỏng; k nhỏ = ngưỡng 'ngây thơ' chặt hơn), sắp theo % ở k nhỏ nhất. Đọc: nếu cờ chỉ phản "
                       "ánh tế bào lỗi ngẫu nhiên thì các lớp có tỷ lệ gần nhau; lớp có thanh dài vượt trội cho thấy ngưỡng toàn "
                       "cục đang nhắm vào đặc điểm sinh học của lớp, và lọc theo ngưỡng đó sẽ xóa phần lớn lớp khỏi bài toán.")
