"""Bước EDA `integrity`: kiểm tra toàn vẹn schema, giá trị thiếu, tính hợp lệ của counts,
định danh feature và nguồn gốc ma trận `X` (vì sao phải bắt đầu từ `layers['counts']`)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from .base import TEST_DONOR, TRAIN_DONORS, VAL_DONOR, EDAContext, EDAResult, EDAStep, clr, register

# Bảng màu Okabe–Ito (an toàn cho người mù màu).
OKABE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
PASS_C, FAIL_C = "#0072B2", "#D55E00"
PSEUDO_MISSING = {"", "nan", "NaN", "NA", "N/A", "None", "none", "null", "unknown", "Unknown"}


def _validity(data: np.ndarray) -> dict:
    """Đếm lỗi trên các phần tử lưu trữ (nnz) của một ma trận thưa."""
    finite = np.isfinite(data)
    d = data[finite] if not finite.all() else data
    return {
        "n_khong_huu_han": int((~finite).sum()),
        "n_am": int((d < 0).sum()),
        "n_khong_nguyen": int((d != np.round(d)).sum()),
        "n_so_0_tuong_minh": int((d == 0).sum()),
    }


def _row_of_nnz(M: sp.csr_matrix) -> np.ndarray:
    return np.repeat(np.arange(M.shape[0], dtype=np.int64), np.diff(M.indptr))


def _corr_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    a, b = a.ravel(), b.ravel()
    return float(np.corrcoef(a, b)[0, 1]), float(np.abs(a - b).max()), float(np.sqrt(np.mean((a - b) ** 2)))


@register
class IntegrityStep(EDAStep):
    name = "integrity"
    title = "Kiểm tra toàn vẹn và nguồn gốc dữ liệu"
    default_params = {
        "scope": "train",  # phạm vi tế bào cho phần nguồn gốc X (mục 5); mục 1–4 luôn kiểm toàn bộ
        "rtol": 1e-5,  # sai số tương đối cho phép khi so X với counts/size_factor (float32 ~1.2e-7)
        "n_plot_points": 20000,  # số điểm lấy mẫu cho hình scatter
        "chunk_rows": 10000,  # số hàng mỗi khối khi duyệt ma trận thưa
    }

    def run(self, ctx: EDAContext) -> EDAResult:
        p = self.params
        res = EDAResult()
        a = ctx.adata
        n, nv = a.n_obs, a.n_vars
        rng = np.random.default_rng(ctx.seed)

        # ---------------- 1. Schema ----------------
        ov = [("X", f"{a.X.shape}", str(a.X.dtype), type(a.X).__name__, int(getattr(a.X, "nnz", -1)))]
        for k, v in a.layers.items():
            ov.append((f"layers['{k}']", f"{v.shape}", str(v.dtype), type(v).__name__, int(getattr(v, "nnz", -1))))
        for k, v in a.obsm.items():
            ov.append((f"obsm['{k}']", f"{v.shape}", str(getattr(v, "dtype", "bảng")), type(v).__name__, -1))
        ov.append(("uns", ", ".join(a.uns.keys()), "", "dict", -1))
        res.add_table("schema_tong_quan", pd.DataFrame(ov, columns=["doi_tuong", "shape", "dtype", "kieu", "nnz"]))

        def col_summary(df: pd.DataFrame) -> pd.DataFrame:
            rows = []
            for c in df.columns:
                s = df[c]
                vals = s.dropna().astype(str)
                pseudo = int(vals.isin(PSEUDO_MISSING).sum())
                rows.append((c, str(s.dtype), int(s.nunique(dropna=True)), int(s.isna().sum()),
                             100 * s.isna().mean(), pseudo, "; ".join(vals.unique()[:3])))
            return pd.DataFrame(rows, columns=["cot", "dtype", "n_unique", "n_thieu", "pct_thieu", "n_gia_thieu", "vi_du"])

        obs_tab = col_summary(a.obs)
        res.add_table("schema_obs", obs_tab)
        res.add_table("schema_var", col_summary(a.var))

        ft = a.var["feature_types"].astype(str)
        ft_counts = ft.value_counts()
        res.add_table("so_feature_theo_modality", ft_counts.rename_axis("feature_types").reset_index(name="n"))
        n_gex, n_adt = int(ctx.gex_mask.sum()), int(ctx.adt_mask.sum())

        res.add_check("Shape X khớp layers['counts']", a.X.shape == a.layers["counts"].shape,
                      f"X {a.X.shape}, counts {a.layers['counts'].shape}")
        bad_obsm = [k for k, v in a.obsm.items() if v.shape[0] != n]
        res.add_check("Mọi obsm có đúng n_obs hàng", not bad_obsm,
                      f"{len(a.obsm)} khóa obsm; lệch: {bad_obsm or 'không'}")
        res.add_check("feature_types chỉ gồm GEX/ADT và phủ mọi feature", set(ft_counts.index) <= {"GEX", "ADT"}
                      and n_gex + n_adt == nv, f"GEX={n_gex:,}, ADT={n_adt:,}, tổng={nv:,}")
        res.add_check("obs_names duy nhất", a.obs_names.is_unique,
                      f"{n:,} tế bào, {int(a.obs_names.duplicated().sum())} tên trùng")
        res.add_finding(f"Tệp có {n:,} tế bào × {nv:,} feature (GEX {n_gex:,}, ADT {n_adt:,}); "
                        f"layers: {list(a.layers.keys())}; obsm: {list(a.obsm.keys())}; "
                        f"{a.obs.shape[1]} cột obs, {a.var.shape[1]} cột var.")

        # ---------------- 2. Giá trị thiếu ----------------
        key_cols = ["cell_type", "DonorID", "Site"]
        key_miss = {c: int(a.obs[c].isna().sum()) + int(obs_tab.set_index("cot").loc[c, "n_gia_thieu"]) for c in key_cols}
        res.add_check("cell_type, DonorID, Site không thiếu (NaN hoặc giả-thiếu)", sum(key_miss.values()) == 0,
                      ", ".join(f"{c}={v}" for c, v in key_miss.items()) + "; nếu >0 áp dụng quy tắc (iii)")
        donors = set(ctx.donor.unique())
        expected = set(TRAIN_DONORS) | {VAL_DONOR, TEST_DONOR}
        res.add_check("Tập DonorID khớp 9 donor của protocol", donors == expected,
                      f"có {len(donors)} donor; thiếu {sorted(expected - donors) or 'không'}; thừa {sorted(donors - expected) or 'không'}")
        miss_cols = obs_tab[obs_tab.n_thieu > 0]
        res.add_finding(
            "Giá trị thiếu trong obs: " + (
                "; ".join(f"`{r.cot}` {r.n_thieu:,} ({r.pct_thieu:.1f}%)" for r in miss_cols.itertuples())
                if len(miss_cols) else "không cột nào có NaN") +
            f". Các cột khóa: " + ", ".join(f"`{c}` thiếu {v:,}" for c, v in key_miss.items()) +
            " ⇒ theo quy tắc (iii) " + ("không cần loại tế bào nào khỏi phân loại/donor split."
                                        if sum(key_miss.values()) == 0 else "phải loại các tế bào thiếu khỏi nhánh tương ứng."))
        n_pseudo = int(obs_tab.n_gia_thieu.sum())
        res.add_finding(f"Tổng số giá trị giả-thiếu (chuỗi kiểu 'nan', 'NA', 'unknown') trong obs: {n_pseudo:,}"
                        + (" — xem cột n_gia_thieu trong schema_obs." if n_pseudo else "."))

        # ---------------- 3. Tính hợp lệ của counts ----------------
        # Tách nnz theo modality qua chỉ số cột (không tạo bản sao cột của X).
        vrows = []
        for mname, M in (("counts", ctx.counts), ("X", ctx.X)):
            is_gex = ctx.gex_mask[M.indices]
            for mod, sel, ncol in (("GEX", is_gex, n_gex), ("ADT", ~is_gex, n_adt)):
                data = M.data[sel]
                v = _validity(data)
                vrows.append({"ma_tran": mname, "modality": mod, "shape": f"({n}, {ncol})", "nnz": len(data),
                              "mat_do_khac_0_pct": 100 * (len(data) - v["n_so_0_tuong_minh"]) / (n * ncol),
                              **v, "min": float(data.min()) if len(data) else 0.0,
                              "max": float(data.max()) if len(data) else 0.0})
                del data
            del is_gex
        vtab = pd.DataFrame(vrows)
        res.add_table("tinh_hop_le_counts", vtab)
        for r in vtab[vtab.ma_tran == "counts"].itertuples():
            res.add_check(f"Counts {r.modality}: hữu hạn, không âm, nguyên (quy tắc i)",
                          r.n_khong_huu_han == 0 and r.n_am == 0 and r.n_khong_nguyen == 0,
                          f"{r.nnz:,} nnz; không hữu hạn={r.n_khong_huu_han}, âm={r.n_am}, không nguyên={r.n_khong_nguyen}")
            res.add_finding(f"Counts {r.modality}: {r.nnz:,} phần tử lưu, mật độ khác 0 {r.mat_do_khac_0_pct:.2f}% "
                            f"(tức {100 - r.mat_do_khac_0_pct:.2f}% là số 0 quan sát hợp lệ — quy tắc ii), "
                            f"{r.n_so_0_tuong_minh:,} số 0 tường minh, giá trị trong [{r.min:g}, {r.max:g}].")
        xr = vtab[vtab.ma_tran == "X"]
        res.add_check("X hữu hạn ở cả hai modality", (xr.n_khong_huu_han == 0).all(),
                      ", ".join(f"{r.modality}: {r.n_khong_huu_han}" for r in xr.itertuples()))

        # Cùng mẫu thưa giữa X và counts (điều kiện để so sánh trên nnz).
        Xa, Ca = ctx.X, ctx.counts
        for M in (Xa, Ca):
            if not M.has_sorted_indices:
                M.sort_indices()
        same_pattern = np.array_equal(Xa.indptr, Ca.indptr) and np.array_equal(Xa.indices, Ca.indices)
        res.add_check("X và counts có cùng mẫu thưa (cùng vị trí nnz)", same_pattern,
                      f"nnz X={Xa.nnz:,}, nnz counts={Ca.nnz:,}")

        # ---------------- 4. Định danh feature ----------------
        names = pd.Series(a.var_names.astype(str), index=range(nv))
        var = pd.DataFrame({"ten": names.values, "feature_types": ft.values,
                            "gene_id": a.var["gene_id"].astype(object).values})
        dup = var[var.ten.duplicated(keep=False)]
        drows = []
        for nm, g in dup.groupby("ten"):
            within = g.feature_types.duplicated().any()
            drows.append({"ten": nm, "so_lan": len(g), "feature_types": "+".join(sorted(g.feature_types)),
                          "phan_loai": "trong cùng modality" if within else "khác modality (GEX↔ADT)",
                          "gene_id_GEX": "; ".join(map(str, g.gene_id[g.feature_types == "GEX"])),
                          "gene_id_ADT": "; ".join(map(str, g.gene_id[g.feature_types == "ADT"]))})
        dtab = pd.DataFrame(drows, columns=["ten", "so_lan", "feature_types", "phan_loai", "gene_id_GEX", "gene_id_ADT"])
        res.add_table("ten_feature_trung", dtab)
        n_within = int((dtab.phan_loai == "trong cùng modality").sum())
        n_cross = len(dtab) - n_within
        key_unique = not var.duplicated(["feature_types", "ten"]).any()
        res.add_check("Khóa (feature_types, tên) duy nhất (quy tắc iv)", key_unique,
                      f"{len(dtab)} tên trùng: {n_cross} khác modality, {n_within} trong cùng modality")
        gid = var.gene_id[var.feature_types == "GEX"]
        res.add_check("gene_id GEX đầy đủ và duy nhất", gid.notna().all() and gid.is_unique,
                      f"{len(gid):,} gene; thiếu {int(gid.isna().sum())}, trùng {int(gid.duplicated().sum())}")
        adt_gid = var.gene_id[var.feature_types == "ADT"]
        shared_gid = int(adt_gid.dropna().isin(set(gid.dropna())).sum())
        res.add_finding(
            f"{len(dtab)} var_names trùng: {n_cross} là va chạm GEX↔ADT (ví dụ {', '.join(dtab.ten[:6])}), "
            f"{n_within} trùng trong cùng modality. Theo quy tắc (iv) đây là hai phép đo khác nhau (mRNA vs protein), "
            f"không cộng gộp; dùng khóa `modality:tên` (bảng ánh xạ `anh_xa_ten_feature`). "
            f"ADT: {int(adt_gid.isna().sum())}/{len(adt_gid)} protein không có gene_id, {shared_gid} protein có gene_id trùng gene GEX.")
        res.add_table("anh_xa_ten_feature", var.assign(khoa=var.feature_types + ":" + var.ten))

        # ---------------- 5. Nguồn gốc X ----------------
        scope = p["scope"]
        sm = ctx.scope_mask(scope)
        idx = np.flatnonzero(sm)
        ns = len(idx)
        sf_all = a.obs["GEX_size_factors"].to_numpy(dtype=np.float64)
        res.add_check("GEX_size_factors hữu hạn và > 0 (mọi tế bào)", bool(np.isfinite(sf_all).all() and (sf_all > 0).all()),
                      f"min={np.nanmin(sf_all):.4g}, max={np.nanmax(sf_all):.4g}, NaN={int(np.isnan(sf_all).sum())}")
        sf = sf_all[idx]

        # 5a. GEX: X == counts / s trên mọi nnz trong scope, duyệt theo khối.
        Cg = ctx.counts_gex
        nnz_scope = int(np.diff(Cg.indptr)[idx].sum())
        p_keep = min(1.0, p["n_plot_points"] / max(nnz_scope, 1))
        max_rel, n_bad, max_log_err, n_chk = 0.0, 0, 0.0, 0
        pts_pred, pts_x = [], []
        for s0 in range(0, ns, p["chunk_rows"]):
            ii = idx[s0:s0 + p["chunk_rows"]]
            Cc, Xc = Ca[ii], Xa[ii]  # cùng mẫu thưa (đã kiểm) ⇒ data thẳng hàng; lọc cột GEX
            gsel = ctx.gex_mask[Cc.indices]
            pred = Cc.data[gsel].astype(np.float64) / sf[s0:s0 + len(ii)][_row_of_nnz(Cc)[gsel]]
            x = Xc.data[gsel].astype(np.float64)
            max_rel = max(max_rel, float((np.abs(x - pred) / pred).max(initial=0)))
            n_bad += int((~np.isclose(x, pred, rtol=p["rtol"], atol=0)).sum())
            max_log_err = max(max_log_err, float(np.abs(x - np.log1p(pred)).max(initial=0)))
            n_chk += len(x)
            keep = rng.random(len(x)) < p_keep
            pts_pred.append(pred[keep]); pts_x.append(x[keep])
        pts_pred, pts_x = np.concatenate(pts_pred), np.concatenate(pts_x)
        x_max = float(vtab.query("ma_tran == 'X' and modality == 'GEX'")["max"].iloc[0])
        res.add_check(f"X_GEX = counts / GEX_size_factors trên mọi nnz ({scope})", same_pattern and n_bad == 0,
                      f"{n_chk:,} nnz; max sai số tương đối = {max_rel:.2e} (rtol {p['rtol']:g}); vượt rtol: {n_bad:,}")
        res.add_check("X_GEX KHÔNG phải log1p-normalized", x_max > 20 and max_log_err > 1,
                      f"max X_GEX = {x_max:.4g} > 20; max |X − log1p(C/s)| = {max_log_err:.4g}")
        # 5b. Size factor so với kích thước thư viện RNA.
        lib_all = np.asarray(Cg.sum(axis=1)).ravel()
        lib = lib_all[idx]
        okl = lib > 0
        r_ll = float(stats.pearsonr(np.log(sf[okl]), np.log(lib[okl]))[0])
        rho = float(stats.spearmanr(sf[okl], lib[okl])[0])
        ratio = sf[okl] / (lib[okl] / lib[okl].mean())
        res.add_finding(
            f"GEX_size_factors so với tổng counts RNA ({scope}, {ns:,} tế bào): Pearson log–log r = {r_ll:.3f}, Spearman ρ = {rho:.3f}; "
            f"tỷ số s_i / (N_i / mean N) có phân vị 1–50–99% = "
            f"{np.percentile(ratio, 1):.3g} / {np.percentile(ratio, 50):.3g} / {np.percentile(ratio, 99):.3g}. "
            + ("Tương quan thấp ⇒ size factor của nhà cung cấp KHÔNG tương đương chuẩn hóa theo tổng thư viện; "
               "X_GEX vì thế không so sánh được với normalize_total của proposal." if r_ll < 0.9 else
               "Size factor gần tỷ lệ với tổng thư viện."))
        res.add_finding(f"X_GEX khớp đúng C/s trên {n_chk:,} nnz (max sai số tương đối {max_rel:.1e}) và không log "
                        f"(max X = {x_max:.3g}). ⇒ X là counts chia size factor, chưa log1p, không z-score; "
                        "pipeline phải bắt đầu từ layers['counts'] (quy tắc vii).")

        # 5c. ADT: so với các biến đổi ứng viên (khối 134 cột, làm dày được).
        C = ctx.counts_adt[idx].toarray().astype(np.float64)
        X = ctx.X_adt[idx].toarray().astype(np.float64)
        L = np.log1p(C)
        g134 = np.exp(L.mean(axis=1, keepdims=True))
        nzm = C > 0
        G = np.where(nzm, C / np.expm1(np.where(nzm, X, 1.0)), np.nan)
        with np.errstate(invalid="ignore"):
            cv = np.nanstd(G, axis=1) / np.nanmean(G, axis=1)
            g_hat = np.nanmedian(G, axis=1)
        has_iso = "ADT_isotype_controls" in a.obsm
        cand = {
            "CLR theo tế bào\nlog1p − TB (proposal)": clr(C),
            "CLR theo protein\n(qua các tế bào)": L - L.mean(axis=0, keepdims=True),
            "log1p(x)": L,
            "arcsinh(x/5)": np.arcsinh(C / 5),
            "log1p(x/g), g = TB nhân\n134 ADT": np.log1p(C / g134),
        }
        iso_ok, iso_dev, iso_sum_diff = False, np.nan, np.nan
        if has_iso:
            I = np.asarray(a.obsm["ADT_isotype_controls"])[idx].astype(np.float64)
            iso_hat = g_hat[:, None] * np.expm1(I)
            iso_dev = float(np.nanmax(np.abs(iso_hat - np.round(iso_hat))))
            iso_c = np.round(iso_hat)
            iso_sum_diff = float(np.nanmax(np.abs(iso_c.sum(axis=1) - a.obs["ADT_iso_count"].to_numpy()[idx])))
            iso_ok = iso_dev < 1e-3 and iso_sum_diff == 0
            g140 = np.exp(np.log1p(np.hstack([C, iso_c])).mean(axis=1, keepdims=True))
            cand[f"log1p(x/g), g = TB nhân\n134 ADT + {I.shape[1]} isotype"] = np.log1p(C / g140)
        ctab = pd.DataFrame([(lbl.replace("\n", " "), *_corr_err(T, X)) for lbl, T in cand.items()],
                            columns=["ung_vien", "pearson_r", "max_sai_so_tuyet_doi", "rmse"])
        res.add_table("adt_x_so_voi_ung_vien", ctab)
        best = ctab.loc[ctab.max_sai_so_tuyet_doi.idxmin()]
        cv_med, cv_max = float(np.nanmedian(cv)), float(np.nanmax(cv))
        res.add_check("X_ADT có dạng log1p(C/g_i): ĝ_ij hằng trong mỗi tế bào", cv_max < 1e-5,
                      f"CV_i của ĝ: trung vị {cv_med:.1e}, max {cv_max:.1e} trên {ns:,} tế bào ({scope})")
        if has_iso:
            res.add_check("Count isotype khôi phục từ obsm là số nguyên và tổng = ADT_iso_count", iso_ok,
                          f"max |ĉ − round(ĉ)| = {iso_dev:.1e}; max |Σĉ − ADT_iso_count| = {iso_sum_diff:g}")
        clr_r = float(ctab.pearson_r.iloc[0])
        res.add_finding(
            f"X_ADT so với các ứng viên ({scope}, {ns:,} tế bào × {C.shape[1]} protein): khớp tốt nhất là "
            f"'{best.ung_vien}' (r = {best.pearson_r:.6f}, max sai số {best.max_sai_so_tuyet_doi:.2e}). "
            f"CLR theo tế bào của proposal chỉ đạt r = {clr_r:.3f} — X_ADT KHÔNG phải CLR chuẩn (min X_ADT = "
            f"{X.min():g} ≥ 0 và X=0 đúng tại C=0, trong khi CLR chuẩn cho giá trị âm tại C=0).")
        if has_iso:
            res.add_finding(
                f"Dạng hàm log1p(C/g_i) đúng đến độ chính xác float32 (CV_i của ĝ tối đa {cv_max:.1e}); count isotype khôi phục "
                f"lệch số nguyên tối đa {iso_dev:.1e} và có tổng khớp ADT_iso_count (lệch tối đa {iso_sum_diff:g}) ⇒ nhà cung cấp "
                "tính CLR kiểu trung bình nhân trên 140 kháng thể gồm cả isotype control. Proposal dùng CLR khác (trừ trung bình log "
                "trên 134 ADT), nên vẫn phải tính lại từ counts.")

        # 5d. Các cột QC của obs có khớp counts không (scope).
        o = a.obs.iloc[idx]
        nnz_g = np.diff(Cg.indptr)[idx]
        nnz_a = (C > 0).sum(axis=1)
        sum_a = C.sum(axis=1)
        mt = ctx.gex_names.str.upper().str.startswith("MT-")
        pmt = 100 * np.asarray(Cg[:, np.asarray(mt)].sum(axis=1)).ravel()[idx] / np.where(lib > 0, lib, 1)
        qrows = [
            ("GEX_n_genes_by_counts", "số gene > 0 trong 13.953 GEX", nnz_g, o["GEX_n_genes_by_counts"].to_numpy()),
            ("GEX_pct_counts_mt", f"100·Σ counts {int(mt.sum())} gene MT- / N_i", pmt, o["GEX_pct_counts_mt"].to_numpy()),
            ("ADT_total_counts", "Σ counts 134 ADT", sum_a, o["ADT_total_counts"].to_numpy()),
            ("ADT_total_counts", "Σ counts 134 ADT + ADT_iso_count", sum_a + o["ADT_iso_count"].to_numpy(),
             o["ADT_total_counts"].to_numpy()),
            ("ADT_n_antibodies_by_counts", "số ADT > 0 trong 134", nnz_a, o["ADT_n_antibodies_by_counts"].to_numpy()),
        ]
        if has_iso:
            qrows.append(("ADT_n_antibodies_by_counts", "số kháng thể > 0 trong 134 ADT + isotype",
                          nnz_a + (iso_c > 0).sum(axis=1), o["ADT_n_antibodies_by_counts"].to_numpy()))
        qtab = pd.DataFrame([{"cot_obs": c, "tinh_lai_tu_counts": d, "n_te_bao_lech": int((np.abs(v - w) > 1e-3).sum()),
                              "max_chenh_lech": float(np.abs(v - w).max()), "pearson_r": float(np.corrcoef(v, w)[0, 1])}
                             for c, d, v, w in qrows])
        res.add_table("cot_qc_obs_so_voi_counts", qtab)
        tot = qtab.iloc[3]
        res.add_check("ADT_total_counts = Σ 134 ADT + ADT_iso_count", tot.n_te_bao_lech == 0,
                      f"lệch ở {tot.n_te_bao_lech} / {ns:,} tế bào, max chênh {tot.max_chenh_lech:g}")
        res.add_finding("Cột QC của obs so với tính lại từ counts: " + "; ".join(
            f"`{r.cot_obs}` vs {r.tinh_lai_tu_counts}: lệch {r.n_te_bao_lech:,}/{ns:,} tế bào (max {r.max_chenh_lech:.3g})"
            for r in qtab.itertuples()) + ". Cột lệch cho thấy nhà cung cấp tính chúng trên tập feature trước khi lọc "
            "(hoặc có cả isotype) — không dùng thay cho thống kê tính lại từ counts.")

        # ---------------- Hình ----------------
        self._fig_dashboard(res, n)
        self._fig_gex(res, pts_pred, pts_x, n_chk, ns, scope, max_rel)
        self._fig_adt(res, cand, X, rng, ns, scope, ctab)
        self._fig_sf(res, lib[okl], sf[okl], a.obs["Site"].astype(str).to_numpy()[idx][okl], ns, scope, r_ll)
        self._fig_missing(res, obs_tab, n)
        return res

    # ---------------- figures ----------------
    @staticmethod
    def _fig_dashboard(res: EDAResult, n: int) -> None:
        chk = res.checks
        fig, ax = plt.subplots(figsize=(11, 0.36 * len(chk) + 1.2))
        for y, c in enumerate(chk):
            col = PASS_C if c.passed else FAIL_C
            ax.add_patch(plt.Rectangle((0, y - 0.4), 1.6, 0.8, color=col))
            ax.text(0.8, y, "ĐẠT" if c.passed else "KHÔNG ĐẠT", ha="center", va="center", color="white",
                    fontsize=8.5, fontweight="bold")
            ax.text(1.8, y, c.name, va="center", fontsize=9.5)
        ax.set_xlim(0, 12); ax.set_ylim(len(chk) - 0.5, -0.5); ax.axis("off")
        n_pass = sum(c.passed for c in chk)
        ax.set_title(f"Bảng tổng hợp kiểm chứng toàn vẹn: {n_pass}/{len(chk)} đạt (dữ liệu {n:,} tế bào)", loc="left")
        res.add_figure("a_bang_tong_hop_kiem_chung", fig,
                       f"Mỗi dòng là một kiểm tra tự động của bước này ({n_pass}/{len(chk)} đạt); ô xanh dương = ĐẠT, ô cam đỏ = "
                       "KHÔNG ĐẠT. Chi tiết số liệu từng dòng nằm trong bảng kiểm chứng của báo cáo. Nếu dữ liệu hợp lệ, "
                       "mọi dòng phải ĐẠT.")

    @staticmethod
    def _fig_gex(res, pred, x, n_chk, ns, scope, max_rel) -> None:
        fig, ax = plt.subplots(figsize=(6.2, 5.6))
        ax.scatter(pred, x, s=3, alpha=0.35, color=OKABE[0], rasterized=True, label=f"{len(x):,} nnz lấy mẫu")
        lo, hi = min(pred.min(), x.min()), max(pred.max(), x.max())
        ax.plot([lo, hi], [lo, hi], color=OKABE[5], lw=1.2, ls="--", label="y = x")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("counts / GEX_size_factors  (C_ij / s_i)")
        ax.set_ylabel("X_GEX (giá trị trong adata.X)")
        ax.set_title(f"X_GEX so với counts / size factor\n{ns:,} tế bào ({scope}); max sai số tương đối {max_rel:.1e}")
        ax.legend(loc="upper left", frameon=False); ax.grid(alpha=0.3, which="both", lw=0.4)
        res.add_figure("b_x_gex_vs_counts_chia_size_factor", fig,
                       f"Mỗi điểm là một phần tử khác 0 của khối GEX (lấy mẫu {len(x):,} trong {n_chk:,} nnz của {ns:,} tế bào "
                       f"phạm vi '{scope}'); trục hoành là C_ij/s_i, trục tung là X_ij, cả hai thang log. Nếu X đúng là counts chia "
                       "size factor (không log) thì mọi điểm nằm trên đường y = x (nét đứt); nếu X đã log1p, đám điểm sẽ cong "
                       "và nằm dưới đường chéo ở giá trị lớn.")

    @staticmethod
    def _fig_adt(res, cand, X, rng, ns, scope, ctab) -> None:
        m = X.size
        sel = rng.choice(m, size=min(20000, m), replace=False)
        xs = X.ravel()[sel]
        k = len(cand)
        ncol = 3
        nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.9 * nrow), squeeze=False)
        for ax, (lbl, T), row in zip(axes.ravel(), cand.items(), ctab.itertuples()):
            ts = T.ravel()[sel]
            ax.scatter(ts, xs, s=2, alpha=0.3, color=OKABE[0], rasterized=True)
            lo, hi = min(ts.min(), xs.min()), max(ts.max(), xs.max())
            ax.plot([lo, hi], [lo, hi], color=OKABE[5], lw=1, ls="--")
            ax.set_title(f"{lbl}\nr = {row.pearson_r:.4f}, max|Δ| = {row.max_sai_so_tuyet_doi:.2g}", fontsize=9.5)
            ax.set_xlabel("giá trị ứng viên T_ij", fontsize=9); ax.set_ylabel("X_ADT", fontsize=9)
            ax.grid(alpha=0.3, lw=0.4)
        for ax in axes.ravel()[k:]:
            ax.axis("off")
        fig.suptitle(f"X_ADT so với các biến đổi ứng viên — {ns:,} tế bào ({scope}) × {X.shape[1]} protein, "
                     f"{len(sel):,} phần tử lấy mẫu", y=1.0)
        fig.tight_layout()
        res.add_figure("c_x_adt_vs_ung_vien", fig,
                       f"Mỗi ô so X_ADT (trục tung) với một biến đổi ứng viên tính lại từ counts (trục hoành) trên {len(sel):,} phần "
                       f"tử lấy mẫu từ {ns:,} tế bào phạm vi '{scope}'; tiêu đề ghi hệ số Pearson r và sai số tuyệt đối lớn nhất "
                       "trên TOÀN BỘ phần tử phạm vi. Ứng viên đúng cho đám điểm nằm trên đường y = x (nét đứt), r ≈ 1, max|Δ| ≈ 0. "
                       "Các ứng viên chỉ tương quan (đám điểm thẳng nhưng lệch đường chéo hoặc tỏa rộng) không phải phép biến đổi đã dùng.")

    @staticmethod
    def _fig_sf(res, lib, sf, site, ns, scope, r) -> None:
        fig, ax = plt.subplots(figsize=(6.8, 5.6))
        for i, s in enumerate(sorted(set(site))):
            mk = site == s
            ax.scatter(lib[mk], sf[mk], s=2, alpha=0.3, color=OKABE[i % len(OKABE)], rasterized=True,
                       label=f"{s} (n={mk.sum():,})")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Tổng counts RNA của tế bào N_i (thang log)")
        ax.set_ylabel("GEX_size_factors s_i (thang log)")
        ax.set_title(f"Size factor so với tổng counts RNA\n{ns:,} tế bào ({scope}); Pearson log–log r = {r:.3f}")
        ax.legend(markerscale=5, frameon=False, fontsize=8.5, title="Site"); ax.grid(alpha=0.3, which="both", lw=0.4)
        res.add_figure("d_size_factor_vs_tong_counts_rna", fig,
                       f"Mỗi điểm là một tế bào ({ns:,} tế bào phạm vi '{scope}'), tô màu theo Site; trục hoành là tổng counts GEX, "
                       "trục tung là size factor của nhà cung cấp, cả hai thang log. Với chuẩn hóa theo tổng thư viện, các điểm "
                       "nằm trên một dải hẹp quanh đường thẳng độ dốc 1 (r gần 1); đám điểm tỏa rộng hoặc tách theo Site cho thấy "
                       "size factor được ước lượng theo cách khác (ví dụ theo cụm/batch) và không thay thế được normalize_total.")

    @staticmethod
    def _fig_missing(res, obs_tab, n) -> None:
        t = obs_tab.sort_values(["pct_thieu", "cot"], ascending=[True, False])
        fig, ax = plt.subplots(figsize=(8, 0.3 * len(t) + 1.2))
        key = t.cot.isin(["cell_type", "DonorID", "Site"])
        ax.barh(t.cot, t.pct_thieu, color=np.where(key, OKABE[5], OKABE[0]))
        for y, (v, c) in enumerate(zip(t.pct_thieu, t.n_thieu)):
            ax.text(v + 1, y, f"{v:.1f}% ({c:,})", va="center", fontsize=8)
        ax.set_xlim(0, 115); ax.set_xlabel("% tế bào có NaN")
        for lbl in ax.get_yticklabels():
            if lbl.get_text() in ("cell_type", "DonorID", "Site"):
                lbl.set_fontweight("bold"); lbl.set_color(OKABE[5])
        ax.set_title(f"Giá trị thiếu (NaN) theo cột obs — toàn bộ {n:,} tế bào, 9 donor")
        ax.grid(axis="x", alpha=0.3, lw=0.4)
        res.add_figure("e_gia_tri_thieu_theo_cot_obs", fig,
                       f"Mỗi thanh là tỷ lệ tế bào (trên toàn bộ {n:,} tế bào) có NaN ở một cột obs, kèm số tuyệt đối; cột khóa "
                       "cell_type/DonorID/Site tô cam đỏ và in đậm. Dữ liệu hợp lệ cho bài toán khi ba cột khóa bằng 0%. Cột có tỷ lệ "
                       "thiếu cao do thiết kế (ví dụ pseudotime chỉ xác định cho một số dòng tế bào) không phải lỗi, nhưng không được "
                       "dùng làm đặc trưng.")
