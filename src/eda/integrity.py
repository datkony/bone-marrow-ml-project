"""Bước EDA `integrity`: schema, giá trị thiếu, tính hợp lệ của counts, định danh feature và nguồn gốc `X`.

Lý thuyết: docs/eda/integrity.md."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .base import DONOR_ORDER, EDAContext, EDAResult, EDAStep, clr, register
from .plots import BLUE, OKABE, VERMIL, scatter, tag

PSEUDO_MISSING = {"", "nan", "NaN", "NA", "N/A", "None", "none", "null", "unknown", "Unknown"}
KEY_COLS = ["cell_type", "DonorID", "Site"]


def _validity(data: np.ndarray) -> dict:
    """Đếm lỗi trên các phần tử lưu trữ (nnz) của một ma trận thưa."""
    finite = np.isfinite(data)
    d = data if finite.all() else data[finite]
    return {"n_khong_huu_han": int((~finite).sum()), "n_am": int((d < 0).sum()),
            "n_khong_nguyen": int((d != np.round(d)).sum()), "n_so_0_tuong_minh": int((d == 0).sum())}


def _col_summary(df: pd.DataFrame) -> pd.DataFrame:
    """dtype, số giá trị phân biệt, NaN (pandas trên cả khung), giả-thiếu và ví dụ (theo cột)."""
    as_str = [df[c].dropna().astype(str) for c in df]
    return pd.DataFrame({
        "cot": df.columns, "dtype": df.dtypes.astype(str).to_numpy(), "n_unique": df.nunique().to_numpy(),
        "n_thieu": df.isna().sum().to_numpy(), "pct_thieu": 100 * df.isna().mean().to_numpy(),
        "n_gia_thieu": [int(s.isin(PSEUDO_MISSING).sum()) for s in as_str],
        "vi_du": ["; ".join(s.unique()[:3]) for s in as_str]})


def _corr_err(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    a, b = a.ravel(), b.ravel()
    return float(np.corrcoef(a, b)[0, 1]), float(np.abs(a - b).max()), float(np.sqrt(np.mean((a - b) ** 2)))


def _adt_candidates(C: np.ndarray, iso_c: np.ndarray) -> dict[str, np.ndarray]:
    """Các biến đổi ứng viên cho X_ADT, tính lại từ counts (khối dày n × 134)."""
    L = np.log1p(C)
    return {
        "CLR theo tế bào\nlog1p − TB (proposal)": clr(C),
        "CLR theo protein\n(qua các tế bào)": L - L.mean(axis=0, keepdims=True),
        "log1p(x)": L,
        "arcsinh(x/5)": np.arcsinh(C / 5),
        "log1p(x/g), g = TB nhân\n134 ADT": np.log1p(C / stats.gmean(1 + C, axis=1, keepdims=True)),
        f"log1p(x/g), g = TB nhân\n134 ADT + {iso_c.shape[1]} isotype":
            np.log1p(C / stats.gmean(1 + np.hstack([C, iso_c]), axis=1, keepdims=True)),
    }


@register
class IntegrityStep(EDAStep):
    name = "integrity"
    title = "Kiểm tra toàn vẹn và nguồn gốc dữ liệu"
    default_params = {
        "scope": "all",  # phạm vi tế bào cho phần nguồn gốc X (mục 5); mục 1–4 luôn kiểm toàn bộ
        "rtol": 1e-5,  # sai số tương đối cho phép khi so X với counts/size_factor (float32 ~1.2e-7)
        "n_plot_points": 20000,  # số điểm lấy mẫu cho hình scatter
        "chunk_rows": 10000,  # số hàng mỗi khối khi duyệt ma trận thưa
    }

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        rng = np.random.default_rng(ctx.seed)
        obs_tab = self._schema(ctx, res)
        self._missing(ctx, res, obs_tab)
        vtab, same_pattern = self._counts_validity(ctx, res)
        self._feature_ids(ctx, res)
        idx = np.flatnonzero(ctx.scope_mask(self.params["scope"]))
        gex = self._x_gex(ctx, res, idx, vtab, same_pattern, rng)
        sf = self._size_factor(ctx, res, idx)
        adt = self._x_adt(ctx, res, idx)
        self._fig_dashboard(res, ctx.adata.n_obs)
        self._fig_gex(res, *gex, len(idx))
        self._fig_adt(res, *adt, rng, len(idx))
        self._fig_sf(res, *sf, len(idx))
        self._fig_missing(res, obs_tab, ctx.adata.n_obs)
        self._interpret(res, obs_tab)
        return res

    # ---------------- Diễn giải ----------------
    @staticmethod
    def _interpret(res, obs_tab) -> None:
        """Ý nghĩa cho tiền xử lý (§4, §5.1), sinh từ các kiểm chứng/bảng đã tính."""
        def ok(*keys):  # mọi kiểm chứng có tên chứa một trong các khóa đều đạt
            return all(c.passed for c in res.checks if any(k in c.name for k in keys))

        res.add_interpretation(
            "Ba trường cell_type/DonorID/Site đủ ở mọi tế bào ⇒ không phải loại tế bào nào trước khi lọc lớp (§4) và chia donor (§6)."
            if ok("không thiếu") else "Có tế bào thiếu cell_type/DonorID/Site ⇒ phải xử lý trước khi lọc lớp (§4) và chia donor (§6).")
        res.add_interpretation(
            "Counts RNA và ADT là số nguyên không âm, hữu hạn ⇒ dùng trực tiếp làm đầu vào số đếm cho totalVI và điểm xuất phát nhánh PCA (§5.1)."
            if ok("hữu hạn, không âm, nguyên") else
            "layers['counts'] có giá trị không nguyên/âm/không hữu hạn ⇒ chưa thể dùng làm đầu vào số đếm cho totalVI (§5.1).")
        res.add_interpretation(
            "X_GEX chỉ là counts/size factor, chưa log ⇒ không dùng X; nhánh PCA phải bắt đầu từ layers['counts'] "
            "(normalize_total 10.000 + log1p, §5.1)." if ok("X_GEX") else
            "Chưa xác định được phép biến đổi của X_GEX ⇒ không dùng X, chỉ dùng layers['counts'] (§5.1, §9).")
        adt = res.tables["adt_x_so_voi_ung_vien"].iloc[0]  # dòng 0 = CLR theo tế bào của proposal
        res.add_interpretation(
            (f"X_ADT có chuẩn hóa riêng của nhà cung cấp, lệch CLR của proposal tới {adt.max_sai_so_tuyet_doi:.2g} "
             if ok("X_ADT", "isotype") else f"X_ADT lệch CLR của proposal tới {adt.max_sai_so_tuyet_doi:.2g} ")
            + "⇒ CLR phải tính lại từ counts ADT (§5.1)." if adt.max_sai_so_tuyet_doi > 1e-6 else
            "X_ADT trùng CLR của proposal ⇒ có thể đối chiếu, nhưng vẫn tính lại từ counts trong từng split (§5.1).")
        dup = res.tables["ten_feature_trung"]
        if len(dup):
            res.add_interpretation(f"{len(dup)} tên trùng giữa GEX và ADT là hai phép đo khác nhau ⇒ khi ghép 2.000 HVG + 134 ADT "
                                   "phải giữ khóa `modality:tên`, không cộng cột (§5.1).")
        nan_cols = obs_tab.cot[(obs_tab.n_thieu > 0) & ~obs_tab.cot.isin(KEY_COLS)].tolist()
        if nan_cols:
            res.add_interpretation(f"NaN chỉ nằm ở {', '.join(f'`{c}`' for c in nan_cols)} — không thuộc nhãn hay "
                                   "2.134 đặc trưng đầu vào (§5.1) ⇒ không cần xử lý thiếu cho mô hình.")

    # ---------------- 1. Schema ----------------
    def _schema(self, ctx, res) -> pd.DataFrame:
        a, n, nv = ctx.adata, ctx.adata.n_obs, ctx.adata.n_vars
        objs = [("X", a.X)] + [(f"layers['{k}']", v) for k, v in a.layers.items()] \
            + [(f"obsm['{k}']", v) for k, v in a.obsm.items()]
        rows = [(nm, str(v.shape), str(getattr(v, "dtype", "bảng")), type(v).__name__, int(getattr(v, "nnz", -1)))
                for nm, v in objs] + [("uns", ", ".join(a.uns), "", "dict", -1)]
        res.add_table("schema_tong_quan", pd.DataFrame(rows, columns=["doi_tuong", "shape", "dtype", "kieu", "nnz"]))
        obs_tab = _col_summary(a.obs)
        res.add_table("schema_obs", obs_tab)
        res.add_table("schema_var", _col_summary(a.var))
        ft = a.var["feature_types"].astype(str).value_counts()
        res.add_table("so_feature_theo_modality", ft.rename_axis("feature_types").reset_index(name="n"))
        n_gex, n_adt = int(ctx.gex_mask.sum()), int(ctx.adt_mask.sum())

        res.add_check("Shape X khớp layers['counts']", a.X.shape == a.layers["counts"].shape,
                      f"X {a.X.shape}, counts {a.layers['counts'].shape}")
        bad_obsm = [k for k, v in a.obsm.items() if v.shape[0] != n]
        res.add_check("Mọi obsm có đúng n_obs hàng", not bad_obsm, f"{len(a.obsm)} khóa obsm; lệch: {bad_obsm or 'không'}")
        res.add_check("feature_types chỉ gồm GEX/ADT và phủ mọi feature",
                      set(ft.index) <= {"GEX", "ADT"} and n_gex + n_adt == nv, f"GEX={n_gex:,}, ADT={n_adt:,}, tổng={nv:,}")
        res.add_check("obs_names duy nhất", a.obs_names.is_unique, f"{int(a.obs_names.duplicated().sum())} tên trùng")
        res.add_finding(f"{n:,} tế bào × {nv:,} feature (GEX {n_gex:,}, ADT {n_adt:,}); layers {list(a.layers)}; "
                        f"obsm {list(a.obsm)}.")
        return obs_tab

    # ---------------- 2. Giá trị thiếu ----------------
    def _missing(self, ctx, res, obs_tab) -> None:
        t = obs_tab.set_index("cot")
        key_miss = {c: int(t.loc[c, "n_thieu"] + t.loc[c, "n_gia_thieu"]) for c in KEY_COLS}
        res.add_check("cell_type, DonorID, Site không thiếu (NaN hoặc giả-thiếu)", sum(key_miss.values()) == 0,
                      ", ".join(f"{c}={v}" for c, v in key_miss.items()))
        donors, expected = set(ctx.donor.unique()), set(DONOR_ORDER)
        res.add_check("Tập DonorID khớp 9 donor (configs/splits.yaml)", donors == expected,
                      f"thiếu {sorted(expected - donors) or 'không'}; thừa {sorted(donors - expected) or 'không'}")
        miss = obs_tab[obs_tab.n_thieu > 0]
        res.add_finding("Cột obs có NaN: " + ("; ".join(f"`{r.cot}` {r.pct_thieu:.1f}%" for r in miss.itertuples())
                                              or "không có") + f"; giả-thiếu: {int(obs_tab.n_gia_thieu.sum()):,} giá trị.")

    # ---------------- 3. Tính hợp lệ của counts ----------------
    def _counts_validity(self, ctx, res) -> tuple[pd.DataFrame, bool]:
        n = ctx.adata.n_obs
        rows = []
        for mname, M in (("counts", ctx.counts), ("X", ctx.X)):
            is_gex = ctx.gex_mask[M.indices]  # tách nnz theo modality qua chỉ số cột, không sao chép cột
            for mod, sel, ncol in (("GEX", is_gex, ctx.gex_mask.sum()), ("ADT", ~is_gex, ctx.adt_mask.sum())):
                data = M.data[sel]
                v = _validity(data)
                rows.append({"ma_tran": mname, "modality": mod, "nnz": len(data),
                             "mat_do_khac_0_pct": 100 * (len(data) - v["n_so_0_tuong_minh"]) / (n * ncol), **v,
                             "min": float(data.min()) if len(data) else 0.0, "max": float(data.max()) if len(data) else 0.0})
        vtab = pd.DataFrame(rows)
        res.add_table("tinh_hop_le_counts", vtab)
        for r in vtab[vtab.ma_tran == "counts"].itertuples():
            res.add_check(f"Counts {r.modality}: hữu hạn, không âm, nguyên",
                          r.n_khong_huu_han == r.n_am == r.n_khong_nguyen == 0,
                          f"{r.nnz:,} nnz; không hữu hạn={r.n_khong_huu_han}, âm={r.n_am}, không nguyên={r.n_khong_nguyen}")
            res.add_check(f"Counts {r.modality}: không lưu số 0 tường minh", r.n_so_0_tuong_minh == 0,
                          f"{r.n_so_0_tuong_minh:,} số 0 tường minh; nếu >0 thì số feature phát hiện đếm từ nnz bị sai")
            res.add_finding(f"Counts {r.modality}: mật độ khác 0 {r.mat_do_khac_0_pct:.2f}%, giá trị trong "
                            f"[{r.min:g}, {r.max:g}]; số 0 còn lại là quan sát hợp lệ.")
        xr = vtab[vtab.ma_tran == "X"]
        res.add_check("X hữu hạn ở cả hai modality", (xr.n_khong_huu_han == 0).all(),
                      ", ".join(f"{r.modality}: {r.n_khong_huu_han}" for r in xr.itertuples()))
        Xa, Ca = ctx.X, ctx.counts
        Xa.sort_indices(); Ca.sort_indices()
        same = np.array_equal(Xa.indptr, Ca.indptr) and np.array_equal(Xa.indices, Ca.indices)
        res.add_check("X và counts có cùng mẫu thưa (cùng vị trí nnz)", same, f"nnz X={Xa.nnz:,}, nnz counts={Ca.nnz:,}")
        return vtab, same

    # ---------------- 4. Định danh feature ----------------
    def _feature_ids(self, ctx, res) -> None:
        a = ctx.adata
        var = pd.DataFrame({"ten": a.var_names.astype(str), "feature_types": a.var["feature_types"].astype(str).to_numpy(),
                            "gene_id": a.var["gene_id"].astype(object).to_numpy()})
        dup = var[var.ten.duplicated(keep=False)].groupby("ten")
        dtab = pd.DataFrame({
            "so_lan": dup.size(), "feature_types": dup.feature_types.agg(lambda s: "+".join(sorted(s))),
            "phan_loai": dup.feature_types.agg(lambda s: "trong cùng modality" if s.duplicated().any() else "khác modality (GEX↔ADT)"),
        }).reset_index()
        res.add_table("ten_feature_trung", dtab)
        n_within = int((dtab.phan_loai == "trong cùng modality").sum())
        res.add_check("Khóa (feature_types, tên) duy nhất", not var.duplicated(["feature_types", "ten"]).any(),
                      f"{len(dtab)} tên trùng: {len(dtab) - n_within} khác modality, {n_within} trong cùng modality")
        gid = var.gene_id[var.feature_types == "GEX"]
        res.add_check("gene_id GEX đầy đủ và duy nhất", gid.notna().all() and gid.is_unique,
                      f"{len(gid):,} gene; thiếu {int(gid.isna().sum())}, trùng {int(gid.duplicated().sum())}")
        res.add_finding(f"{len(dtab)} var_names trùng ({len(dtab) - n_within} va chạm GEX↔ADT, ví dụ "
                        f"{', '.join(dtab.ten[:4])}): hai phép đo khác nhau, dùng khóa `modality:tên` (bảng `anh_xa_ten_feature`).")
        res.add_table("anh_xa_ten_feature", var.assign(khoa=var.feature_types + ":" + var.ten))

    # ---------------- 5a. Nguồn gốc X_GEX ----------------
    def _x_gex(self, ctx, res, idx, vtab, same_pattern, rng):
        p, scope = self.params, self.params["scope"]
        sf = ctx.obs["GEX_size_factors"].to_numpy(np.float64)[idx]
        Xa, Ca = ctx.X, ctx.counts
        p_keep = min(1.0, p["n_plot_points"] / max(int(np.diff(ctx.counts_gex.indptr)[idx].sum()), 1))
        max_rel, n_bad, max_log_err, n_chk, pts = 0.0, 0, 0.0, 0, []
        for s0 in range(0, len(idx), p["chunk_rows"]):
            ii = idx[s0:s0 + p["chunk_rows"]]
            Cc, Xc = Ca[ii], Xa[ii]  # cùng mẫu thưa (đã kiểm) ⇒ data thẳng hàng; lọc cột GEX
            g = ctx.gex_mask[Cc.indices]
            pred = Cc.data[g].astype(np.float64) / sf[s0:s0 + len(ii)][Cc.tocoo().row[g]]
            x = Xc.data[g].astype(np.float64)
            max_rel = max(max_rel, float((np.abs(x - pred) / pred).max(initial=0)))
            n_bad += int((~np.isclose(x, pred, rtol=p["rtol"], atol=0)).sum())
            max_log_err = max(max_log_err, float(np.abs(x - np.log1p(pred)).max(initial=0)))
            n_chk += len(x)
            keep = rng.random(len(x)) < p_keep
            pts.append((pred[keep], x[keep]))
        x_max = float(vtab.query("ma_tran == 'X' and modality == 'GEX'")["max"].iloc[0])
        is_cs, not_log = same_pattern and n_bad == 0, x_max > 20 and max_log_err > 1
        res.add_check(f"X_GEX = counts / GEX_size_factors trên mọi nnz ({scope})", is_cs,
                      f"{n_chk:,} nnz; max sai số tương đối = {max_rel:.2e} (rtol {p['rtol']:g}); vượt rtol: {n_bad:,}")
        res.add_check("X_GEX KHÔNG phải log1p-normalized", not_log,
                      f"max X_GEX = {x_max:.4g} (> 20?); max |X − log1p(C/s)| = {max_log_err:.4g}")
        res.add_finding("⇒ X_GEX = C/s (chưa log, chưa z-score); pipeline phải bắt đầu từ layers['counts']."
                        if is_cs and not_log else
                        f"X_GEX KHÔNG khớp giả thuyết C/s chưa log ({n_bad:,} nnz vượt rtol, max X {x_max:.3g}); xem bảng kiểm chứng.")
        return np.concatenate([a for a, _ in pts]), np.concatenate([b for _, b in pts]), n_chk, max_rel

    # ---------------- 5b. Size factor ----------------
    def _size_factor(self, ctx, res, idx):
        sf_all = ctx.obs["GEX_size_factors"].to_numpy(np.float64)
        res.add_check("GEX_size_factors hữu hạn và > 0 (mọi tế bào)", bool(np.isfinite(sf_all).all() and (sf_all > 0).all()),
                      f"min={np.nanmin(sf_all):.4g}, max={np.nanmax(sf_all):.4g}, NaN={int(np.isnan(sf_all).sum())}")
        sf, lib = sf_all[idx], np.asarray(ctx.counts_gex.sum(axis=1)).ravel()[idx]
        ok = lib > 0
        sf, lib = sf[ok], lib[ok]
        r_ll = float(stats.pearsonr(np.log(sf), np.log(lib))[0])
        q = np.percentile(sf / (lib / lib.mean()), [1, 50, 99])
        res.add_finding(f"Size factor vs tổng counts RNA ({self.params['scope']}): Pearson log–log r = {r_ll:.3f}; tỷ số "
                        f"s_i/(N_i/mean N) phân vị 1–50–99% = {q[0]:.3g}/{q[1]:.3g}/{q[2]:.3g}. "
                        + ("Size factor KHÔNG tương đương chuẩn hóa theo tổng thư viện." if r_ll < 0.9
                           else "Size factor gần tỷ lệ với tổng thư viện."))
        return lib, sf, ctx.obs["Site"].astype(str).to_numpy()[idx][ok], r_ll

    # ---------------- 5c. Nguồn gốc X_ADT ----------------
    def _x_adt(self, ctx, res, idx):
        scope = self.params["scope"]
        C = ctx.counts_adt[idx].toarray().astype(np.float64)
        X = ctx.X_adt[idx].toarray().astype(np.float64)
        nz = C > 0
        G = np.where(nz, C / np.expm1(np.where(nz, X, 1.0)), np.nan)  # ĝ_ij = C/(e^X − 1)
        with np.errstate(invalid="ignore"):
            cv_max = float(np.nanmax(np.nanstd(G, axis=1) / np.nanmean(G, axis=1)))
        iso_hat = np.nanmedian(G, axis=1)[:, None] * np.expm1(np.asarray(ctx.adata.obsm["ADT_isotype_controls"])[idx])
        iso_c = np.round(iso_hat)
        iso_dev = float(np.nanmax(np.abs(iso_hat - iso_c)))
        iso_sum_diff = float(np.nanmax(np.abs(iso_c.sum(axis=1) - ctx.obs["ADT_iso_count"].to_numpy()[idx])))
        form_ok, iso_ok = cv_max < 1e-5, iso_dev < 1e-3 and iso_sum_diff == 0
        cand = _adt_candidates(C, iso_c)
        ctab = pd.DataFrame([(k.replace("\n", " "), *_corr_err(T, X)) for k, T in cand.items()],
                            columns=["ung_vien", "pearson_r", "max_sai_so_tuyet_doi", "rmse"])
        res.add_table("adt_x_so_voi_ung_vien", ctab)
        res.add_check("X_ADT có dạng log1p(C/g_i): ĝ_ij hằng trong mỗi tế bào", form_ok,
                      f"max CV_i của ĝ = {cv_max:.1e} trên {len(idx):,} tế bào ({scope})")
        res.add_check("Count isotype khôi phục từ obsm là số nguyên và tổng = ADT_iso_count", iso_ok,
                      f"max |ĉ − round(ĉ)| = {iso_dev:.1e}; max |Σĉ − ADT_iso_count| = {iso_sum_diff:g}")
        best, prop = ctab.loc[ctab.max_sai_so_tuyet_doi.idxmin()], ctab.iloc[0]
        res.add_finding(f"X_ADT khớp tốt nhất '{best.ung_vien}' (max sai số {best.max_sai_so_tuyet_doi:.1e}); CLR của "
                        f"proposal: r = {prop.pearson_r:.3f}, max sai số {prop.max_sai_so_tuyet_doi:.2g}; min X_ADT = {X.min():g}.")
        res.add_finding("⇒ X_ADT = log1p(C/g_i), g_i = trung bình nhân trên 134 ADT + isotype — khác CLR của proposal, "
                        "nên phải tính lại từ counts." if form_ok and iso_ok else
                        "Dạng log1p(C/g_i) có isotype KHÔNG được xác nhận (xem hai kiểm chứng X_ADT).")
        return cand, X, ctab

    # ---------------- Hình ----------------
    @staticmethod
    def _fig_dashboard(res: EDAResult, n: int) -> None:
        chk = res.checks
        fig, ax = plt.subplots(figsize=(11, 0.36 * len(chk) + 1.2))
        for y, c in enumerate(chk):
            ax.add_patch(plt.Rectangle((0, y - 0.4), 1.6, 0.8, color=BLUE if c.passed else VERMIL))
            ax.text(0.8, y, "ĐẠT" if c.passed else "KHÔNG ĐẠT", ha="center", va="center", color="white",
                    fontsize=8.5, fontweight="bold")
            ax.text(1.8, y, c.name, va="center", fontsize=9.5)
        ax.set_xlim(0, 12); ax.set_ylim(len(chk) - 0.5, -0.5); ax.axis("off")
        n_pass = sum(c.passed for c in chk)
        ax.set_title(f"Kiểm chứng toàn vẹn: {n_pass}/{len(chk)} đạt ({tag(n)})", loc="left")
        res.add_figure("a_bang_tong_hop_kiem_chung", fig,
                       f"Kết quả {n_pass}/{len(chk)} kiểm chứng tự động, {tag(n)}.")

    def _fig_gex(self, res, pred, x, n_chk, max_rel, ns) -> None:
        fig, ax = plt.subplots(figsize=(6.2, 5.6))
        scatter(ax, pred, x, s=3, alpha=0.35, label=f"{len(x):,} nnz lấy mẫu")
        lo, hi = min(pred.min(), x.min()), max(pred.max(), x.max())
        ax.plot([lo, hi], [lo, hi], color=VERMIL, lw=1.2, ls="--", label="y = x")
        ax.set(xscale="log", yscale="log", xlabel="C_ij / s_i (counts / GEX_size_factors)", ylabel="X_GEX",
               title=f"X_GEX so với counts / size factor\n{tag(ns, self.params['scope'])}; max sai số tương đối {max_rel:.1e}")
        ax.legend(loc="upper left", frameon=False); ax.grid(alpha=0.3, which="both", lw=0.4)
        res.add_figure("b_x_gex_vs_counts_chia_size_factor", fig,
                       f"X_GEX vs C/s trên {len(x):,}/{n_chk:,} nnz lấy mẫu, {tag(ns, self.params['scope'])}.")

    def _fig_adt(self, res, cand, X, ctab, rng, ns) -> None:
        sel = rng.choice(X.size, size=min(20000, X.size), replace=False)
        xs, ncol = X.ravel()[sel], 3
        nrow = int(np.ceil(len(cand) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.9 * nrow), squeeze=False)
        for ax, (lbl, T), row in zip(axes.ravel(), cand.items(), ctab.itertuples()):
            ts = T.ravel()[sel]
            scatter(ax, ts, xs)
            lo, hi = min(ts.min(), xs.min()), max(ts.max(), xs.max())
            ax.plot([lo, hi], [lo, hi], color=VERMIL, lw=1, ls="--")
            ax.set_title(f"{lbl}\nr = {row.pearson_r:.4f}, max|Δ| = {row.max_sai_so_tuyet_doi:.2g}", fontsize=9.5)
            ax.set_xlabel("ứng viên T_ij", fontsize=9); ax.set_ylabel("X_ADT", fontsize=9); ax.grid(alpha=0.3, lw=0.4)
        for ax in axes.ravel()[len(cand):]:
            ax.axis("off")
        fig.suptitle(f"X_ADT so với các biến đổi ứng viên — {tag(ns, self.params['scope'])}, {len(sel):,} phần tử lấy mẫu", y=1.0)
        fig.tight_layout()
        res.add_figure("c_x_adt_vs_ung_vien", fig,
                       f"X_ADT vs {len(cand)} biến đổi ứng viên, {len(sel):,} phần tử lấy mẫu, {tag(ns, self.params['scope'])}.")

    def _fig_sf(self, res, lib, sf, site, r, ns) -> None:
        fig, ax = plt.subplots(figsize=(6.8, 5.6))
        for i, s in enumerate(sorted(set(site))):
            mk = site == s
            scatter(ax, lib[mk], sf[mk], color=OKABE[i], label=f"{s} (n={mk.sum():,})")
        ax.set(xscale="log", yscale="log", xlabel="Tổng counts RNA N_i", ylabel="GEX_size_factors s_i",
               title=f"Size factor so với tổng counts RNA\n{tag(ns, self.params['scope'])}; Pearson log–log r = {r:.3f}")
        ax.legend(markerscale=5, frameon=False, fontsize=8.5, title="Site"); ax.grid(alpha=0.3, which="both", lw=0.4)
        res.add_figure("d_size_factor_vs_tong_counts_rna", fig,
                       f"GEX_size_factors vs tổng counts RNA theo Site, {tag(ns, self.params['scope'])}.")

    @staticmethod
    def _fig_missing(res, obs_tab, n) -> None:
        t = obs_tab.sort_values(["pct_thieu", "cot"], ascending=[True, False])
        key = t.cot.isin(KEY_COLS).to_numpy()
        fig, ax = plt.subplots(figsize=(8, 0.3 * len(t) + 1.2))
        ax.barh(t.cot, t.pct_thieu, color=np.where(key, VERMIL, BLUE))
        for y, (v, c) in enumerate(zip(t.pct_thieu, t.n_thieu)):
            ax.text(v + 1, y, f"{v:.1f}% ({c:,})", va="center", fontsize=8)
        for lbl in ax.get_yticklabels():
            if lbl.get_text() in KEY_COLS:
                lbl.set_fontweight("bold"); lbl.set_color(VERMIL)
        ax.set(xlim=(0, 115), xlabel="% tế bào có NaN", title=f"Giá trị thiếu theo cột obs — {tag(n)}, 9 donor")
        ax.grid(axis="x", alpha=0.3, lw=0.4)
        res.add_figure("e_gia_tri_thieu_theo_cot_obs", fig,
                       f"% NaN theo cột obs, {tag(n)}.")
