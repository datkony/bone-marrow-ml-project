"""Bước EDA `audit`: Bảng 2a donor–site–class cho cả 9 donor và data dictionary của AnnData
(Proposal_do_an_hoc_may_ban_cuoi_cung.md §4, §6 Bảng 2a, §8.4 GĐ0–GĐ1).

Lý thuyết: docs/eda/audit.md."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import DONOR_ORDER, DONOR_SPLIT, SPLIT_VI, TEST_DONOR, TRAIN_DONORS, VAL_DONOR, EDAContext, EDAResult, EDAStep, register

PENDING = "Chờ audit"  # trạng thái chưa hoàn thành của §6 Bảng 2a; không được còn trong đầu ra
NO = "Không"
DONOR_FIELDS = ["DonorNumber", "VendorLot", "DonorAge", "DonorBMI", "DonorBloodType", "DonorRace", "Ethnicity",
                "DonorGender", "QCMeds", "DonorSmoker"]
_DONOR_INFO = (NO + " — hằng trong mỗi donor, tương đương định danh donor (§4)")
_QC = (NO + " — chỉ số QC của nhà cung cấp, không thuộc 2.134 đặc trưng (§5.1)")
_PROVIDER = (NO + " — nhà cung cấp tính trên mọi tế bào gồm donor validation/test (rò rỉ, §6)")

# (nhóm, trường) -> (ý nghĩa, có dùng làm predictor không). Trường mới không có ở đây -> "Chờ audit" -> check KHÔNG ĐẠT.
MEANING = {
    ("X", "X"): ("Ma trận do nhà cung cấp xử lý: GEX = counts / GEX_size_factors (chưa log), ADT = log1p(counts / "
                 "trung bình nhân 134 ADT + 6 isotype) — đã kiểm chứng ở bước integrity", NO + " — tính lại từ counts (§5.1)"),
    ("layers", "counts"): ("UMI counts thô, cả GEX và ADT (số nguyên ≥ 0)",
                           "Có — nguồn duy nhất của 2.000 HVG + 134 ADT sau tiền xử lý fit trên train (§5.1); counts cho totalVI"),
    ("obsm", "GEX_X_pca"): ("PCA RNA của nhà cung cấp (50 chiều)", _PROVIDER),
    ("obsm", "GEX_X_umap"): ("UMAP RNA của nhà cung cấp (2 chiều)", _PROVIDER),
    ("obsm", "ADT_X_pca"): ("PCA ADT của nhà cung cấp (50 chiều)", _PROVIDER),
    ("obsm", "ADT_X_umap"): ("UMAP ADT của nhà cung cấp (2 chiều)", _PROVIDER),
    ("obsm", "ADT_isotype_controls"): ("Giá trị 6 kháng thể isotype đối chứng nền, cùng chuẩn hóa với X_ADT "
                                       "(integrity khôi phục counts nguyên từ đây)", NO + " — không thuộc 134 ADT (§4)"),
    ("var", "feature_types"): ("Modality của feature: GEX (RNA) / ADT (protein)", NO + " — dùng để tách modality"),
    ("var", "gene_id"): ("Mã Ensembl của gene GEX; ADT trùng tên gene mang cùng mã, ADT còn lại NaN", NO + " — định danh feature"),
    ("uns", "dataset_id"): ("Mã bộ dữ liệu Open Problems", NO + " — metadata"),
    ("uns", "genome"): ("Bộ gen tham chiếu", NO + " — metadata"),
    ("uns", "organism"): ("Loài", NO + " — metadata"),
    ("obs", "cell_type"): ("Nhãn loại tế bào (45 lớp) của nhà cung cấp", NO + " — biến đích (§4)"),
    ("obs", "DonorID"): ("Mã người hiến (9 donor); khóa chia donor-held-out", NO + " — lối tắt nhận dạng donor (§4); dùng chia nhóm (§6)"),
    ("obs", "Site"): ("Địa điểm thu mẫu/giải trình tự (4 site)", NO + " — nguy cơ confounding (§4); dùng thống kê dịch chuyển"),
    ("obs", "batch"): ("Lô = site × donor (vd s1d1)", NO + " — mã hóa Site + donor (§4)"),
    ("obs", "Samplename"): ("Tên mẫu site_donor_cite, 1–1 với batch", NO + " — mã hóa Site + donor (§4)"),
    ("obs", "DonorNumber"): ("Số thứ tự donor của nhà cung cấp (donor1–donor9), 1–1 với DonorID", _DONOR_INFO),
    ("obs", "Modality"): ("Công nghệ đo (chỉ 'cite')", NO + " — hằng"),
    ("obs", "VendorLot"): ("Lô mẫu tủy của nhà cung cấp", _DONOR_INFO),
    ("obs", "DonorAge"): ("Tuổi người hiến", _DONOR_INFO),
    ("obs", "DonorBMI"): ("BMI người hiến", _DONOR_INFO),
    ("obs", "DonorBloodType"): ("Nhóm máu người hiến", _DONOR_INFO),
    ("obs", "DonorRace"): ("Chủng tộc người hiến", _DONOR_INFO),
    ("obs", "Ethnicity"): ("Dân tộc (Hispanic/Latino hay không)", _DONOR_INFO),
    ("obs", "DonorGender"): ("Giới tính người hiến", _DONOR_INFO),
    ("obs", "QCMeds"): ("Cờ thuốc dùng của người hiến (theo nhà cung cấp)", _DONOR_INFO),
    ("obs", "DonorSmoker"): ("Hút thuốc hay không", _DONOR_INFO),
    ("obs", "is_train"): ("Phân chia train / iid_holdout / test của cuộc thi NeurIPS 2021",
                          NO + " — nhóm dùng chia donor của configs/splits.yaml (§6)"),
    ("obs", "GEX_n_genes_by_counts"): ("Số gene có count > 0 trong tế bào", _QC),
    ("obs", "GEX_pct_counts_mt"): ("% counts thuộc gene ty thể", _QC),
    ("obs", "GEX_size_factors"): ("Size factor RNA của nhà cung cấp; X_GEX = counts / size factor", _QC),
    ("obs", "GEX_phase"): ("Pha chu kỳ tế bào (G1/S/G2M) do nhà cung cấp gán", _QC),
    ("obs", "ADT_n_antibodies_by_counts"): ("Số protein có count > 0 trong tế bào", _QC),
    ("obs", "ADT_total_counts"): ("Tổng counts ADT của tế bào", _QC),
    ("obs", "ADT_iso_count"): ("Tổng counts 6 isotype của tế bào", _QC),
    ("obs", "GEX_pseudotime_order"): ("Thứ tự pseudotime (RNA) của nhà cung cấp, chỉ có ở một phần tế bào", _PROVIDER + "; thiếu ~85%"),
    ("obs", "ADT_pseudotime_order"): ("Thứ tự pseudotime (ADT) của nhà cung cấp, chỉ có ở một phần tế bào", _PROVIDER + "; thiếu ~85%"),
}


def mix(s: pd.Series, total: bool = True) -> str:
    """'a (n); b (m)' theo số lượng giảm dần."""
    vc = s.value_counts()
    vc = vc[vc > 0]
    return "; ".join(f"{k} ({v:,})" for k, v in vc.items()) if total else "; ".join(sorted(vc.index))


def value_range(s: pd.Series) -> str:
    """Khoảng [min, max] cho số; số giá trị + ví dụ cho phân loại; kèm số NaN."""
    nan = f"; NaN {int(s.isna().sum()):,}" if s.isna().any() else ""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 12:
        return f"[{s.min():.4g}, {s.max():.4g}]{nan}"
    u = s.dropna().astype(str).unique()
    return f"{len(u)} giá trị: " + "; ".join(sorted(u)[:6]) + ("; …" if len(u) > 6 else "") + nan


def matrix_range(m) -> str:
    """[min, max] (và nnz nếu thưa) của một ma trận/khung trong X, layers, obsm."""
    v = m.to_numpy() if isinstance(m, pd.DataFrame) else m
    nnz = f"; nnz {v.nnz:,} ({100 * v.nnz / np.prod(v.shape):.1f}%)" if hasattr(v, "nnz") else ""
    return f"[{v.min():.4g}, {v.max():.4g}]{nnz}"


def tvd(p: pd.Series, q: pd.Series) -> float:
    """Total variation distance giữa hai vector tỷ lệ lớp (§6): ½ Σ|p − q|."""
    return 0.5 * float((p / p.sum() - q / q.sum()).abs().sum())


@register
class AuditStep(EDAStep):
    name = "audit"
    title = "Audit donor–site–class (Bảng 2a) và data dictionary"
    default_params = {"n_top": 5, "old_rule_min_donors": 7}  # số lớp chính hiển thị; quy tắc cũ ≥7/9 donor của §4 Bảng 1 (đối chiếu)

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        t2a = self._table_2a(ctx)
        dd = self._dictionary(ctx)
        res.add_table("bang_2a_donor_site_class", t2a)
        res.add_table("data_dictionary", dd)
        self._checks(ctx, res, t2a, dd)
        self._findings(res, t2a)
        return res

    def _table_2a(self, ctx: EDAContext) -> pd.DataFrame:
        obs = ctx.obs.assign(DonorID=ctx.donor)
        ct = pd.crosstab(obs.cell_type.astype(str), obs.DonorID).reindex(columns=list(DONOR_ORDER), fill_value=0)
        old_scope = (ct > 0).sum(1) >= self.params["old_rule_min_donors"]
        train = ct[list(TRAIN_DONORS)]
        rows = []
        for d in DONOR_ORDER:
            g, c = obs[obs.DonorID == d], ct[d]
            ref = train.drop(columns=d, errors="ignore").sum(1)  # donor train: so với 6 donor train còn lại
            pct = (100 * c / c.sum()).sort_values(ascending=False)
            rows.append({
                "DonorID": d, "vai_tro": SPLIT_VI[DONOR_SPLIT[d]], "Site": mix(g.Site.astype(str), total=False),
                "n_site": int(g.Site.nunique()), "so_te_bao_theo_site": mix(g.Site.astype(str)),
                "batch": mix(g.batch.astype(str), total=False), "DonorNumber": mix(g.DonorNumber.astype(str), total=False),
                "so_te_bao": int(c.sum()), "pct_te_bao": 100 * c.sum() / ct.values.sum(),
                "so_lop_quan_sat": int((c > 0).sum()),
                "so_te_bao_pham_vi_cu": int(c[old_scope].sum()),  # 33 lớp quy tắc cũ — giải thích số liệu cũ 68.539/6.767/10.481 của §6 Bảng 2
                "lop_chinh_pct": "; ".join(f"{k} {v:.1f}%" for k, v in pct.head(self.params["n_top"]).items()),
                "tvd_so_voi_train": tvd(c, ref),
                "so_lop_train_vang": int(((ref > 0) & (c == 0)).sum()),
                "lop_train_vang": "; ".join(ct.index[(ref > 0) & (c == 0)]),
                "lop_khong_co_o_train": "; ".join(ct.index[(ref == 0) & (c > 0)]),
                "is_train_nha_cung_cap": mix(g.is_train.astype(str)),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def _dictionary(ctx: EDAContext) -> pd.DataFrame:
        a = ctx.adata
        fields = [("X", "X", f"{type(a.X).__name__} {a.X.dtype} {a.X.shape}", matrix_range(a.X))]
        # anndata 0.13 tạo thêm khóa None trong a.layers (bản sao của X, không có trong tệp h5ad:
        # h5py chỉ thấy 'layers/counts'); bỏ qua để dictionary phản ánh đúng trường của dữ liệu gốc.
        fields += [("layers", str(k), f"{type(v).__name__} {v.dtype} {v.shape}", matrix_range(v))
                   for k, v in a.layers.items() if k is not None]
        fields += [("obsm", k, f"{type(v).__name__} {v.shape}", matrix_range(v)) for k, v in a.obsm.items()]
        fields += [("uns", k, type(v).__name__, str(v)) for k, v in a.uns.items()]
        fields += [(grp, c, str(df[c].dtype), value_range(df[c])) for grp, df in (("obs", a.obs), ("var", a.var)) for c in df]
        return pd.DataFrame([{"nhom": g, "truong": f, "kieu": k, "khoang_vi_du": r,
                              "y_nghia": MEANING.get((g, f), (PENDING, PENDING))[0],
                              "predictor": MEANING.get((g, f), (PENDING, PENDING))[1]} for g, f, k, r in fields])

    @staticmethod
    def _checks(ctx: EDAContext, res: EDAResult, t2a: pd.DataFrame, dd: pd.DataFrame) -> None:
        roles = {"train": set(TRAIN_DONORS), "validation": {VAL_DONOR}, "test": {TEST_DONOR}}
        overlap = [(a, b) for a in roles for b in roles if a < b and roles[a] & roles[b]]
        res.add_check("Donor không giao nhau giữa train/validation/test", not overlap and len(TRAIN_DONORS) == 7,
                      f"7/1/1 theo configs/splits.yaml; giao nhau: {overlap or 'không'}")
        res.add_check("9 donor của Bảng 2a = 9 DonorID trong obs, tổng tế bào = n_obs",
                      set(t2a.DonorID) == set(ctx.donor) and t2a.so_te_bao.sum() == ctx.adata.n_obs,
                      f"{len(t2a)} donor, {t2a.so_te_bao.sum():,}/{ctx.adata.n_obs:,} tế bào")
        multi = t2a[t2a.n_site > 1]
        res.add_check("Mọi donor có Site xác định (ghi rõ donor nhiều site)", (t2a.n_site >= 1).all(),
                      f"{int((t2a.n_site == 1).sum())} donor một site; nhiều site: "
                      + ("; ".join(f"{r.DonorID} ({r.so_te_bao_theo_site})" for r in multi.itertuples()) or "không"))
        held = t2a[t2a.vai_tro != "train"]
        res.add_check("Donor validation/test mỗi donor đúng một Site", (held.n_site == 1).all(),
                      "; ".join(f"{r.DonorID}: {r.Site}" for r in held.itertuples()))
        req = ["Site", "so_te_bao", "so_lop_quan_sat", "lop_chinh_pct"]
        empty = int(t2a[req].isna().sum().sum() + t2a[req].astype(str).isin(["", PENDING]).sum().sum())
        res.add_check("Bảng 2a: không trường bắt buộc nào trống/'Chờ audit'", empty == 0, f"{empty} ô thiếu trên {req}")
        pend = dd[(dd.y_nghia == PENDING) | (dd.predictor == PENDING)]
        res.add_check("Data dictionary: mọi trường AnnData có ý nghĩa và vai trò predictor", pend.empty,
                      f"{len(dd)} trường; chờ audit: "
                      + (", ".join(f"{r.nhom}.{r.truong}" for r in pend.itertuples()) or "không"))
        per_donor = ctx.obs[DONOR_FIELDS].astype(str).groupby(ctx.donor).nunique()
        bad = per_donor.columns[(per_donor > 1).any()].tolist()
        res.add_check("Trường cấp donor hằng trong mỗi donor", not bad, f"{DONOR_FIELDS}; không hằng: {bad or 'không'}")

    @staticmethod
    def _findings(res: EDAResult, t2a: pd.DataFrame) -> None:
        for r in t2a.itertuples():
            res.add_finding(f"{r.DonorID} ({r.vai_tro}, {r.so_te_bao_theo_site}): {r.so_te_bao:,} tế bào, {r.so_lop_quan_sat} lớp, "
                            f"TVD so với train {r.tvd_so_voi_train:.3f}; lớp chính {r.lop_chinh_pct}.")
        v, t = (t2a.set_index("vai_tro").loc[k] for k in ("validation", "test"))
        res.add_interpretation(f"Validation {v.DonorID} ({v.Site}) và test {t.DonorID} ({t.Site}) "
                               + ("cùng" if v.Site == t.Site else "khác") + " Site; "
                               f"số lớp {v.so_lop_quan_sat} / {t.so_lop_quan_sat}, TVD so với train {v.tvd_so_voi_train:.3f} / "
                               f"{t.tvd_so_voi_train:.3f}; lớp train vắng: {v.lop_train_vang or 'không'} / {t.lop_train_vang or 'không'} (§6).")
        tr = t2a[t2a.vai_tro == "train"].tvd_so_voi_train
        res.add_interpretation(f"TVD donor train so với 6 donor train còn lại: {tr.min():.3f}–{tr.max():.3f} (trung vị {np.median(tr):.3f}) "
                               "⇒ thang đối chiếu mức dịch chuyển phân bố lớp của validation/test; chỉ là mô tả trước huấn luyện, "
                               "không chứng minh hai donor đại diện cho donor mới (§6).")
        res.add_interpretation(f"Số tế bào trong phạm vi 33 lớp quy tắc cũ: validation {v.so_te_bao_pham_vi_cu:,}, test "
                               f"{t.so_te_bao_pham_vi_cu:,} (tổng donor: {v.so_te_bao:,} / {t.so_te_bao:,}) — giải thích "
                               "số liệu cũ của §6 Bảng 2, nay đã hiệu đính về tổng tế bào 71.861 / 7.365 / 11.035.")
