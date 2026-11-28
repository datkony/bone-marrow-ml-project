"""
Tiền xử lý nhánh PCA theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.1; cấu hình configs/preprocessing.yaml;
lý thuyết docs/preprocessing.md.

RNA: normalize_total(10.000) → log1p → 2.000 HVG theo độ phân tán (scanpy flavor="seurat") → z-score từng gene.
ADT: CLR theo tế bào (134 protein) → z-score từng protein. Mọi tham số chỉ học trên tế bào train (§5, §6).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from src.eda.base import ROOT, EDAContext, EDAResult, EDAStep, clr, lognorm
from src.eda.plots import BLUE, LINE_C, OKABE, scatter, suptitle

CONFIG = ROOT / "configs" / "preprocessing.yaml"
ASSIGNMENTS = ROOT / "results" / "splits" / "tables" / "assignments.csv"


class Preprocessor:
    """Fit trên các hàng train; transform bất kỳ hàng nào bằng đúng tham số đã học."""

    def __init__(self, target_sum: float, n_hvg: int, hvg_flavor: str):
        self.target_sum, self.n_hvg, self.hvg_flavor = target_sum, n_hvg, hvg_flavor

    def fit(self, ctx: EDAContext, rows: np.ndarray) -> "Preprocessor":
        import anndata as ad
        import scanpy as sc

        logn = lognorm(ctx.counts_gex[rows], self.target_sum)
        self.hvg_table = sc.pp.highly_variable_genes(ad.AnnData(logn, var=pd.DataFrame(index=ctx.gex_names)),
                                                     flavor=self.hvg_flavor, n_top_genes=self.n_hvg, inplace=False)
        self.hvg = np.flatnonzero(self.hvg_table["highly_variable"].to_numpy())
        self.feature_names = [f"GEX:{g}" for g in ctx.gex_names[self.hvg]] + [f"ADT:{p}" for p in ctx.adt_names]
        self.scaler = StandardScaler().fit(self._unscaled(ctx, rows, logn))
        return self

    def _unscaled(self, ctx, rows, logn=None) -> np.ndarray:
        logn = lognorm(ctx.counts_gex[rows], self.target_sum) if logn is None else logn
        return np.hstack([logn[:, self.hvg].toarray(), clr(ctx.counts_adt[rows])]).astype(np.float32)

    def transform(self, ctx: EDAContext, rows: np.ndarray) -> np.ndarray:
        return self.scaler.transform(self._unscaled(ctx, rows)).astype(np.float32)


def donor_rows(ctx: EDAContext) -> dict[str, np.ndarray]:
    """Chỉ số hàng train/val của donor split trong phạm vi lớp, lấy từ results/splits (không dùng donor test)."""
    a = pd.read_csv(ASSIGNMENTS, usecols=["cell_id", "in_scope", "donor_part"], dtype={"cell_id": str})
    if not np.array_equal(a.cell_id.to_numpy(), ctx.adata.obs_names.astype(str).to_numpy()):
        raise ValueError("assignments.csv không khớp thứ tự tế bào của dữ liệu; chạy lại giai đoạn splits.")
    return {p: np.flatnonzero(a.in_scope & (a.donor_part == p)) for p in ("train", "val")}


def fitted(ctx: EDAContext):
    """(Preprocessor, X_train, X_val, rows) cho donor split; cache trên ctx để các bước sau dùng lại."""
    cache = ctx.__dict__.setdefault("_cache", {})
    if "preprocessed" not in cache:
        rows = donor_rows(ctx)
        prep = Preprocessor(**yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["preprocessing"]).fit(ctx, rows["train"])
        cache["preprocessed"] = prep, prep.transform(ctx, rows["train"]), prep.transform(ctx, rows["val"]), rows
    return cache["preprocessed"]


class PreprocessStep(EDAStep):
    name = "preprocessing"
    title = "Tiền xử lý nhánh PCA (fit trên train donor split)"
    default_params = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["preprocessing"]
    depends = [ASSIGNMENTS]

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        prep, xtr, xva, rows = fitted(ctx)
        self._tables(res, ctx, prep)
        self._checks(res, prep, xtr, xva, rows)
        self._fig_hvg(res, prep, len(rows["train"]))
        self._fig_shift(res, prep, xva)
        self._interpret(res, prep, xva)
        return res

    def _tables(self, res, ctx, prep):
        hv = prep.hvg_table.reset_index(names="gene")
        res.add_table("hvg", hv[["gene", "means", "dispersions", "dispersions_norm", "highly_variable"]])
        res.add_table("scaler", pd.DataFrame({"feature": prep.feature_names, "mean_train": prep.scaler.mean_,
                                              "sd_train": prep.scaler.scale_}))

    def _checks(self, res, prep, xtr, xva, rows):
        p = len(prep.feature_names)
        res.add_check("Số đặc trưng = n_hvg + 134 ADT (§5)", p == prep.n_hvg + 134, f"P = {p}")
        res.add_check("Ma trận sau tiền xử lý hữu hạn", np.isfinite(xtr).all() and np.isfinite(xva).all(), "train và val")
        mu, sd = xtr.mean(0), xtr.std(0)
        live = prep.scaler.var_ > 0
        res.add_check("Train sau z-score: mean ≈ 0, SD ≈ 1", np.abs(mu).max() < 1e-3 and np.abs(sd[live] - 1).max() < 1e-3,
                      f"max|mean| = {np.abs(mu).max():.1e}; max|SD−1| = {np.abs(sd[live] - 1).max():.1e}")
        res.add_finding(f"Fit trên {len(rows['train']):,} tế bào train, áp dụng cho {len(rows['val']):,} tế bào validation; "
                        f"P = {p} đặc trưng; {(~live).sum()} đặc trưng có phương sai train = 0.")
        res.add_finding(f"Validation sau chuẩn hóa bằng thống kê train: mean đặc trưng trong "
                        f"[{xva.mean(0).min():.2f}, {xva.mean(0).max():.2f}], SD trong [{xva.std(0).min():.2f}, {xva.std(0).max():.2f}].")

    def _interpret(self, res, prep, xva):
        """Ý nghĩa kết quả (ngưỡng 0,2 SD = hiệu ứng nhỏ theo Cohen 1988; docs/preprocessing.md)."""
        n_g, shift = prep.n_hvg, np.abs(xva.mean(0))
        res.add_interpretation(f"{(shift > 0.2).mean():.0%} đặc trưng của validation lệch > 0,2 SD so với train (RNA {(shift[:n_g] > 0.2).mean():.0%}, "
                               f"ADT {(shift[n_g:] > 0.2).mean():.0%}): donor validation khác phân bố train, nên điểm donor split "
                               "sẽ phản ánh cả dịch chuyển phân bố chứ không chỉ quá khớp (§6).")
        res.add_interpretation(f"Sau z-score mỗi đặc trưng có phương sai 1, nên RNA ({n_g} đặc trưng) chiếm {n_g / (n_g + 134):.0%} tổng phương sai "
                               "đầu vào PCA; ADT ít đặc trưng nên đóng góp ít vào các PC đầu dù mang tín hiệu protein rõ.")

    def _fig_hvg(self, res, prep, n):
        hv = prep.hvg_table
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sel = hv.highly_variable.to_numpy()
        scatter(ax, hv.means[~sel], hv.dispersions_norm[~sel], color="0.7", s=3, alpha=0.5, label="gene khác")
        scatter(ax, hv.means[sel], hv.dispersions_norm[sel], color=BLUE, s=3, alpha=0.6, label=f"{sel.sum()} HVG")
        ax.set(xscale="log", xlabel="Trung bình biểu hiện (log-normalized)", ylabel="Độ phân tán chuẩn hóa")
        ax.legend(markerscale=4, fontsize=8)
        suptitle(fig, "Chọn HVG theo độ phân tán", n, "train")
        res.add_figure("hvg_dispersion", fig, f"Trung bình vs độ phân tán chuẩn hóa của {len(hv):,} gene, train n = {n:,}.")

    def _fig_shift(self, res, prep, xva):
        n_g = prep.n_hvg
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, stat, ref in zip(axes, (xva.mean(0), xva.std(0)), (0, 1)):
            ax.hist([stat[:n_g], stat[n_g:]], bins=60, color=[OKABE[4], OKABE[0]], label=["RNA (HVG)", "ADT"],
                    density=True, histtype="stepfilled", alpha=0.6)
            ax.axvline(ref, color=LINE_C, ls="--", lw=1)
        axes[0].set(xlabel="Mean đặc trưng (validation)", ylabel="Mật độ")
        axes[1].set(xlabel="SD đặc trưng (validation)")
        axes[0].legend(fontsize=8)
        suptitle(fig, "Validation chuẩn hóa bằng thống kê train", len(xva), "validation")
        res.add_figure("validation_shift", fig, f"Phân bố mean/SD từng đặc trưng của validation, n = {len(xva):,}.")
