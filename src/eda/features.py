"""Bước EDA `feature_stats`: thống kê mô tả theo đặc trưng và toàn ma trận, tách RNA/ADT, tách `counts`/`X` (proposal §5.1).

Lý thuyết: docs/eda/feature_stats.md."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.ticker import NullFormatter
from scipy import stats

from .base import EDAContext, EDAResult, EDAStep, register
from .plots import ADT_C, GEX_C, suptitle

MOD_C = {"GEX": GEX_C, "ADT": ADT_C}
SOURCES = ("counts", "X")  # §5.1: X và layers["counts"] báo cáo riêng
SOURCE_LABEL = {"counts": 'layers["counts"]', "X": "X"}


def _tukey(q1, q3):
    iqr = q3 - q1
    return iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _block_stats(x: np.ndarray) -> dict:
    """Thống kê theo cột của một khối dày: scipy.stats.describe + np.percentile + hàng rào Tukey."""
    d = stats.describe(x, axis=0)  # variance ddof=1; skewness/kurtosis bias=True, Fisher
    q1, med, q3 = np.percentile(x, [25, 50, 75], axis=0)
    iqr, lo, hi = _tukey(q1, q3)
    n_out = ((x < lo) | (x > hi)).sum(0)
    det = (x != 0).sum(0)
    nzq = np.full((3, x.shape[1]), np.nan)  # IQR = 0: phân vị của giá trị khác 0
    sel = (iqr == 0) & (det > 0)
    nzq[:, sel] = np.nanpercentile(np.where(x[:, sel] != 0, x[:, sel], np.nan), [25, 50, 75], axis=0)
    sd = np.sqrt(d.variance)
    return {"mean": d.mean, "median": med, "variance": d.variance, "sd": sd, "cv": sd / d.mean,
            "min": d.minmax[0], "max": d.minmax[1], "q1": q1, "q3": q3, "iqr": iqr,
            "skewness": d.skewness, "excess_kurtosis": d.kurtosis, "zero_rate": 1 - det / len(x), "n_nonzero": det,
            "n_tukey_out": np.where(iqr > 0, n_out, np.nan), "pct_tukey_out": np.where(iqr > 0, 100 * n_out / len(x), np.nan),
            "nz_q1": nzq[0], "nz_median": nzq[1], "nz_q3": nzq[2]}


def chunk_stats(m, chunk: int) -> pd.DataFrame:
    """Thống kê theo đặc trưng: duyệt `chunk` cột một lần, làm dày float64 (bộ nhớ ~ n × chunk × 8 byte)."""
    m = m.tocsc() if sp.issparse(m) else m
    out = []
    with np.errstate(all="ignore"):
        for a in range(0, m.shape[1], chunk):
            x = m[:, a:a + chunk]
            out.append(pd.DataFrame(_block_stats(np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float64))))
    return pd.concat(out, ignore_index=True)


def matrix_stats(m) -> dict:
    """Thống kê trên mọi phần tử n × F của ma trận thưa, không làm dày: phần tử không lưu = 0.

    Mô men trung tâm = Σ_nnz (x−μ)^k + n_0·(−μ)^k; phân vị loại 7 lấy thống kê thứ tự từ nnz đã sắp + khối số 0.
    """
    m = sp.csr_matrix(m)
    N = m.shape[0] * m.shape[1]
    d = np.sort(m.data.astype(np.float64))
    n0 = N - len(d)  # số 0 không lưu
    n_neg = int(np.searchsorted(d, 0, "left"))

    def order(k):  # thống kê thứ tự thứ k (0-based) của toàn bộ N phần tử
        return np.where(k < n_neg, d[np.minimum(k, len(d) - 1)], np.where(k < n_neg + n0, 0.0, d[np.maximum(k - n0, 0)]))

    def quantile(p):
        h = (N - 1) * np.asarray(p)
        lo = np.floor(h).astype(np.int64)
        return order(lo) + (h - lo) * (order(np.minimum(lo + 1, N - 1)) - order(lo))

    mu = d.sum() / N
    m2, m3, m4 = [((d - mu) ** k).sum() / N + n0 * (-mu) ** k / N for k in (2, 3, 4)]
    q1, med, q3 = quantile([0.25, 0.5, 0.75])
    iqr, lo, hi = _tukey(q1, q3)
    n_out = int(np.searchsorted(d, lo, "left") + len(d) - np.searchsorted(d, hi, "right")
                + (n0 if (0 < lo or 0 > hi) else 0))
    nz = d[d != 0]
    var = m2 * N / (N - 1)
    return {"n_entries": N, "mean": mu, "median": med, "variance": var, "sd": np.sqrt(var), "cv": np.sqrt(var) / mu,
            "min": min(d[0], 0.0) if n0 else d[0], "max": max(d[-1], 0.0) if n0 else d[-1], "q1": q1, "q3": q3, "iqr": iqr,
            "skewness": m3 / m2 ** 1.5, "excess_kurtosis": m4 / m2 ** 2 - 3, "zero_rate": 1 - len(nz) / N,
            "n_tukey_out": n_out if iqr > 0 else np.nan, "pct_tukey_out": 100 * n_out / N if iqr > 0 else np.nan,
            **dict(zip(("nz_q1", "nz_median", "nz_q3"), np.percentile(nz, [25, 50, 75]) if iqr == 0 and len(nz) else [np.nan] * 3))}


@register
class FeatureStats(EDAStep):
    name = "feature_stats"
    title = "Thống kê mô tả theo đặc trưng và toàn ma trận (counts và X)"
    default_params = {"scope": "all", "chunk": 500}

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        mask = ctx.scope_mask(self.params["scope"])
        n = int(mask.sum())
        feat, mat = [], []
        for src in SOURCES:
            blocks = self._blocks(ctx, mask, src)
            for mod, m, names in blocks:
                f, s = self._stats(m, names, src, mod)
                feat.append(f); mat.append(s)
            self._fig_entry_density(res, blocks, mat[-2:], src, n)
            self._fig_adt_box(res, blocks[1][1], ctx.adt_names, src, n)
        feat, mat = pd.concat(feat, ignore_index=True), pd.DataFrame(mat)
        res.add_table("per_feature_stats", feat)
        res.add_table("matrix_stats", mat)
        for r in mat.itertuples():
            self._finding(res, r)
        self._interpret(res, mat)
        for src in SOURCES:
            self._fig_feature_hist(res, feat[feat.source == src], src, n)
        return res

    @staticmethod
    def _blocks(ctx, mask, src) -> list:
        """[(modality, ma trận tế bào × đặc trưng, tên)] của một nguồn, RNA rồi ADT."""
        gex = ctx.counts_gex if src == "counts" else ctx.X[:, ctx.gex_mask]
        adt = ctx.counts_adt if src == "counts" else ctx.X_adt
        rows = (lambda m: m) if mask.all() else (lambda m: m[mask])
        return [("GEX", rows(gex), ctx.gex_names), ("ADT", rows(adt), ctx.adt_names)]

    def _stats(self, m, names, src, mod) -> tuple[pd.DataFrame, dict]:
        f = chunk_stats(m, self.params["chunk"])
        f.insert(0, "feature", np.asarray(names)); f.insert(0, "modality", mod); f.insert(0, "source", src)
        return f, {"source": src, "modality": mod, "n_cells": m.shape[0], "n_features": m.shape[1], **matrix_stats(m),
                   "n_features_all_zero": int((f.n_nonzero == 0).sum()),
                   "n_features_iqr_pos": int((f.iqr > 0).sum()), "n_features_iqr_zero": int((f.iqr == 0).sum()),
                   "median_feature_pct_tukey_out": f.pct_tukey_out.median()}

    def _subtitle(self, src) -> str:
        return f"nguồn {SOURCE_LABEL[src]}, scope = {self.params['scope']}"

    @staticmethod
    def _finding(res, r) -> None:
        txt = (f"{r.source}/{r.modality} ({r.n_cells:,} × {r.n_features:,}): tỷ lệ 0 = {r.zero_rate:.2%}; "
               f"mean = {r.mean:.4g}, median = {r.median:.4g}, SD = {r.sd:.4g}, max = {r.max:.6g}; "
               f"{r.n_features_all_zero:,} đặc trưng toàn 0; IQR > 0 ở {r.n_features_iqr_pos:,} đặc trưng "
               f"(trung vị {r.median_feature_pct_tukey_out:.2f}% ngoài hàng rào Tukey), IQR = 0 ở {r.n_features_iqr_zero:,}.")
        res.add_finding(txt)

    @staticmethod
    def _interpret(res, mat) -> None:
        """Ý nghĩa cho tiền xử lý §5.1, sinh từ `matrix_stats`. Ngưỡng Tukey chuẩn: xem docs/eda/feature_stats.md."""
        m = mat.set_index(["source", "modality"])
        g, a, xg, xa = (m.loc[k] for k in (("counts", "GEX"), ("counts", "ADT"), ("X", "GEX"), ("X", "ADT")))
        ratio = a["mean"] / g["mean"]
        res.add_interpretation(f"RNA có {g.zero_rate:.0%} số 0, ADT {a.zero_rate:.0%}; trung bình counts mỗi phần tử ADT gấp {ratio:.0f} lần RNA"
                               + (" (hơn một bậc độ lớn)" if max(ratio, 1 / ratio) >= 10 else "")
                               + " ⇒ hai khối phải chuẩn hóa riêng (log1p cho RNA, CLR cho ADT) rồi mới ghép (§5.1).")
        if g.n_features_iqr_zero:
            res.add_interpretation(f"{int(g.n_features_iqr_zero):,}/{int(g.n_features):,} gene ({g.n_features_iqr_zero / g.n_features:.0%}) có IQR = 0 "
                                   "⇒ hàng rào Tukey vô nghĩa với các gene này, nên chỉ mô tả bằng phân vị giá trị khác 0 (`nz_*`).")
        q = stats.norm.ppf(0.75)
        p_norm = 100 * 2 * stats.norm.sf(4 * q)  # % ngoài hàng rào Tukey nếu dữ liệu chuẩn (Q3 + 1,5·IQR = 4·z_0.75·σ)
        res.add_interpretation(f"Mỗi protein ADT có trung vị {a.median_feature_pct_tukey_out:.1f}% counts ngoài hàng rào Tukey, "
                               + (f"vượt xa {p_norm:.1f}% của phân phối chuẩn ⇒ đuôi phải dài tự nhiên của counts, không phải lỗi"
                                  if a.median_feature_pct_tukey_out > p_norm else f"không vượt {p_norm:.1f}% của phân phối chuẩn")
                               + (f"; trên X_ADT (dạng log) còn {xa.median_feature_pct_tukey_out:.1f}% ⇒ biến đổi log/CLR (§5.1) nén đuôi này."
                                  if xa.median_feature_pct_tukey_out < a.median_feature_pct_tukey_out else "."))
        if xg["max"] > g["max"]:
            res.add_interpretation(f"Max X_GEX = {xg['max']:.3g}, gấp {xg['max'] / g['max']:,.0f} lần max counts ⇒ chia cho size factor nhỏ "
                                   "khuếch đại giá trị cực trị; không dùng X làm đầu vào (§5.1).")
        if g.n_features_all_zero:
            res.add_interpretation(f"{int(g.n_features_all_zero):,} gene toàn 0 trong phạm vi này ⇒ không mang thông tin, chọn HVG (§5.1) sẽ không giữ chúng.")

    # ------------------------------------------------------------------ figures
    def _fig_feature_hist(self, res, feat, src, n) -> None:
        cols = (("mean", "Trung bình"), ("sd", "Độ lệch chuẩn"), ("cv", "CV"), ("zero_rate", "Tỷ lệ 0"), ("skewness", "Skewness"))
        fig, axes = plt.subplots(2, len(cols), figsize=(4 * len(cols), 7.5), layout="constrained")
        for r, (mod, g) in enumerate(feat.groupby("modality", sort=False)):
            for ax, (col, lab) in zip(axes[r], cols):
                v = g[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
                log = col in ("mean", "sd", "cv") and (v > 0).any()
                if log:
                    v = v[v > 0]
                    ax.set_xscale("log")
                    ax.xaxis.set_minor_formatter(NullFormatter())
                bins = np.geomspace(v.min(), v.max() * (1 + 1e-9), 50) if log else 50
                ax.hist(v, bins=bins, color=MOD_C[mod], alpha=0.85, edgecolor="white", lw=0.3)
                ax.set(xlabel=lab + (" (log, bỏ 0)" if log else ""), ylabel="Số đặc trưng", title=f"{mod}: {lab}")
                ax.grid(alpha=0.3)
        suptitle(fig, f"Phân phối thống kê theo đặc trưng ({self._subtitle(src)})", n)
        res.add_figure(f"{src}_feature_stat_histograms", fig,
                       f"Histogram mean, SD, CV, tỷ lệ 0, skewness theo đặc trưng; {self._subtitle(src)}, n = {n:,}.")

    def _fig_entry_density(self, res, blocks, mat, src, n) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for ax, (mod, m, _), s in zip(axes, blocks, mat):
            v = sp.csr_matrix(m).data
            v = v[v > 0]
            ax.hist(np.log10(v), bins=80, density=True, histtype="stepfilled", color=MOD_C[mod], alpha=0.7)
            ax.set(xlabel="log10(giá trị > 0)", ylabel="Mật độ",
                   title=f"{mod}: {len(v):,} phần tử > 0; tỷ lệ 0 = {s['zero_rate']:.2%}")
            ax.grid(alpha=0.3)
        suptitle(fig, f"Phân bố giá trị toàn ma trận ({self._subtitle(src)})", n)
        res.add_figure(f"{src}_matrix_value_density", fig,
                       f"Mật độ giá trị > 0 trên toàn ma trận, RNA và ADT riêng; {self._subtitle(src)}, n = {n:,}.")

    def _fig_adt_box(self, res, m, names, src, n) -> None:
        x = m.toarray()
        order = np.argsort(np.median(x, axis=0))
        fig, ax = plt.subplots(figsize=(24, 6.5), layout="constrained")
        ax.boxplot(x[:, order], whis=1.5, widths=0.6, patch_artist=True,
                   boxprops=dict(facecolor=ADT_C, alpha=0.6), medianprops=dict(color="black"),
                   flierprops=dict(marker=".", ms=1, alpha=0.2, rasterized=True))
        ax.set_xticks(np.arange(1, x.shape[1] + 1), np.asarray(names)[order], rotation=90, fontsize=6)
        log = x.max() > 50  # counts trải nhiều bậc ⇒ symlog; X_ADT (log1p) giữ trục tuyến tính
        if log:
            ax.set_yscale("symlog", linthresh=1)
        ax.set(ylabel="Giá trị" + (" (symlog)" if log else ""), xlabel="Protein ADT (theo trung vị tăng dần)",
               ylim=(0, None), xlim=(0.3, x.shape[1] + 0.7))
        ax.grid(axis="y", alpha=0.3)
        suptitle(fig, f"Boxplot {x.shape[1]} protein ADT, râu = 1,5·IQR ({self._subtitle(src)})", n)
        res.add_figure(f"{src}_adt_boxplot", fig, f"Boxplot từng protein ADT (Tukey 1,5·IQR); {self._subtitle(src)}, n = {n:,}.")


def selfcheck() -> None:
    """matrix_stats khớp numpy/scipy trên ma trận dày. Chạy: python -c "from src.eda.features import selfcheck; selfcheck()"."""
    rng = np.random.default_rng(0)
    for dense in (rng.poisson(0.3, (300, 40)).astype(float), rng.normal(0, 1, (50, 7)) * (rng.random((50, 7)) < 0.6)):
        s, v = matrix_stats(sp.csr_matrix(dense)), dense.ravel()
        q1, q3 = np.percentile(v, [25, 75])
        iqr = q3 - q1
        ref = {"mean": v.mean(), "median": np.median(v), "variance": v.var(ddof=1), "min": v.min(), "max": v.max(),
               "q1": q1, "q3": q3, "skewness": stats.skew(v), "excess_kurtosis": stats.kurtosis(v), "zero_rate": np.mean(v == 0)}
        for k, val in ref.items():
            assert np.isclose(s[k], val), (k, s[k], val)
        if iqr > 0:
            assert s["n_tukey_out"] == ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()
    print("matrix_stats OK")
