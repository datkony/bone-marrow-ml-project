"""Bước EDA `feature_stats`: thống kê từng đặc trưng theo modality, ngoại lai Tukey và quan hệ trung bình–phương sai.

Lý thuyết: docs/eda/feature_stats.md."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import optimize, stats

from .base import EDAContext, EDAResult, EDAStep, clr, lognorm, register
from .plots import ADT_C, GEX_C, GREEN, VERMIL, suptitle

NEAR_ZERO_SD = 1e-8
MOD_C = {"GEX": GEX_C, "ADT": ADT_C}
PT = {"GEX": dict(s=4, alpha=0.3), "ADT": dict(s=12, alpha=0.7)}  # cỡ/độ đậm điểm: 13.953 gene vs 134 protein


def _block_stats(x: np.ndarray) -> dict:
    """Thống kê theo cột của một khối dày: scipy.stats.describe + np.percentile + hàng rào Tukey."""
    d = stats.describe(x, axis=0)  # variance ddof=1; skewness/kurtosis bias=True, Fisher
    q1, med, q3 = np.percentile(x, [25, 50, 75], axis=0)
    iqr = q3 - q1
    n_out = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum(0)
    det = (x != 0).sum(0)
    nzq = np.full((3, x.shape[1]), np.nan)  # IQR = 0: phân vị của giá trị khác 0
    sel = (iqr == 0) & (det > 0)
    nzq[:, sel] = np.nanpercentile(np.where(x[:, sel] != 0, x[:, sel], np.nan), [25, 50, 75], axis=0)
    sd = np.sqrt(d.variance)
    return {"mean": d.mean, "median": med, "variance": d.variance, "sd": sd, "cv": sd / d.mean,
            "min": d.minmax[0], "max": d.minmax[1], "q1": q1, "q3": q3, "iqr": iqr,
            "skewness": d.skewness, "excess_kurtosis": d.kurtosis, "zero_rate": 1 - det / len(x), "n_detected": det,
            "n_tukey_out": np.where(iqr > 0, n_out, np.nan), "pct_tukey_out": np.where(iqr > 0, 100 * n_out / len(x), np.nan),
            "nz_q1": nzq[0], "nz_median": nzq[1], "nz_q3": nzq[2]}


def chunk_stats(m, chunk: int) -> pd.DataFrame:
    """Duyệt `chunk` cột một lần, làm dày float64 (bộ nhớ ~ n × chunk × 8 byte)."""
    out = []
    with np.errstate(all="ignore"):
        for a in range(0, m.shape[1], chunk):
            x = m[:, a:a + chunk]
            out.append(pd.DataFrame(_block_stats(np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float64))))
    return pd.concat(out, ignore_index=True)


def fit_nb_theta(mu: np.ndarray, var: np.ndarray) -> float:
    """θ chung cho Var = μ + μ²/θ: bình phương tối thiểu trên log10 Var, feature có μ>0, Var>0."""
    m = (mu > 0) & (var > 0)
    lm, lv = mu[m], np.log10(var[m])
    f = lambda lt: np.sum((lv - np.log10(lm + lm ** 2 / 10 ** lt)) ** 2)
    return float(10 ** optimize.minimize_scalar(f, bounds=(-4, 6), method="bounded").x)


def _add_nb(df: pd.DataFrame) -> float:
    """Thêm xác suất 0 kỳ vọng (Poisson, NB θ chung, NB θ_j moment) và zero dư; trả θ chung."""
    mu, v = df["mean"].to_numpy(), df["variance"].to_numpy()
    theta = fit_nb_theta(mu, v)
    with np.errstate(divide="ignore", invalid="ignore"):
        th_j = np.where(v > mu, mu ** 2 / (v - mu), np.inf)
        df["p0_poisson"] = stats.poisson.pmf(0, mu)
        df["p0_nb_global"] = stats.nbinom.pmf(0, theta, theta / (theta + mu))
        df["p0_nb_gene"] = np.where(np.isfinite(th_j), stats.nbinom.pmf(0, th_j, th_j / (th_j + mu)), df["p0_poisson"])
    df["excess_zero_nb_gene"] = df["zero_rate"] - df["p0_nb_gene"]
    return theta


@register
class FeatureStats(EDAStep):
    name = "feature_stats"
    title = "Thống kê đặc trưng và quan hệ trung bình–phương sai"
    default_params = {"scope": "train", "source": "counts", "chunk": 500, "top_n": 30}

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        if self.params["source"] not in ("counts", "lognorm"):
            raise ValueError(f"source không hợp lệ: {self.params['source']!r}")
        mask = ctx.scope_mask(self.params["scope"])
        n = int(mask.sum())
        parts = [self._modality(mod, c[mask], names) for mod, c, names in
                 (("GEX", ctx.counts_gex, ctx.gex_names), ("ADT", ctx.counts_adt, ctx.adt_names))]
        feat = pd.concat([f for f, _ in parts], ignore_index=True)
        summ = pd.DataFrame([s for _, s in parts])
        self._tables(res, feat, summ)
        for _, s in summ.iterrows():
            self._findings(res, feat[feat.modality == s.modality], s)
        self._fig_mean_var(res, feat, summ, n)
        self._fig_zero_rate(res, feat, summ, n)
        self._fig_histograms(res, feat, n)
        self._fig_skewness(res, feat, n)
        self._fig_top(res, feat, n)
        return res

    # ------------------------------------------------------------------ #
    def _modality(self, mod, c, names) -> tuple[pd.DataFrame, dict]:
        counts = self.params["source"] == "counts"
        m = c if counts else (lognorm(c) if mod == "GEX" else clr(c))
        m = m.tocsc() if sp.issparse(m) else m
        df = chunk_stats(m, self.params["chunk"])
        df.insert(0, "feature", np.asarray(names))
        df.insert(0, "modality", mod)
        df["dispersion_var_over_mean"] = np.where(df["mean"] > 0, df["variance"] / df["mean"], np.nan)
        theta = _add_nb(df) if counts else np.nan
        n, F = m.shape
        nnz = m.nnz if sp.issparse(m) else int(np.count_nonzero(m))
        pos, iqr0 = df["mean"] > 0, df.iqr == 0
        return df, {
            "modality": mod, "n_cells": n, "n_features": F, "nnz": nnz, "entry_zero_rate": 1 - nnz / (n * F),
            "entry_mean": float(m.mean()), "entry_min": float(m.min()), "entry_max": float(m.max()),
            "median_feature_mean": df["mean"].median(), "median_feature_sd": df.sd.median(),
            "median_feature_zero_rate": df.zero_rate.median(), "median_feature_skewness": df.skewness.median(),
            "n_iqr_pos": int((~iqr0).sum()), "median_pct_tukey_out": df.pct_tukey_out.median(),
            "max_pct_tukey_out": df.pct_tukey_out.max(), "n_iqr_zero": int(iqr0.sum()),
            "median_nz_median_iqr_zero": df.nz_median.median() if iqr0.any() else np.nan,
            "n_never_detected": int((df.n_detected == 0).sum()), "n_sd_near_zero": int((df.sd <= NEAR_ZERO_SD).sum()),
            "frac_var_gt_mean": float((df.variance[pos] > df["mean"][pos]).mean()) if counts else np.nan,
            "theta_nb_global": theta}

    def _tables(self, res, feat, summ) -> None:
        res.add_table("per_feature_stats", feat)
        res.add_table("matrix_summary", summ)
        near = feat[(feat.n_detected == 0) | (feat.sd <= NEAR_ZERO_SD)]
        res.add_table("never_detected_or_near_constant", near[["modality", "feature", "n_detected", "mean", "sd"]])
        top = []
        for _, g in feat.groupby("modality", sort=False):
            for key, col, extra in (("mean", "mean", "zero_rate"), ("dispersion", "dispersion_var_over_mean", "dispersion_var_over_mean")):
                t = g.nlargest(self.params["top_n"], col)[["modality", "feature", "mean", "variance", extra]]
                top.append(t.assign(ranked_by=key, rank=np.arange(1, len(t) + 1)))
        res.add_table("top_features", pd.concat(top, ignore_index=True))

    def _findings(self, res, g, s) -> None:
        mod = s.modality
        res.add_finding(f"{mod} ({s.n_features:,} feature, {s.n_cells:,} tế bào): {s.entry_zero_rate:.2%} ô bằng 0; "
                        f"{s.n_never_detected:,} feature không bao giờ phát hiện, {s.n_sd_near_zero:,} có SD ≤ 1e-8.")
        res.add_finding(f"{mod}: {s.n_iqr_pos:,} feature có IQR > 0, trung vị {s.median_pct_tukey_out:.2f}% giá trị ngoài "
                        f"hàng rào Tukey (tối đa {s.max_pct_tukey_out:.1f}%).")
        if s.n_iqr_zero:
            res.add_finding(f"{mod}: {s.n_iqr_zero:,} feature có IQR = 0 (Tukey không áp dụng); trung vị của median "
                            f"giá trị khác 0 = {s.median_nz_median_iqr_zero:.3g}.")
        res.add_finding(f"{mod}: skewness trung vị {g.skewness.median():.3g}, {(g.skewness.dropna() > 1).mean():.1%} feature có g₁ > 1.")
        if self.params["source"] == "counts":
            res.add_finding(f"{mod}: {s.frac_var_gt_mean:.1%} feature có Var > μ, θ chung = {s.theta_nb_global:.3g}; "
                            f"zero dư so với NB θ_j trung vị {g.excess_zero_nb_gene.median():+.4f}.")

    # ------------------------------------------------------------------ #
    def _subtitle(self) -> str:
        src = "counts" if self.params["source"] == "counts" else "log1p(CP10k) / CLR"
        return f"{self.params['scope']}, nguồn {src}"

    def _model_curves(self, ax, xs, theta, poisson, nb) -> None:
        """Đường kỳ vọng Poisson và NB θ chung (chỉ khi nguồn là counts)."""
        if self.params["source"] == "counts":
            ax.plot(xs, poisson(xs), color=VERMIL, lw=2, ls="--", label="Poisson")
            ax.plot(xs, nb(xs, theta), color=GREEN, lw=2, label=f"NB, θ = {theta:.3g}")

    def _fig_mean_var(self, res, feat, summ, n) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
        for ax, s in zip(axes, summ.itertuples()):
            g = feat[(feat.modality == s.modality) & (feat["mean"] > 0) & (feat.variance > 0)]
            ax.scatter(g["mean"], g.variance, **PT[s.modality], color=MOD_C[s.modality], lw=0, label=f"feature ({len(g):,})")
            xs = np.logspace(np.log10(g["mean"].min()), np.log10(g["mean"].max()), 200)
            self._model_curves(ax, xs, s.theta_nb_global, lambda x: x, lambda x, t: x + x ** 2 / t)
            ax.set(xscale="log", yscale="log", xlabel="Trung bình μ", ylabel="Phương sai", title=s.modality)
            ax.legend(loc="lower right", fontsize=9); ax.grid(alpha=0.3)
        suptitle(fig, f"Trung bình – phương sai theo feature ({self._subtitle()})", n)
        res.add_figure("mean_variance", fig, f"Phương sai vs trung bình mỗi feature (log–log), n = {n:,} tế bào, {self._subtitle()}.")

    def _fig_zero_rate(self, res, feat, summ, n) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
        for ax, s in zip(axes, summ.itertuples()):
            g = feat[(feat.modality == s.modality) & (feat["mean"] > 0)]
            ax.scatter(g["mean"], g.zero_rate, **PT[s.modality], color=MOD_C[s.modality], lw=0, label="quan sát")
            xs = np.logspace(np.log10(g["mean"].min()), np.log10(g["mean"].max()), 200)
            self._model_curves(ax, xs, s.theta_nb_global, lambda x: np.exp(-x), lambda x, t: (1 + x / t) ** (-t))
            ax.set(xscale="log", ylim=(-0.02, 1.02), xlabel="Trung bình μ", ylabel="Tỷ lệ 0", title=s.modality)
            ax.legend(loc="upper right", fontsize=9); ax.grid(alpha=0.3)
        suptitle(fig, f"Tỷ lệ 0 theo trung bình ({self._subtitle()})", n)
        res.add_figure("zero_rate_vs_mean", fig, f"Tỷ lệ 0 vs trung bình mỗi feature, n = {n:,} tế bào, {self._subtitle()}.")

    def _fig_histograms(self, res, feat, n) -> None:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        for r, (mod, g) in enumerate(feat.groupby("modality", sort=False)):
            for ax, (col, lab) in zip(axes[r], (("mean", "Trung bình"), ("sd", "Độ lệch chuẩn"), ("zero_rate", "Tỷ lệ 0"))):
                v = g[col].dropna().to_numpy()
                log = col != "zero_rate" and (v >= 0).all()  # trục log (bỏ giá trị 0) khi không có giá trị âm
                if log:
                    v = v[v > 0]
                    ax.set_xscale("log")
                bins = np.logspace(np.log10(v.min()), np.log10(v.max()) + 1e-9, 50) if log else 50
                ax.hist(v, bins=bins, color=MOD_C[mod], alpha=0.85, edgecolor="white", lw=0.3)
                ax.set(xlabel=lab, ylabel="Số feature", title=f"{mod}: {lab.lower()}")
                ax.grid(alpha=0.3)
        suptitle(fig, f"Phân phối thống kê theo feature ({self._subtitle()})", n)
        res.add_figure("feature_stat_histograms", fig, f"Histogram trung bình, SD (log, bỏ 0) và tỷ lệ 0 theo feature, n = {n:,} tế bào.")

    def _fig_skewness(self, res, feat, n) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
        for ax, (mod, g) in zip(axes, feat.groupby("modality", sort=False)):
            sk = g.skewness.dropna().to_numpy()
            neg = -np.geomspace(1, -sk.min() * 1.01, 30) if sk.min() < -1 else []
            bins = np.unique(np.r_[neg, np.linspace(-1, 1, 9), np.geomspace(1, max(sk.max(), 1) * 1.01, 30)])
            ax.hist(sk, bins=bins, color=MOD_C[mod], alpha=0.85, edgecolor="white", lw=0.3)
            ax.set_xscale("symlog", linthresh=1)
            ax.set(xlabel="Skewness g₁ (symlog)", ylabel="Số feature", title=f"{mod} ({len(sk):,} feature)")
            ax.grid(alpha=0.3)
        suptitle(fig, f"Skewness theo feature ({self._subtitle()})", n)
        res.add_figure("skewness_distribution", fig, f"Histogram skewness g₁ theo feature (symlog), n = {n:,} tế bào.")

    def _fig_top(self, res, feat, n) -> None:
        k = self.params["top_n"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 0.6 * k + 3), layout="constrained")
        for r, (mod, g) in enumerate(feat.groupby("modality", sort=False)):
            for ax, (col, lab) in zip(axes[r], (("mean", "Trung bình"), ("dispersion_var_over_mean", "Var/μ"))):
                t = g.nlargest(k, col)[::-1]
                ax.barh(t.feature, t[col], color=MOD_C[mod])
                ax.set(xscale="log", xlabel=f"{lab} (log)", title=f"{mod}: top {len(t)} theo {lab}")
                ax.tick_params(axis="y", labelsize=7.5); ax.grid(alpha=0.3, axis="x")
        suptitle(fig, f"Top {k} feature theo trung bình và Var/μ ({self._subtitle()})", n)
        res.add_figure("top_features", fig, f"Top {k} feature theo trung bình và theo Var/μ, mỗi modality, n = {n:,} tế bào.")
