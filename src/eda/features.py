"""Bước EDA `feature_stats`: thống kê từng đặc trưng theo modality và quan hệ trung bình–phương sai.

Lý thuyết: docs/eda/feature_stats.md. Mọi thống kê dùng numpy/scipy.stats trên từng khối cột đã làm dày.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import optimize, stats

from .base import EDAContext, EDAResult, EDAStep, clr, lognorm, register

# Okabe–Ito (an toàn cho người mù màu)
C_PTS, C_POIS, C_NB, C_GEX, C_ADT = "#0072B2", "#D55E00", "#009E73", "#0072B2", "#E69F00"
NEAR_ZERO_SD = 1e-8


def chunk_stats(m, chunk: int) -> pd.DataFrame:
    """Thống kê từng cột bằng numpy/scipy trên khối `chunk` cột làm dày (float64) — bộ nhớ ~ n × chunk × 8 byte.

    variance ddof=1; quantile numpy method="linear" (Hyndman–Fan loại 7); skew/kurtosis scipy bias=True, fisher=True.
    """
    out = []
    with np.errstate(all="ignore"):
        for a in range(0, m.shape[1], chunk):
            x = m[:, a:a + chunk]
            x = np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float64)
            q1, med, q3 = np.percentile(x, [25, 50, 75], axis=0, method="linear")
            mu, var = x.mean(0), x.var(0, ddof=1)
            out.append(pd.DataFrame({
                "mean": mu, "median": med, "variance": var, "sd": np.sqrt(var), "cv": np.sqrt(var) / mu,
                "min": x.min(0), "max": x.max(0), "q1": q1, "q3": q3, "iqr": q3 - q1,
                "skewness": stats.skew(x, axis=0, bias=True),
                "excess_kurtosis": stats.kurtosis(x, axis=0, fisher=True, bias=True),
                "zero_rate": (x == 0).mean(0), "n_detected": (x != 0).sum(0)}))
    return pd.concat(out, ignore_index=True)


def fit_nb_theta(mu: np.ndarray, var: np.ndarray) -> float:
    """θ chung cho Var = μ + μ²/θ: bình phương tối thiểu trên log10 Var, feature có μ>0, Var>0."""
    m = (mu > 0) & (var > 0)
    lm, lv = mu[m], np.log10(var[m])
    f = lambda lt: np.sum((lv - np.log10(lm + lm ** 2 / 10 ** lt)) ** 2)
    return float(10 ** optimize.minimize_scalar(f, bounds=(-4, 6), method="bounded").x)


@register
class FeatureStats(EDAStep):
    name = "feature_stats"
    title = "Thống kê đặc trưng và quan hệ trung bình–phương sai"
    default_params = {"scope": "train", "source": "counts", "chunk": 500, "top_n": 30}

    def run(self, ctx: EDAContext) -> EDAResult:
        res = EDAResult()
        scope, source = self.params["scope"], self.params["source"]
        if source not in ("counts", "lognorm"):
            raise ValueError(f"source không hợp lệ: {source!r}")
        mask = ctx.scope_mask(scope)
        n = int(mask.sum())
        src_txt = "UMI counts thô (layers['counts'])" if source == "counts" else "log1p(normalize_total 1e4) / CLR"
        tag = f"n = {n:,} tế bào · scope = {scope} · nguồn: {src_txt}"

        raw = {"GEX": (ctx.counts_gex[mask], ctx.gex_names), "ADT": (ctx.counts_adt[mask], ctx.adt_names)}
        per_feat, summary = [], []
        for mod, (c, names) in raw.items():
            res.add_check(f"counts {mod} hữu hạn và không âm", np.isfinite(c.data).all() and (c.data >= 0).all(),
                          f"nnz={c.nnz:,}, min lưu trữ={c.data.min() if c.nnz else 0:g}")
            m = c if source == "counts" else (lognorm(c) if mod == "GEX" else clr(c))
            m = m.tocsc() if sp.issparse(m) else m
            df = chunk_stats(m, self.params["chunk"])
            df.insert(0, "feature", np.asarray(names))
            df.insert(0, "modality", mod)
            df["dispersion_var_over_mean"] = np.where(df["mean"] > 0, df["variance"] / df["mean"], np.nan)
            theta = np.nan
            if source == "counts":
                mu, v = df["mean"].to_numpy(), df["variance"].to_numpy()
                theta = fit_nb_theta(mu, v)
                with np.errstate(divide="ignore", invalid="ignore"):
                    th_j = np.where(v > mu, mu ** 2 / (v - mu), np.inf)  # θ_j theo moment
                    df["p0_poisson"] = stats.poisson.pmf(0, mu)
                    df["p0_nb_global"] = stats.nbinom.pmf(0, theta, theta / (theta + mu))
                    df["p0_nb_gene"] = np.where(np.isfinite(th_j), stats.nbinom.pmf(0, th_j, th_j / (th_j + mu)),
                                                df["p0_poisson"])
                df["excess_zero_nb_gene"] = df["zero_rate"] - df["p0_nb_gene"]
            per_feat.append(df)
            res.add_check(f"{mod}: min ≤ Q1 ≤ trung vị ≤ Q3 ≤ max, 0 ≤ tỷ lệ 0 ≤ 1",
                          bool(((df["min"] <= df.q1) & (df.q1 <= df["median"]) & (df["median"] <= df.q3)
                                & (df.q3 <= df["max"]) & df.zero_rate.between(0, 1)).all()), f"{len(df):,} feature")

            nnz = m.nnz if sp.issparse(m) else int(np.count_nonzero(m))
            pos = df["mean"] > 0
            summary.append({
                "modality": mod, "n_cells": n, "n_features": m.shape[1], "nnz": nnz,
                "entry_zero_rate": 1 - nnz / (n * m.shape[1]), "entry_mean": float(m.mean()),
                "entry_min": float(m.min()), "entry_max": float(m.max()),
                "median_feature_mean": df["mean"].median(), "median_feature_sd": df.sd.median(),
                "median_feature_zero_rate": df.zero_rate.median(), "median_feature_skewness": df.skewness.median(),
                "n_iqr_zero": int((df.iqr == 0).sum()), "n_iqr_zero_q1_q3_eq_0": int(((df.q1 == 0) & (df.q3 == 0)).sum()),
                "n_never_detected": int((df.n_detected == 0).sum()), "n_sd_near_zero": int((df.sd <= NEAR_ZERO_SD).sum()),
                "frac_var_gt_mean": float((df.variance[pos] > df["mean"][pos]).mean()) if source == "counts" else np.nan,
                "theta_nb_global": theta,
            })

        feat = pd.concat(per_feat, ignore_index=True)
        summ = pd.DataFrame(summary)
        res.add_table("per_feature_stats", feat)
        res.add_table("matrix_summary", summ)
        near = feat[(feat.n_detected == 0) | (feat.sd <= NEAR_ZERO_SD)][["modality", "feature", "n_detected", "mean", "sd"]]
        res.add_table("never_detected_or_near_constant", near)
        top = []
        for mod, g in feat.groupby("modality", sort=False):
            for key, col in (("mean", "mean"), ("dispersion", "dispersion_var_over_mean")):
                t = g.nlargest(self.params["top_n"], col)[["modality", "feature", "mean", "variance", col if col != "mean" else "zero_rate"]]
                t.insert(1, "ranked_by", key)
                t.insert(2, "rank", np.arange(1, len(t) + 1))
                top.append(t)
        res.add_table("top_features", pd.concat(top, ignore_index=True))

        self._findings(res, feat, summ, source, n, scope)
        self._figures(res, feat, summ, source, tag)
        return res

    # ------------------------------------------------------------------ #
    def _findings(self, res, feat, summ, source, n, scope) -> None:
        for _, s in summ.iterrows():
            g = feat[feat.modality == s.modality]
            res.add_finding(
                f"{s.modality} ({scope}, {n:,} tế bào × {s.n_features:,} feature): {1 - s.nnz / (n * s.n_features):.2%} ô bằng 0; "
                f"trung vị tỷ lệ 0 theo feature = {s.median_feature_zero_rate:.2%}; trung vị trung bình theo feature = "
                f"{s.median_feature_mean:.3g}; giá trị lớn nhất toàn ma trận = {s.entry_max:.6g}.")
            res.add_finding(
                f"{s.modality}: {s.n_iqr_zero:,}/{s.n_features:,} feature ({s.n_iqr_zero / s.n_features:.1%}) có IQR = 0 "
                f"({s.n_iqr_zero_q1_q3_eq_0:,} trong số đó có Q1 = Q3 = 0)"
                + (" — với các feature này hàng rào Tukey sẽ gắn cờ mọi giá trị dương nên không áp dụng; " if s.n_iqr_zero else "; ")
                + f"{s.n_never_detected:,} feature không bao giờ được phát hiện, {s.n_sd_near_zero:,} feature có SD ≤ 1e-8.")
            sk = g.skewness.dropna()
            res.add_finding(f"{s.modality}: skewness trung vị = {sk.median():.3g} (Q1–Q3: {sk.quantile(.25):.3g}–{sk.quantile(.75):.3g}); "
                            f"{(sk > 1).mean():.1%} feature có skewness > 1 (lệch phải mạnh).")
            if source == "counts":
                ez = g.excess_zero_nb_gene.dropna()
                res.add_finding(
                    f"{s.modality}: {s.frac_var_gt_mean:.1%} feature (μ>0) có Var > μ (quá phân tán); θ chung ước lượng = {s.theta_nb_global:.3g}. "
                    f"Zero dư so với NB theo từng feature (θ_j moment): trung vị {ez.median():+.4f}, "
                    f"{(ez > 0.05).mean():.1%} feature dư > 0,05; so với Poisson: trung vị "
                    f"{(g.zero_rate - g.p0_poisson).median():+.4f}.")
            top = g.nlargest(3, "mean")
            res.add_finding(f"{s.modality}: 3 feature có trung bình cao nhất: "
                            + ", ".join(f"{r.feature} ({r['mean']:.3g})" for _, r in top.iterrows()) + ".")

    # ------------------------------------------------------------------ #
    def _figures(self, res, feat, summ, source, tag) -> None:
        mods = list(summ.modality)
        theta = dict(zip(summ.modality, summ.theta_nb_global))
        counts = source == "counts"

        # 1. trung bình – phương sai
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
        for ax, mod in zip(axes, mods):
            g = feat[(feat.modality == mod) & (feat["mean"] > 0) & (feat.variance > 0)]
            ax.scatter(g["mean"], g.variance, s=4 if mod == "GEX" else 12, alpha=0.3 if mod == "GEX" else 0.7,
                       color=C_PTS, lw=0, label=f"feature ({len(g):,})")
            xs = np.logspace(np.log10(g["mean"].min()), np.log10(g["mean"].max()), 200)
            if counts:
                fr = summ.set_index("modality").frac_var_gt_mean[mod]
                ax.plot(xs, xs, color=C_POIS, lw=2, ls="--", label="Poisson: Var = μ")
                ax.plot(xs, xs + xs ** 2 / theta[mod], color=C_NB, lw=2,
                        label=f"NB: Var = μ + μ²/θ, θ = {theta[mod]:.3g}")
                ax.text(0.03, 0.97, f"Var > μ: {fr:.1%} feature", transform=ax.transAxes, va="top", fontsize=10,
                        bbox=dict(fc="white", ec="0.7"))
            ax.set(xscale="log", yscale="log", xlabel="Trung bình μ (log)", ylabel="Phương sai mẫu (log)", title=mod)
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(alpha=0.3, which="major")
        fig.suptitle(f"Quan hệ trung bình – phương sai theo feature\n{tag}", fontsize=11)
        res.add_figure("mean_variance", fig,
                       "Mỗi điểm là một feature (chỉ feature có μ > 0), hai trục log. Đường đứt đỏ cam là Poisson (Var = μ), "
                       "đường xanh lá là nhị thức âm với θ chung khớp bằng bình phương tối thiểu trên log Var. Điểm nằm trên đường "
                       "Poisson là quá phân tán. Với counts UMI hợp lệ, kỳ vọng hầu hết feature nằm trên hoặc sát đường Poisson ở μ nhỏ "
                       "và cong lên theo μ²/θ ở μ lớn — cơ sở để chọn HVG bằng seurat_v3 trên counts."
                       + ("" if counts else " (Nguồn lognorm: không vẽ đường Poisson/NB vì không còn là số đếm.)"))

        # 2. tỷ lệ 0 theo trung bình
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
        for ax, mod in zip(axes, mods):
            g = feat[(feat.modality == mod) & (feat["mean"] > 0)].sort_values("mean")
            ax.scatter(g["mean"], g.zero_rate, s=4 if mod == "GEX" else 12, alpha=0.3 if mod == "GEX" else 0.7,
                       color=C_PTS, lw=0, label="quan sát")
            if counts:
                xs = np.logspace(np.log10(g["mean"].min()), np.log10(g["mean"].max()), 200)
                ax.plot(xs, np.exp(-xs), color=C_POIS, lw=2, ls="--", label="Poisson: e^(−μ)")
                ax.plot(xs, (1 + xs / theta[mod]) ** (-theta[mod]), color=C_NB, lw=2,
                        label=f"NB: (1 + μ/θ)^(−θ), θ = {theta[mod]:.3g}")
            ax.set(xscale="log", ylim=(-0.02, 1.02), xlabel="Trung bình μ (log)", ylabel="Tỷ lệ tế bào bằng 0", title=mod)
            ax.legend(loc="upper right", fontsize=9)
            ax.grid(alpha=0.3)
        fig.suptitle(f"Tỷ lệ 0 quan sát và kỳ vọng theo trung bình\n{tag}", fontsize=11)
        res.add_figure("zero_rate_vs_mean", fig,
                       "Mỗi điểm là một feature: trục ngang là trung bình (log), trục dọc là tỷ lệ tế bào bằng 0. Đường đứt đỏ cam là "
                       "kỳ vọng Poisson e^(−μ), đường xanh lá là kỳ vọng nhị thức âm với θ chung. Điểm nằm trên đường nghĩa là nhiều số 0 "
                       "hơn mô hình dự đoán. Với counts UMI, Poisson đánh giá thấp số 0 ở μ trung bình; một θ chung chỉ là tham chiếu thô "
                       "(gene có độ phân tán khác nhau), phép so sánh định lượng dùng θ_j riêng từng feature (cột excess_zero_nb_gene trong "
                       "per_feature_stats). Số 0 là quan sát hợp lệ, không phải dữ liệu thiếu."
                       + ("" if counts else " (Nguồn lognorm: chỉ vẽ quan sát.)"))

        # 3. histogram trung bình, SD, tỷ lệ 0
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        for r, mod in enumerate(mods):
            g = feat[feat.modality == mod]
            color = C_GEX if mod == "GEX" else C_ADT
            for c, (col, lab) in enumerate((("mean", "Trung bình"), ("sd", "Độ lệch chuẩn"), ("zero_rate", "Tỷ lệ 0"))):
                ax = axes[r, c]
                v = g[col].dropna().to_numpy()
                use_log = col != "zero_rate" and (v > 0).any() and (v >= 0).all()
                note = ""
                if use_log:
                    nz = int((v <= 0).sum())
                    v = v[v > 0]
                    bins = np.logspace(np.log10(v.min()), np.log10(v.max()) + 1e-9, 50)
                    ax.set_xscale("log")
                    note = f" (log; bỏ {nz} giá trị = 0)" if nz else " (log)"
                else:
                    bins = 50
                ax.hist(v, bins=bins, color=color, alpha=0.85, edgecolor="white", lw=0.3)
                ax.set(xlabel=lab + note, ylabel="Số feature", title=f"{mod}: {lab.lower()} ({len(g):,} feature)")
                ax.grid(alpha=0.3)
        fig.suptitle(f"Phân phối thống kê theo feature\n{tag}", fontsize=11)
        res.add_figure("feature_stat_histograms", fig,
                       "Histogram của trung bình, độ lệch chuẩn (trục log) và tỷ lệ 0 của từng feature, hàng trên GEX, hàng dưới ADT. "
                       "Đọc: vị trí và độ trải của mỗi phân phối. Kỳ vọng: trung bình GEX trải nhiều bậc độ lớn và tỷ lệ 0 GEX dồn về gần 1 "
                       "(ma trận rất thưa), còn ADT có trung bình cao hơn và tỷ lệ 0 thấp hơn hẳn do protein nền — vì vậy không gộp hai modality.")

        # 4. skewness
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
        for ax, mod in zip(axes, mods):
            sk = feat.loc[feat.modality == mod, "skewness"].dropna().to_numpy()
            neg = -np.geomspace(1, -sk.min() * 1.01, 30) if sk.min() < -1 else []
            bins = np.unique(np.r_[neg, np.linspace(-1, 1, 9), np.geomspace(1, max(sk.max(), 1) * 1.01, 30)])
            ax.hist(sk, bins=bins, color=C_GEX if mod == "GEX" else C_ADT, alpha=0.85, edgecolor="white", lw=0.3)
            ax.set_xscale("symlog", linthresh=1)
            ax.axvline(0, color="0.3", lw=1, ls=":")
            ax.set(xlabel="Skewness g₁ (trục symlog)", ylabel="Số feature",
                   title=f"{mod}: {len(sk):,} feature có skewness xác định")
            ax.grid(alpha=0.3)
        fig.suptitle(f"Phân phối skewness theo feature\n{tag}", fontsize=11)
        res.add_figure("skewness_distribution", fig,
                       "Histogram skewness g₁ của từng feature (trục symlog: tuyến tính trong [−1, 1], log ngoài khoảng đó; đường chấm là 0). "
                       "Kỳ vọng với counts: gần như mọi feature lệch phải (g₁ > 0), feature càng thưa càng lệch mạnh (tối đa ≈ √n khi chỉ "
                       "một tế bào khác 0) — lý do cần biến đổi log/CLR trước các mô hình giả định gần chuẩn.")

        # 5. top 30
        k = self.params["top_n"]
        fig, axes = plt.subplots(2, 2, figsize=(14, 0.3 * k * 2 + 3), layout="constrained")
        for r, mod in enumerate(mods):
            g = feat[feat.modality == mod]
            for c, (col, lab) in enumerate((("mean", "Trung bình"), ("dispersion_var_over_mean", "Độ phân tán Var/μ"))):
                ax = axes[r, c]
                t = g.nlargest(k, col)[::-1]
                ax.barh(t.feature, t[col], color=C_GEX if mod == "GEX" else C_ADT)
                ax.set_xscale("log")
                lo = t[col][t[col] > 0].min()
                ax.set_xlim(left=10 ** np.floor(np.log10(lo)) if np.isfinite(lo) else None)
                ax.set(xlabel=lab + (" (log; Poisson có Var/μ = 1)" if col != "mean" and counts else " (log)"), title=f"{mod}: top {len(t)} theo {lab[0].lower() + lab[1:]}")
                ax.tick_params(axis="y", labelsize=7.5)
                ax.grid(alpha=0.3, axis="x")
        fig.suptitle(f"Top {k} feature theo trung bình và theo độ phân tán\n{tag}", fontsize=11)
        res.add_figure("top_features", fig,
                       f"Top {k} feature có trung bình lớn nhất (cột trái) và có Var/μ lớn nhất (cột phải), hàng trên GEX, hàng dưới ADT; "
                       "trục ngang log. Kỳ vọng với dữ liệu hợp lệ: top trung bình GEX là các gene housekeeping/ribosome/ty thể và protein "
                       "biểu hiện rộng; top độ phân tán là marker đặc hiệu loại tế bào (ví dụ hemoglobin, immunoglobulin) với Var/μ ≫ 1.")
