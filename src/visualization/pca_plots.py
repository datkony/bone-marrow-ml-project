"""
Module pca_plots.py
Hàm vẽ đồ thị PCA: Scree plot, Cumulative EVR curve, Scatter PC1-PC4.
Chuẩn xuất bản: 300 DPI, đầy đủ nhãn, chú giải ngưỡng EVR.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.titlesize": 14,
})


def plot_scree_and_evr(
    pca_preprocessor,
    max_pcs: int = 100,
    save_dir: str = "results/figures"
) -> plt.Figure:
    """
    Hình 16 (fig16): Scree plot (Explained Variance Ratio từng PC)
                     + Cumulative EVR curve với các đường kẻ ngưỡng.

    Tham số:
        pca_preprocessor : PCAPreprocessor đã được fit
        max_pcs : Số PC hiển thị tối đa (mặc định 100)
        save_dir : Thư mục lưu hình
    """
    evr       = pca_preprocessor.pca_.explained_variance_ratio_
    cum_evr   = pca_preprocessor.cumulative_evr_
    thr_map   = pca_preprocessor.evr_threshold_map_
    thr_target = pca_preprocessor.evr_target
    n_total   = len(evr)
    n_show    = min(max_pcs, n_total)
    pcs       = np.arange(1, n_show + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Phân tích PCA – Phổ phương sai ({n_total} PCs, dữ liệu: RNA {pca_preprocessor.n_features_in_} chiều)",
        fontweight="bold", y=1.01
    )

    # -- Subplot 1: Scree plot --
    ax1.bar(pcs, evr[:n_show] * 100, color="#2b5c8f", alpha=0.75, width=0.85)
    ax1.set_xlabel("Thành phần chính (PC)", fontweight="bold")
    ax1.set_ylabel("Phương sai giải thích (%)", fontweight="bold")
    ax1.set_title("Scree Plot – EVR từng PC", fontweight="bold")
    ax1.set_xlim(0.5, n_show + 0.5)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))

    # Đánh dấu PC đầu tiên
    ax1.annotate(
        f"PC1: {evr[0]*100:.2f}%",
        xy=(1, evr[0] * 100), xytext=(min(10, n_show // 2), evr[0] * 100 * 0.85),
        fontsize=9, color="#2b5c8f",
        arrowprops=dict(arrowstyle="->", color="#2b5c8f", lw=1.2)
    )

    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # -- Subplot 2: Cumulative EVR --
    colors_thr = {0.80: "#d95f02", 0.90: "#2b5c8f", 0.95: "#7b2d8b"}
    ax2.plot(pcs, cum_evr[:n_show] * 100, color="#1a1a2e", linewidth=2.5, label="Cumulative EVR")

    for thr, n_pcs in sorted(thr_map.items()):
        col = colors_thr.get(thr, "gray")
        marker = "o" if thr == thr_target else "s"
        label_thr = f"{thr*100:.0f}% → {n_pcs} PCs"
        if n_pcs <= n_show:
            ax2.axvline(x=n_pcs, color=col, linestyle="--", linewidth=1.5, alpha=0.9)
            ax2.axhline(y=thr * 100, color=col, linestyle=":", linewidth=1.2, alpha=0.7)
            ax2.scatter(n_pcs, cum_evr[n_pcs - 1] * 100,
                        color=col, s=80, zorder=5, marker=marker)
        ax2.plot([], [], color=col, linestyle="--", linewidth=1.5,
                 marker=marker, label=label_thr)

    ax2.set_xlabel("Số thành phần chính (PC)", fontweight="bold")
    ax2.set_ylabel("Phương sai tích lũy giải thích (%)", fontweight="bold")
    ax2.set_title("Cumulative Explained Variance Ratio (EVR)", fontweight="bold")
    ax2.set_xlim(0, n_show + 1)
    ax2.set_ylim(0, 102)
    ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "fig16_pca_scree_and_evr.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f" -> Đã lưu: {path}")
    return fig


def plot_pca_scatter_pairs(
    pca_df: pd.DataFrame,
    evr: np.ndarray,
    n_pcs: int = 4,
    color_by: list = None,
    save_dir: str = "results/figures"
) -> plt.Figure:
    """
    Hình 17 (fig17): Scatter plot 6 cặp trong 4 PC đầu,
    tô màu theo cell_type, DonorID và Site.

    pca_df: DataFrame cột PC1, PC2, ... + cell_type, DonorID, Site
    """
    color_by = color_by or ["cell_type", "DonorID", "Site"]
    pairs = [(i, j) for i in range(1, n_pcs + 1) for j in range(i + 1, n_pcs + 1)]
    n_pairs = len(pairs)
    n_cols_meta = len(color_by)

    fig, axes = plt.subplots(
        n_pairs, n_cols_meta,
        figsize=(5 * n_cols_meta, 4 * n_pairs),
        squeeze=False
    )
    fig.suptitle(
        f"PCA Scatter Plots (PC1–PC{n_pcs}) – Tô màu theo cell_type / DonorID / Site\n"
        f"(Tập Train, {len(pca_df):,} tế bào)",
        fontweight="bold", y=1.0
    )

    palette_ct  = "tab20"
    palette_don = "Set1"
    palette_site = "Set2"
    palettes = {
        "cell_type": palette_ct,
        "DonorID":   palette_don,
        "Site":      palette_site
    }

    for row_idx, (pc_a, pc_b) in enumerate(pairs):
        xa = f"PC{pc_a}"
        xb = f"PC{pc_b}"
        pc_a_evr = evr[pc_a - 1] * 100
        pc_b_evr = evr[pc_b - 1] * 100

        for col_idx, meta_col in enumerate(color_by):
            ax = axes[row_idx][col_idx]
            palette = palettes.get(meta_col, "tab10")
            categories = pca_df[meta_col].unique()
            palette_colors = sns.color_palette(palette, n_colors=len(categories))
            color_map = dict(zip(sorted(categories), palette_colors))

            for cat in sorted(categories):
                mask_cat = pca_df[meta_col] == cat
                sub = pca_df[mask_cat]
                ax.scatter(
                    sub[xa], sub[xb],
                    s=1.5, alpha=0.4,
                    color=color_map[cat], label=str(cat)
                )

            ax.set_xlabel(f"{xa} ({pc_a_evr:.2f}%)", fontsize=9)
            ax.set_ylabel(f"{xb} ({pc_b_evr:.2f}%)", fontsize=9)
            ax.set_title(f"{xa} vs {xb} – {meta_col}", fontsize=10, fontweight="bold")

            if meta_col != "cell_type" or len(categories) <= 15:
                legend = ax.legend(
                    markerscale=4, fontsize=7,
                    loc="upper right", framealpha=0.6,
                    ncol=2 if len(categories) > 10 else 1
                )

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "fig17_pca_scatter_pairs.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f" -> Đã lưu: {path}")
    return fig


def plot_dt_gnb_comparison(
    summary_df: pd.DataFrame,
    save_dir: str = "results/figures"
) -> plt.Figure:
    """
    Hình 18 (fig18): Grouped bar chart so sánh Macro-F1 của DT và GNB
    theo split (train/val) và biểu diễn (raw/pca/...).
    """
    models = summary_df["model"].unique()
    splits = ["train", "val"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle("So sánh Decision Tree và GaussianNB – Metric Phân loại", fontweight="bold")

    metrics = [("macro_f1", "Macro-F1"), ("accuracy", "Accuracy")]
    colors = {"DecisionTree": "#2b5c8f", "GaussianNB": "#d95f02"}

    for ax_idx, (metric_col, metric_label) in enumerate(metrics):
        ax = axes[ax_idx]
        x = np.arange(len(splits))
        width = 0.35

        for i, model in enumerate(models):
            values = []
            for split in splits:
                row = summary_df[(summary_df["model"] == model) & (summary_df["split"] == split)]
                values.append(float(row[metric_col].values[0]) if len(row) > 0 else 0.0)
            offset = (i - len(models) / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width * 0.9, label=model,
                          color=colors.get(model, "gray"), alpha=0.85, edgecolor="black", linewidth=0.5)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in splits])
        ax.set_ylabel(metric_label, fontweight="bold")
        ax.set_title(f"{metric_label} theo Split", fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "fig18_dt_gnb_comparison.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        print(f" -> Đã lưu: {path}")
    return fig
