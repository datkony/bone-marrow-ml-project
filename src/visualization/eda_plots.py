"""
Module eda_plots.py
Cung cấp toàn bộ các hàm vẽ biểu đồ trực quan hóa chuyên nghiệp đạt chuẩn xuất bản (fig01 đến fig15)
cho cả hai giai đoạn EDA (Mục 2.1 đến 2.7) của dự án BMMC CITE-seq.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import umap

# Thiết lập phong cách đồ thị chuẩn
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14
})


# ==============================================================================
# GIAI ĐOẠN 1 (MỤC 2.1): BIỂU ĐỒ TRỰC QUAN HÓA TOÀN CỤC (FIG 01 - FIG 05)
# ==============================================================================

def plot_cell_type_distribution(ct_df, save_path=None):
    """
    Biểu đồ phân bố 45 lớp tế bào, phân biệt tập 33 lớp chính (có ở >= 7 donor) và 12 lớp hiếm.
    """
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Sắp xếp theo số lượng giảm dần
    df_sorted = ct_df.sort_values("count", ascending=True).copy()
    
    colors = ["#2b5c8f" if is_main else "#d95f02" for is_main in df_sorted["is_main_33"]]
    
    bars = ax.barh(df_sorted["cell_type"], df_sorted["count"], color=colors, edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Số lượng tế bào (Tế bào / Lớp)", fontweight="bold")
    ax.set_ylabel("Loại tế bào (Cell Type)", fontweight="bold")
    ax.set_title(
        f"Phân bố 45 loại tế bào (Tổng N = {df_sorted['count'].sum():,} tế bào)\n"
        f"Xanh: 33 lớp chính (có ở ≥ 7 donor, N = {df_sorted[df_sorted['is_main_33']]['count'].sum():,}, "
        f"{df_sorted[df_sorted['is_main_33']]['count'].sum()/df_sorted['count'].sum()*100:.1f}%) | "
        f"Cam: 12 lớp đối chứng/hiếm",
        fontweight="bold", pad=15
    )
    
    # Thêm nhãn số lượng và phần trăm ở đầu mỗi thanh
    for bar in bars:
        width = bar.get_width()
        pct = (width / df_sorted['count'].sum()) * 100
        ax.text(width + 150, bar.get_y() + bar.get_height()/2, f"{int(width):,} ({pct:.2f}%)",
                va="center", ha="left", fontsize=9, color="#222222")
        
    ax.set_xlim(0, df_sorted["count"].max() * 1.22)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_donor_site_distribution(crosstab_ds, obs_df, save_path=None):
    """
    Biểu đồ phân bố tế bào theo DonorID, Site và ma trận nhiệt bảng chéo Donor x Site.
    """
    fig = plt.figure(figsize=(16, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.4])
    
    # 1. Phân bố theo Donor
    ax1 = fig.add_subplot(gs[0])
    donor_counts = obs_df["DonorID"].value_counts().sort_values(ascending=False)
    bars1 = ax1.bar([str(d) for d in donor_counts.index], donor_counts.values, color="#386cb0", edgecolor="black", linewidth=0.6)
    ax1.set_title("Số tế bào theo Người hiến (DonorID)\n(N = 9 người hiến)", fontweight="bold")
    ax1.set_xlabel("Donor ID", fontweight="bold")
    ax1.set_ylabel("Số lượng tế bào", fontweight="bold")
    ax1.tick_params(axis="x", rotation=45)
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 300, f"{int(h):,}", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, donor_counts.max() * 1.15)
    
    # 2. Phân bố theo Site
    ax2 = fig.add_subplot(gs[1])
    site_counts = obs_df["Site"].value_counts().sort_values(ascending=False)
    bars2 = ax2.bar(site_counts.index, site_counts.values, color="#7fc97f", edgecolor="black", linewidth=0.6)
    ax2.set_title("Số tế bào theo Địa điểm thu thập (Site)\n(N = 4 địa điểm)", fontweight="bold")
    ax2.set_xlabel("Site", fontweight="bold")
    ax2.set_ylabel("Số lượng tế bào", fontweight="bold")
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 600, f"{int(h):,}", ha="center", va="bottom", fontsize=9)
    ax2.set_ylim(0, site_counts.max() * 1.15)
    
    # 3. Heatmap Donor x Site
    ax3 = fig.add_subplot(gs[2])
    # Loại bỏ dòng/cột margin 'Total' nếu có
    ds_matrix = crosstab_ds.loc[[idx for idx in crosstab_ds.index if idx != "Total"],
                                [col for col in crosstab_ds.columns if col != "Total"]]
    sns.heatmap(ds_matrix, annot=True, fmt=",d", cmap="YlGnBu", cbar=True, ax=ax3, linewidths=0.5, linecolor="gray")
    ax3.set_title("Bảng chéo DonorID x Site (Cell counts)\nĐặc biệt: Donor 15078 xuất hiện ở cả 4 site", fontweight="bold")
    ax3.set_xlabel("Site", fontweight="bold")
    ax3.set_ylabel("Donor ID", fontweight="bold")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_celltype_by_donor_heatmap(crosstab_ctd, save_path=None):
    """
    Bản đồ nhiệt biểu diễn độ phủ và số lượng tế bào của từng loại tế bào qua 9 Donor.
    """
    fig, ax = plt.subplots(figsize=(14, 16))
    
    matrix = crosstab_ctd.loc[[idx for idx in crosstab_ctd.index if idx != "Total"],
                              [col for col in crosstab_ctd.columns if col != "Total"]].copy()
    
    # Đếm số donor có mặt
    presence_count = (matrix > 0).sum(axis=1)
    # Sắp xếp các lớp theo số donor có mặt và tổng số tế bào
    matrix["presence"] = presence_count
    matrix["total"] = matrix.sum(axis=1)
    matrix = matrix.sort_values(["presence", "total"], ascending=[False, False])
    matrix = matrix.drop(columns=["presence", "total"])
    
    sns.heatmap(matrix, annot=False, cmap="viridis", cbar_kws={'label': 'Số tế bào (Cell count)'}, ax=ax, linewidths=0.2)
    
    ax.set_title("Bản đồ nhiệt: Phân bố số lượng tế bào của 45 lớp theo từng Người hiến (DonorID)\n"
                 "(Làm rõ độ phủ lớp trên 9 người hiến để chọn tập 33 lớp chính)", fontweight="bold", pad=12)
    ax.set_xlabel("Donor ID", fontweight="bold")
    ax.set_ylabel("Loại tế bào (Cell Type)", fontweight="bold")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_sparsity_and_qc(obs_df, matrix_stats_df, save_path=None):
    """
    Biểu đồ thể hiện độ thưa (sparsity) và kiểm soát chất lượng (QC) RNA vs ADT.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Độ thưa toàn ma trận (%)
    ax1 = axes[0, 0]
    sub_df = matrix_stats_df.copy()
    bars = ax1.bar(sub_df["Phan_doan"], sub_df["Do_thua_Zero_Rate(%)"], color=["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"], edgecolor="black", linewidth=0.6)
    ax1.set_title("Tỷ lệ phần tử bằng 0 (Độ thưa - Sparsity %)", fontweight="bold")
    ax1.set_ylabel("Tỷ lệ giá trị 0 (%)", fontweight="bold")
    ax1.set_ylim(0, 105)
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax1.tick_params(axis="x", rotation=25)
    
    # 2. Phân bố tổng số UMI (Library Size)
    ax2 = axes[0, 1]
    if "GEX_n_genes_by_counts" in obs_df:
        sns.kdeplot(obs_df["GEX_n_genes_by_counts"], ax=ax2, color="#1f77b4", label="RNA: Số gene phát hiện", fill=True, alpha=0.3)
    ax2.set_title("Phân bố số gene phát hiện trên mỗi tế bào (RNA)", fontweight="bold")
    ax2.set_xlabel("Số gene phát hiện (n_genes)", fontweight="bold")
    ax2.set_ylabel("Mật độ (Density)", fontweight="bold")
    ax2.legend()
    
    # 3. Phân bố tổng UMI ADT
    ax3 = axes[1, 0]
    if "ADT_total_counts" in obs_df:
        sns.kdeplot(obs_df["ADT_total_counts"], ax=ax3, color="#ff7f0e", label="ADT: Tổng số đếm protein", fill=True, alpha=0.3)
    ax3.set_title("Phân bố tổng số đếm kháng thể (ADT total counts)", fontweight="bold")
    ax3.set_xlabel("Tổng UMI kháng thể / tế bào", fontweight="bold")
    ax3.set_ylabel("Mật độ (Density)", fontweight="bold")
    ax3.legend()
    
    # 4. Phân bố số kháng thể phát hiện
    ax4 = axes[1, 1]
    if "ADT_n_antibodies_by_counts" in obs_df:
        sns.histplot(obs_df["ADT_n_antibodies_by_counts"], ax=ax4, color="#2ca02c", bins=30, kde=True)
    ax4.set_title("Số lượng kháng thể phát hiện / tế bào (trên tổng 134 ADT)", fontweight="bold")
    ax4.set_xlabel("Số kháng thể phát hiện (>0 UMI)", fontweight="bold")
    ax4.set_ylabel("Số lượng tế bào", fontweight="bold")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_top_features(gex_feat_df, adt_feat_df, save_path=None):
    """
    Biểu đồ thể hiện top 15 gene RNA và top 15 protein ADT có biểu hiện trung bình cao nhất.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Top 15 RNA
    top_rna = gex_feat_df.sort_values("mean", ascending=False).head(15).iloc[::-1]
    ax1.barh(top_rna["feature_name"], top_rna["mean"], color="#1f77b4", edgecolor="black", linewidth=0.5)
    ax1.set_title("Top 15 Gene có biểu hiện trung bình cao nhất (RNA/GEX)", fontweight="bold")
    ax1.set_xlabel("Biểu hiện trung bình (Mean expression)", fontweight="bold")
    ax1.set_ylabel("Tên Gene", fontweight="bold")
    
    # Top 15 ADT
    top_adt = adt_feat_df.sort_values("mean", ascending=False).head(15).iloc[::-1]
    ax2.barh(top_adt["feature_name"], top_adt["mean"], color="#ff7f0e", edgecolor="black", linewidth=0.5)
    ax2.set_title("Top 15 Kháng thể có biểu hiện trung bình cao nhất (Protein/ADT)", fontweight="bold")
    ax2.set_xlabel("Biểu hiện trung bình (Mean expression)", fontweight="bold")
    ax2.set_ylabel("Tên Kháng thể", fontweight="bold")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


# ==============================================================================
# GIAI ĐOẠN 2 (MỤC 2.2 - 2.7): BIỂU ĐỒ CHUYÊN SÂU (FIG 06 - FIG 15)
# ==============================================================================

def plot_celltype_proportions_by_donor_site(ct_donor_pct, ct_site_pct, save_path=None):
    """
    Hình 6: Heatmap tỷ lệ cell_type bên trong từng Donor và từng Site (cột chuẩn hóa về 100%).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 14), gridspec_kw={'width_ratios': [1.2, 1]})
    
    # Heatmap Donor
    sns.heatmap(ct_donor_pct, cmap="YlGnBu", annot=False, cbar_kws={'label': 'Tỷ lệ trong Donor (%)'}, ax=ax1, linewidths=0.2)
    ax1.set_title("Tỷ lệ phân bố từng Cell Type trong mỗi Donor (Cột = 100%)\n(Nhận diện các lớp đặc thù theo Donor)", fontweight="bold")
    ax1.set_xlabel("Donor ID", fontweight="bold")
    ax1.set_ylabel("Loại tế bào (Cell Type)", fontweight="bold")
    
    # Heatmap Site
    sns.heatmap(ct_site_pct, cmap="YlOrRd", annot=False, cbar_kws={'label': 'Tỷ lệ trong Site (%)'}, ax=ax2, linewidths=0.2)
    ax2.set_title("Tỷ lệ phân bố từng Cell Type trong mỗi Site (Cột = 100%)\n(Nhận diện nguy cơ batch effect)", fontweight="bold")
    ax2.set_xlabel("Site", fontweight="bold")
    ax2.set_ylabel("")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_representative_feature_distributions(stats_df, save_path=None):
    """
    Hình 7: Biểu đồ so sánh độ lệch (skewness) và tỷ lệ zero rate giữa Raw counts và Log1p counts.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # 1. So sánh Skewness
    pivot_skew = stats_df.pivot(index="feature_label", columns="scale", values="skewness").reset_index()
    x = np.arange(len(pivot_skew))
    width = 0.35
    
    ax1.bar(x - width/2, pivot_skew["Raw Counts"], width, label="Raw Counts (Lệch cực mạnh)", color="#d95f02", edgecolor="black", linewidth=0.5)
    ax1.bar(x + width/2, pivot_skew["Log1p Counts"], width, label="Log1p Counts (Giảm lệch)", color="#2b5c8f", edgecolor="black", linewidth=0.5)
    ax1.set_title("Độ lệch (Skewness) trước và sau Log1p Transformation\n(Cho thấy Log1p kéo giảm đuôi dài phân phối)", fontweight="bold")
    ax1.set_xlabel("Đặc trưng đại diện (Genes & ADTs)", fontweight="bold")
    ax1.set_ylabel("Hệ số Skewness", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pivot_skew["feature_label"], rotation=45, ha="right")
    ax1.legend()
    
    # 2. Zero rate %
    raw_sub = stats_df[stats_df["scale"] == "Raw Counts"].sort_values("zero_rate_pct", ascending=False)
    colors = ["#1f77b4" if m == "RNA" else "#ff7f0e" for m in raw_sub["modality"]]
    
    ax2.bar(raw_sub["feature_label"], raw_sub["zero_rate_pct"], color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_title("Tỷ lệ giá trị 0 (Zero Rate %) của các đặc trưng đại diện\n(Xanh: RNA gene | Cam: ADT protein)", fontweight="bold")
    ax2.set_xlabel("Đặc trưng đại diện", fontweight="bold")
    ax2.set_ylabel("Tỷ lệ giá trị 0 (%)", fontweight="bold")
    ax2.tick_params(axis="x", rotation=45)
    ax2.set_ylim(0, 105)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_feature_correlation_heatmap(corr_matrix, save_path=None):
    """
    Hình 8: Heatmap tương quan Pearson giữa các đặc trưng đại diện (Intra & Inter-modality).
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(
        corr_matrix, mask=mask, cmap=cmap, vmin=-0.4, vmax=0.8, center=0,
        annot=True, fmt=".2f", square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax
    )
    ax.set_title("Ma trận tương quan Pearson giữa các đặc trưng đại diện\n(Khẳng định vi phạm giả định độc lập của GaussianNB & đa cộng tuyến ở Linear models)", fontweight="bold", pad=15)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_pca_train_scatter_by_metadata(pca_df, evr, save_path=None):
    """
    Hình 9: Scatter plot PCA (PC1 vs PC2) tô màu theo cell_type, DonorID và Site trên tập train.
    """
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    
    pc1_evr = evr[0] * 100.0
    pc2_evr = evr[1] * 100.0
    
    # 1. Tô màu cell_type (lấy 10 lớp lớn nhất để legend không tràn)
    ax1 = axes[0]
    top_cts = pca_df["cell_type"].value_counts().head(10).index
    df_plot1 = pca_df.copy()
    df_plot1["cell_type_display"] = df_plot1["cell_type"].apply(lambda x: x if x in top_cts else "Others")
    
    sns.scatterplot(
        data=df_plot1, x="PC1", y="PC2", hue="cell_type_display",
        palette="tab10", alpha=0.6, s=15, ax=ax1
    )
    ax1.set_title(f"PCA Tô màu theo Loại tế bào (Top 10 cell types)\n(PC1: {pc1_evr:.2f}%, PC2: {pc2_evr:.2f}%)", fontweight="bold")
    ax1.set_xlabel(f"PC1 ({pc1_evr:.2f}%)", fontweight="bold")
    ax1.set_ylabel(f"PC2 ({pc2_evr:.2f}%)", fontweight="bold")
    ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Cell Type", markerscale=2)
    
    # 2. Tô màu DonorID
    ax2 = axes[1]
    sns.scatterplot(
        data=pca_df, x="PC1", y="PC2", hue="DonorID",
        palette="Set1", alpha=0.6, s=15, ax=ax2
    )
    ax2.set_title("PCA Tô màu theo Người hiến (DonorID)\n(Đánh giá mức độ hòa trộn donor trong train)", fontweight="bold")
    ax2.set_xlabel(f"PC1 ({pc1_evr:.2f}%)", fontweight="bold")
    ax2.set_ylabel(f"PC2 ({pc2_evr:.2f}%)", fontweight="bold")
    ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Donor", markerscale=2)
    
    # 3. Tô màu Site
    ax3 = axes[2]
    sns.scatterplot(
        data=pca_df, x="PC1", y="PC2", hue="Site",
        palette="Dark2", alpha=0.6, s=15, ax=ax3
    )
    ax3.set_title("PCA Tô màu theo Địa điểm thu thập (Site)\n(Đánh giá mức độ tách biệt kỹ thuật)", fontweight="bold")
    ax3.set_xlabel(f"PC1 ({pc1_evr:.2f}%)", fontweight="bold")
    ax3.set_ylabel(f"PC2 ({pc2_evr:.2f}%)", fontweight="bold")
    ax3.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Site", markerscale=2)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_umap_train_scatter(pca_df, seed=42, save_path=None):
    """
    Hình 10: UMAP bổ trợ trên không gian PCA (PC1-PC20) tô màu theo cell_type và DonorID.
    Kèm ghi chú rõ về giới hạn diễn giải.
    """
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=seed)
    # Lấy mẫu 3000 tế bào để vẽ UMAP nhanh
    sample_df = pca_df.sample(min(3000, len(pca_df)), random_state=seed).copy()
    X_pca = sample_df[["PC1", "PC2", "PC3"]].values
    
    embedding = reducer.fit_transform(X_pca)
    sample_df["UMAP1"] = embedding[:, 0]
    sample_df["UMAP2"] = embedding[:, 1]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    top_cts = sample_df["cell_type"].value_counts().head(8).index
    sample_df["ct_display"] = sample_df["cell_type"].apply(lambda x: x if x in top_cts else "Others")
    
    sns.scatterplot(data=sample_df, x="UMAP1", y="UMAP2", hue="ct_display", palette="tab10", alpha=0.7, s=20, ax=ax1)
    ax1.set_title("UMAP Chiếu Cấu trúc Phi tuyến (Tô màu theo Cell Type)\n*Lưu ý: Chỉ dùng trực quan hóa bổ trợ, khoảng cách toàn cục không bảo tồn", fontweight="bold")
    ax1.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Cell Type", markerscale=2)
    
    sns.scatterplot(data=sample_df, x="UMAP1", y="UMAP2", hue="DonorID", palette="Set1", alpha=0.7, s=20, ax=ax2)
    ax2.set_title("UMAP Tô màu theo DonorID\n(Quan sát mức độ hòa lẫn các mẫu)", fontweight="bold")
    ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="Donor", markerscale=2)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_pca_cumulative_evr(cum_evr, evr_thresholds, save_path=None):
    """
    Hình 11: Biểu đồ Cumulative Explained Variance Ratio (EVR) với các ngưỡng 50%, 70%, 80%, 90%, 95%.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    pcs = np.arange(1, len(cum_evr) + 1)
    ax.plot(pcs, cum_evr * 100.0, marker="o", markersize=3, color="#1f77b4", linewidth=2, label="Cumulative EVR (%)")
    
    # Vẽ các đường ngưỡng
    colors = ["#2ca02c", "#bcbd22", "#ff7f0e", "#d62728"]
    thresholds = [0.50, 0.70, 0.80, 0.90]
    
    for th, color in zip(thresholds, colors):
        n_pc = evr_thresholds[f"EVR_{int(th*100)}%"]
        if isinstance(n_pc, int):
            ax.axhline(th * 100.0, color=color, linestyle="--", alpha=0.7, label=f"{int(th*100)}% EVR ({n_pc} PCs)")
            ax.axvline(n_pc, color=color, linestyle=":", alpha=0.7)
            
    ax.set_title("Phương sai Giải thích Tích lũy (Cumulative EVR) theo Số Thành phần Chính (PCA)\n(Căn cứ toán học lựa chọn số chiều cho downstream models)", fontweight="bold", pad=12)
    ax.set_xlabel("Số lượng Thành phần Chính (Number of PCs)", fontweight="bold")
    ax.set_ylabel("Phương sai Giải thích Tích lũy (%)", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xlim(1, len(cum_evr))
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_distance_and_knn_purity(distances_sample, purity_df, save_path=None):
    """
    Hình 12: Phân phối khoảng cách tế bào và Neighborhood Label Purity theo k.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Phân phối khoảng cách tới láng giềng gần nhất (1-NN distance)
    sns.histplot(distances_sample, bins=40, kde=True, color="#386cb0", ax=ax1)
    ax1.set_title("Phân phối khoảng cách Euclidean tới 1-Nearest Neighbor\n(Đánh giá độ dày đặc và độ phân biệt khoảng cách)", fontweight="bold")
    ax1.set_xlabel("Khoảng cách Euclidean (PCA space)", fontweight="bold")
    ax1.set_ylabel("Số lượng tế bào", fontweight="bold")
    
    # 2. Neighborhood Purity theo k
    bars = ax2.bar(
        [f"k={k}" for k in purity_df["k_neighbors"]],
        purity_df["mean_label_purity"] * 100.0,
        yerr=purity_df["std_label_purity"] * 100.0,
        color="#7fc97f", edgecolor="black", linewidth=0.6, capsize=5
    )
    ax2.set_title("Độ thuần nhãn láng giềng (Neighborhood Label Purity %) theo k\n(Tỷ lệ láng giềng thuộc cùng loại tế bào)", fontweight="bold")
    ax2.set_xlabel("Số lượng láng giềng (k)", fontweight="bold")
    ax2.set_ylabel("Độ thuần nhãn trung bình (%)", fontweight="bold")
    ax2.set_ylim(0, 100)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontweight="bold")
        
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_kmeans_evaluation(kmeans_df, save_path=None):
    """
    Hình 13: Đánh giá K-Means qua Elbow Inertia, Silhouette Score và ARI so với Cell Type.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Elbow Inertia
    ax1.plot(kmeans_df["k_clusters"], kmeans_df["inertia"], marker="o", color="#e41a1c", linewidth=2)
    ax1.set_title("Biểu đồ Elbow: Inertia (SSE) theo k\n(Không có điểm gãy sắc nét -> Cụm phức tạp)", fontweight="bold")
    ax1.set_xlabel("Số cụm (k)", fontweight="bold")
    ax1.set_ylabel("Inertia (Tổng bình phương khoảng cách)", fontweight="bold")
    
    # 2. Silhouette Score
    ax2.plot(kmeans_df["k_clusters"], kmeans_df["silhouette_score"], marker="s", color="#377eb8", linewidth=2)
    ax2.set_title("Chỉ số Silhouette Score theo k\n(Điểm thấp chứng minh cụm chồng lấn cao)", fontweight="bold")
    ax2.set_xlabel("Số cụm (k)", fontweight="bold")
    ax2.set_ylabel("Silhouette Score", fontweight="bold")
    
    # 3. ARI & NMI vs Cell Type
    ax3.plot(kmeans_df["k_clusters"], kmeans_df["ari_vs_celltype"], marker="^", color="#4daf4a", linewidth=2, label="ARI")
    ax3.plot(kmeans_df["k_clusters"], kmeans_df["nmi_vs_celltype"], marker="v", color="#984ea3", linewidth=2, label="NMI")
    ax3.set_title("Mức độ trùng khớp cụm với Cell Type (ARI & NMI)\n(Cụm K-Means không hoàn toàn trùng với nhãn sinh học)", fontweight="bold")
    ax3.set_xlabel("Số cụm (k)", fontweight="bold")
    ax3.set_ylabel("Chỉ số tương đồng", fontweight="bold")
    ax3.legend()
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_dbscan_k_distance(k_dist_5, save_path=None):
    """
    Hình 14: Biểu đồ k-distance plot (k=5) xác định ngưỡng eps cho DBSCAN.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(k_dist_5))
    ax.plot(x, k_dist_5, color="#ff7f00", linewidth=2)
    ax.axhline(3.5, color="red", linestyle="--", label="Ngưỡng eps khuyến nghị (~3.5)")
    
    ax.set_title("Biểu đồ k-Distance Plot (k=5) xác định bán kính láng giềng (eps) cho DBSCAN\n(Điểm uốn elbow biểu thị sự chuyển tiếp sang mật độ thưa)", fontweight="bold", pad=12)
    ax.set_xlabel("Các điểm dữ liệu (đã sắp xếp theo khoảng cách tăng dần)", fontweight="bold")
    ax.set_ylabel("Khoảng cách tới 5th-Nearest Neighbor", fontweight="bold")
    ax.legend()
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_rna_adt_marker_concordance(paired_data, concordance_df, save_path=None):
    """
    Hình 15: Scatter / Hexbin tương quan cặp marker sinh học RNA vs ADT.
    """
    pairs_to_plot = list(paired_data.keys())[:4]  # Vẽ 4 cặp tiêu biểu
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for i, pair_name in enumerate(pairs_to_plot):
        ax = axes[i]
        g_log, a_log = paired_data[pair_name]
        
        # Lấy chỉ số tương quan
        sub_info = concordance_df[concordance_df["marker_pair"] == pair_name].iloc[0]
        r_p = sub_info["pearson_r"]
        r_s = sub_info["spearman_rho"]
        
        hb = ax.hexbin(g_log, a_log, gridsize=35, cmap="Blues", mincnt=1, bins="log")
        ax.set_title(f"{pair_name}\n(Pearson r = {r_p:.3f}, Spearman rho = {r_s:.3f})", fontweight="bold")
        ax.set_xlabel(f"RNA log1p ({sub_info['gene_name']})", fontweight="bold")
        ax.set_ylabel(f"ADT log1p ({sub_info['adt_name']})", fontweight="bold")
        cb = fig.colorbar(hb, ax=ax)
        cb.set_label("Log10(Số lượng tế bào)")
        
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
