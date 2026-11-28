"""
Module eda_plots.py
Cung cấp các hàm vẽ biểu đồ trực quan hóa chuyên nghiệp cho bước EDA dữ liệu Single-Cell CITE-seq.
Mọi biểu đồ đều có tiêu đề, đơn vị, nhãn trục và chú giải số lượng mẫu (N, P) rõ ràng.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Thiết lập phong cách đồ thị chuẩn
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "figure.titlesize": 14
})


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
