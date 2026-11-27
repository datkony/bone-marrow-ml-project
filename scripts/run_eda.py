"""
Kịch bản tự động hóa EDA (run_eda.py)
Thực hiện toàn bộ các bước kiểm tra, tính toán thống kê và trực quan hóa cho dữ liệu BMMC CITE-seq.
Xuất kết quả đầy đủ vào results/tables/ và results/figures/.
"""

import os
import sys
import time
import yaml
import numpy as np
import pandas as pd
import anndata as ad

# Đảm bảo đường dẫn root nằm trong sys.path để import từ src
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.eda_tools import (
    audit_metadata, 
    compute_categorical_summary, 
    compute_sparse_matrix_statistics,
    compute_feature_level_statistics
)
from src.visualization.eda_plots import (
    plot_cell_type_distribution,
    plot_donor_site_distribution,
    plot_celltype_by_donor_heatmap,
    plot_sparsity_and_qc,
    plot_top_features
)


def main():
    start_time = time.time()
    print("=================================================================")
    print(" BẮT ĐẦU QUY TRÌNH KHÁM PHÁ VÀ THỐNG KÊ DỮ LIỆU (EDA GIAI ĐOẠN 1)")
    print("=================================================================")

    # 1. Đọc file cấu hình
    config_path = os.path.join(PROJECT_ROOT, "configs", "data.yml")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    raw_path = os.path.join(PROJECT_ROOT, cfg["raw_path"])
    fig_dir = os.path.join(PROJECT_ROOT, cfg["figures_dir"])
    tab_dir = os.path.join(PROJECT_ROOT, cfg["tables_dir"])

    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    print(f"[1/6] Đang đọc file AnnData từ: {raw_path}")
    adata = ad.read_h5ad(raw_path)
    print(f" -> Kích thước dữ liệu: {adata.shape[0]:,} tế bào x {adata.shape[1]:,} đặc trưng.")

    # 2. Kiểm tra tổng quan metadata
    print("[2/6] Đang kiểm tra tính toàn vẹn và lập bảng tổng quan...")
    overview_df = audit_metadata(adata)
    overview_tab_path = os.path.join(tab_dir, "tab01_data_overview.csv")
    overview_df.to_csv(overview_tab_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {overview_tab_path}")

    # 3. Phân bố các biến phân loại và bảng chéo
    print("[3/6] Đang tính toán phân bố biến phân loại và bảng chéo...")
    cat_summary = compute_categorical_summary(adata)

    ct_dist_path = os.path.join(tab_dir, "tab02_cell_type_distribution.csv")
    cat_summary["cell_type_dist"].to_csv(ct_dist_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {ct_dist_path}")

    ds_cross_path = os.path.join(tab_dir, "tab03_donor_site_crosstab.csv")
    cat_summary["crosstab_donor_site"].to_csv(ds_cross_path, encoding="utf-8-sig")
    print(f" -> Đã lưu: {ds_cross_path}")

    ctd_cross_path = os.path.join(tab_dir, "tab04_celltype_donor_crosstab.csv")
    cat_summary["crosstab_ct_donor"].to_csv(ctd_cross_path, encoding="utf-8-sig")
    print(f" -> Đã lưu: {ctd_cross_path}")

    cts_cross_path = os.path.join(tab_dir, "tab05_celltype_site_crosstab.csv")
    cat_summary["crosstab_ct_site"].to_csv(cts_cross_path, encoding="utf-8-sig")
    print(f" -> Đã lưu: {cts_cross_path}")

    # 4. Thống kê toàn ma trận và độ thưa (X và counts cho RNA và ADT)
    print("[4/6] Đang tính toán thống kê ma trận và độ thưa cho RNA và ADT (trên cả X và counts)...")
    gex_idx = np.where(adata.var["feature_types"] == "GEX")[0]
    adt_idx = np.where(adata.var["feature_types"] == "ADT")[0]

    X_csr = adata.X.tocsr()
    counts_csr = adata.layers["counts"].tocsr()

    X_gex = X_csr[:, gex_idx]
    X_adt = X_csr[:, adt_idx]
    counts_gex = counts_csr[:, gex_idx]
    counts_adt = counts_csr[:, adt_idx]

    stat_records = [
        compute_sparse_matrix_statistics(X_gex, "RNA_X (Log-Normalized)"),
        compute_sparse_matrix_statistics(X_adt, "ADT_X (Processed)"),
        compute_sparse_matrix_statistics(counts_gex, "RNA_counts (Raw UMI)"),
        compute_sparse_matrix_statistics(counts_adt, "ADT_counts (Raw UMI)")
    ]

    matrix_stats_df = pd.DataFrame(stat_records)
    mat_stats_path = os.path.join(tab_dir, "tab06_matrix_overall_statistics.csv")
    matrix_stats_df.to_csv(mat_stats_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {mat_stats_path}")

    # 5. Thống kê cấp đặc trưng
    print("[5/6] Đang tính thống kê cấp đặc trưng (mean, variance, max, zero rate)...")
    gex_names = adata.var_names[gex_idx]
    adt_names = adata.var_names[adt_idx]

    gex_feat_df = compute_feature_level_statistics(X_gex, gex_names, "GEX")
    adt_feat_df = compute_feature_level_statistics(X_adt, adt_names, "ADT")

    feat_stats_df = pd.concat([gex_feat_df, adt_feat_df], ignore_index=True)
    feat_stats_path = os.path.join(tab_dir, "tab07_feature_summary_statistics.csv")
    feat_stats_df.to_csv(feat_stats_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {feat_stats_path}")

    top_rna = gex_feat_df.sort_values("mean", ascending=False).head(50)
    top_adt = adt_feat_df.sort_values("mean", ascending=False).head(50)
    top_feats = pd.concat([top_rna, top_adt], ignore_index=True)
    top_feats_path = os.path.join(tab_dir, "tab08_top_variable_features.csv")
    top_feats.to_csv(top_feats_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {top_feats_path}")

    # 6. Trực quan hóa bộ hình phiên bản 1
    print("[6/6] Đang vẽ và lưu bộ hình trực quan hóa phiên bản 1...")
    
    fig1_path = os.path.join(fig_dir, "fig01_cell_type_distribution.png")
    plot_cell_type_distribution(cat_summary["cell_type_dist"], fig1_path)
    print(f" -> Đã lưu: {fig1_path}")

    fig2_path = os.path.join(fig_dir, "fig02_donor_site_distribution.png")
    plot_donor_site_distribution(cat_summary["crosstab_donor_site"], adata.obs, fig2_path)
    print(f" -> Đã lưu: {fig2_path}")

    fig3_path = os.path.join(fig_dir, "fig03_celltype_by_donor_heatmap.png")
    plot_celltype_by_donor_heatmap(cat_summary["crosstab_ct_donor"], fig3_path)
    print(f" -> Đã lưu: {fig3_path}")

    fig4_path = os.path.join(fig_dir, "fig04_sparsity_and_qc.png")
    plot_sparsity_and_qc(adata.obs, matrix_stats_df, fig4_path)
    print(f" -> Đã lưu: {fig4_path}")

    fig5_path = os.path.join(fig_dir, "fig05_top_features.png")
    plot_top_features(gex_feat_df, adt_feat_df, fig5_path)
    print(f" -> Đã lưu: {fig5_path}")

    elapsed = time.time() - start_time
    print(f"\n HOÀN THÀNH TOÀN BỘ EDA TRONG {elapsed:.2f} GIÂY!")
    print("=================================================================")


if __name__ == "__main__":
    main()
