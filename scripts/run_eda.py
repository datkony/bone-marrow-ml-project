"""
Kịch bản tự động hóa EDA toàn diện (run_eda.py)
Tích hợp trọn vẹn cả hai giai đoạn phân tích:
- PHẦN I (Mục 2.1): Khám phá toàn cục & Kiểm toán dữ liệu (tab01 - tab08, fig01 - fig05).
- PHẦN II (Mục 2.2 - 2.7): Phân tích bổ sung EDA chuyên sâu trên 7 train donors (tab09 - tab21, fig06 - fig15).

Hỗ trợ tùy chọn dòng lệnh:
    python scripts/run_eda.py                # Chạy toàn bộ 2.1 đến 2.7 (mặc định)
    python scripts/run_eda.py --phase 1      # Chỉ chạy Giai đoạn 1 (Mục 2.1)
    python scripts/run_eda.py --phase 2      # Chỉ chạy Giai đoạn 2 (Mục 2.2 - 2.7)
"""

import os
import sys
import time
import argparse
import yaml
import numpy as np
import pandas as pd
import anndata as ad

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Toàn bộ hàm tính toán dữ liệu (2.1 đến 2.7) từ src.data.eda_tools
from src.data.eda_tools import (
    audit_metadata, 
    compute_categorical_summary, 
    compute_sparse_matrix_statistics,
    compute_feature_level_statistics,
    TRAIN_DONORS,
    VAL_DONOR,
    TEST_DONOR,
    analyze_train_class_distribution,
    check_cv_and_splitting_feasibility,
    select_representative_features,
    compute_representative_feature_stats,
    compute_feature_correlations,
    run_pca_and_pilot_classification,
    analyze_matrix_complexity_and_resources,
    analyze_neighborhood_and_clustering,
    audit_totalvi_readiness
)

# Toàn bộ hàm vẽ biểu đồ (fig01 đến fig15) từ src.visualization.eda_plots
from src.visualization.eda_plots import (
    plot_cell_type_distribution,
    plot_donor_site_distribution,
    plot_celltype_by_donor_heatmap,
    plot_sparsity_and_qc,
    plot_top_features,
    plot_celltype_proportions_by_donor_site,
    plot_representative_feature_distributions,
    plot_feature_correlation_heatmap,
    plot_pca_train_scatter_by_metadata,
    plot_umap_train_scatter,
    plot_pca_cumulative_evr,
    plot_distance_and_knn_purity,
    plot_kmeans_evaluation,
    plot_dbscan_k_distance,
    plot_rna_adt_marker_concordance
)


def run_phase1_audit(adata: ad.AnnData, tab_dir: str, fig_dir: str):
    """Thực thi Giai đoạn 1: Kiểm toán dữ liệu và thống kê toàn cục (Mục 2.1)."""
    p1_start = time.time()
    print("\n" + "=" * 70)
    print(" >>> BẮT ĐẦU PHẦN I: KHÁM PHÁ TOÀN CỤC & KIỂM TOÁN DỮ LIỆU (MỤC 2.1)")
    print("=" * 70)

    # 1. Kiểm tra tổng quan metadata
    print("\n[P1 - 1/5] Kiểm tra tính toàn vẹn và lập bảng tổng quan...")
    overview_df = audit_metadata(adata)
    overview_tab_path = os.path.join(tab_dir, "tab01_data_overview.csv")
    overview_df.to_csv(overview_tab_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {overview_tab_path}")

    # 2. Phân bố các biến phân loại và bảng chéo
    print("[P1 - 2/5] Tính toán phân bố biến phân loại và bảng chéo...")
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

    # 3. Thống kê toàn ma trận và độ thưa
    print("[P1 - 3/5] Tính toán thống kê ma trận và độ thưa cho RNA và ADT...")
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

    # 4. Thống kê cấp đặc trưng
    print("[P1 - 4/5] Tính thống kê cấp đặc trưng (mean, variance, max, zero rate)...")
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

    # 5. Trực quan hóa bộ hình phiên bản 1 (fig01 - fig05)
    print("[P1 - 5/5] Vẽ và lưu bộ hình trực quan hóa Giai đoạn 1...")
    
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

    p1_elapsed = time.time() - p1_start
    print(f" ✓ HOÀN THÀNH PHẦN I TRONG {p1_elapsed:.2f} GIÂY!")


def run_phase2_supplementary(adata: ad.AnnData, tab_dir: str, fig_dir: str):
    """Thực thi Giai đoạn 2: Phân tích bổ sung chuyên sâu trên 7 train donors (Mục 2.2 - 2.7)."""
    p2_start = time.time()
    print("\n" + "=" * 70)
    print(" >>> BẮT ĐẦU PHẦN II: PHÂN TÍCH BỔ SUNG EDA CHUYÊN SÂU (MỤC 2.2 – 2.7)")
    print("=" * 70)

    train_mask = adata.obs["DonorID"].isin(TRAIN_DONORS).values
    print(f" -> Tập Train: {train_mask.sum():,} tế bào thuộc 7 donors ({', '.join(map(str, TRAIN_DONORS))}).")

    # -------------------------------------------------------------------------
    # 2.2: Phân bố lớp, mất cân bằng & Donor/Site
    # -------------------------------------------------------------------------
    print("\n[P2 - 1/6] Phân tích 2.2 (Phân bố lớp train, mất cân bằng, feasibility CV)...")
    res_2_2 = analyze_train_class_distribution(adata, TRAIN_DONORS)
    tab09_path = os.path.join(tab_dir, "tab09_train_celltype_distribution.csv")
    res_2_2["train_ct_dist"].to_csv(tab09_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab09_path}")
    print(f"    Tỷ lệ mất cân bằng (Max/Min): {res_2_2['imbalance_ratio']:.1f} : 1 "
          f"({res_2_2['max_class']}={res_2_2['max_count']} vs {res_2_2['min_class']}={res_2_2['min_count']})")

    tab10_path = os.path.join(tab_dir, "tab10_celltype_proportions_by_donor_site.csv")
    merged_proportions = pd.concat([res_2_2["ct_donor_pct"], res_2_2["ct_site_pct"]], axis=1)
    merged_proportions.to_csv(tab10_path, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab10_path}")

    df_feasibility, summary_feasibility = check_cv_and_splitting_feasibility(adata, TRAIN_DONORS)
    tab11_path = os.path.join(tab_dir, "tab11_cv_feasibility_check.csv")
    df_feasibility.to_csv(tab11_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab11_path}")
    print(f"    StratifiedKFold (3-fold): {summary_feasibility['classes_fail_skf3']} lớp thất bại.")
    print(f"    StratifiedGroupKFold (3-fold): {summary_feasibility['classes_fail_sgkf3']} lớp thất bại -> Bắt buộc dùng GroupKFold.")

    fig06_path = os.path.join(fig_dir, "fig06_celltype_proportions_by_donor_site.png")
    plot_celltype_proportions_by_donor_site(res_2_2["ct_donor_pct"], res_2_2["ct_site_pct"], fig06_path)
    print(f" -> Đã lưu: {fig06_path}")

    # -------------------------------------------------------------------------
    # 2.3: Phân phối đặc trưng, độ lệch & tương quan
    # -------------------------------------------------------------------------
    print("\n[P2 - 2/6] Phân tích 2.3 (Phân phối đặc trưng, độ lệch skewness, tương quan)...")
    selected_genes, selected_adts = select_representative_features(adata)
    print(f"    Marker genes: {selected_genes}")
    print(f"    Marker ADTs: {selected_adts}")

    df_rep_stats = compute_representative_feature_stats(adata, train_mask, selected_genes, selected_adts)
    tab12_path = os.path.join(tab_dir, "tab12_representative_features_stats.csv")
    df_rep_stats.to_csv(tab12_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab12_path}")

    corr_matrix, df_high_corr = compute_feature_correlations(adata, train_mask, selected_genes, selected_adts)
    tab13_path = os.path.join(tab_dir, "tab13_feature_correlation_summary.csv")
    df_high_corr.to_csv(tab13_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab13_path}")

    fig07_path = os.path.join(fig_dir, "fig07_feature_distributions_representative.png")
    plot_representative_feature_distributions(df_rep_stats, fig07_path)
    print(f" -> Đã lưu: {fig07_path}")

    fig08_path = os.path.join(fig_dir, "fig08_feature_correlation_heatmap.png")
    plot_feature_correlation_heatmap(corr_matrix, fig08_path)
    print(f" -> Đã lưu: {fig08_path}")

    # -------------------------------------------------------------------------
    # 2.4: Phân tách tuyến tính vs phi tuyến (PCA & Pilot Classification)
    # -------------------------------------------------------------------------
    print("\n[P2 - 3/6] Phân tích 2.4 (PCA trên train, UMAP, pilot tuyến tính vs phi tuyến)...")
    res_2_4 = run_pca_and_pilot_classification(adata, TRAIN_DONORS, n_pcs=100, pilot_sample_size=6000, seed=42)
    pca_df = res_2_4["pca_df"]
    evr = res_2_4["evr"]
    cum_evr = res_2_4["cum_evr"]

    tab15_path = os.path.join(tab_dir, "tab15_pilot_linear_vs_nonlinear.csv")
    res_2_4["pilot_results"].to_csv(tab15_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab15_path}")
    print("\n=== KẾT QUẢ PILOT 3-FOLD CV TRÊN TRAIN ===")
    print(res_2_4["pilot_results"][["model_name", "model_type", "val_macro_f1", "val_accuracy", "generalization_gap", "cv_runtime_sec"]])

    fig09_path = os.path.join(fig_dir, "fig09_pca_train_scatter_by_metadata.png")
    plot_pca_train_scatter_by_metadata(pca_df, evr, fig09_path)
    print(f" -> Đã lưu: {fig09_path}")

    fig10_path = os.path.join(fig_dir, "fig10_umap_train_scatter.png")
    plot_umap_train_scatter(pca_df, seed=42, save_path=fig10_path)
    print(f" -> Đã lưu: {fig10_path}")

    # -------------------------------------------------------------------------
    # 2.5: Số chiều, độ thưa & tài nguyên tính toán
    # -------------------------------------------------------------------------
    print("\n[P2 - 4/6] Phân tích 2.5 (Số chiều, EVR thresholds, benchmark tài nguyên)...")
    df_complexity, evr_thresholds, sys_info = analyze_matrix_complexity_and_resources(
        adata, cum_evr, res_2_4["pilot_results"], TRAIN_DONORS
    )

    tab16_path = os.path.join(tab_dir, "tab16_matrix_complexity_sparsity.csv")
    df_complexity.to_csv(tab16_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab16_path}")

    tab14_path = os.path.join(tab_dir, "tab14_pca_variance_evr_thresholds.csv")
    df_evr_th = pd.DataFrame(list(evr_thresholds.items()), columns=["Threshold", "Required_PCs"])
    df_evr_th.to_csv(tab14_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab14_path}")

    tab17_path = os.path.join(tab_dir, "tab17_computational_resource_benchmark.csv")
    res_benchmark = res_2_4["pilot_results"].copy()
    res_benchmark["OS"] = sys_info["OS"]
    res_benchmark["Processor"] = sys_info["Processor"]
    res_benchmark.to_csv(tab17_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab17_path}")

    fig11_path = os.path.join(fig_dir, "fig11_pca_cumulative_evr.png")
    plot_pca_cumulative_evr(cum_evr, evr_thresholds, fig11_path)
    print(f" -> Đã lưu: {fig11_path}")

    # -------------------------------------------------------------------------
    # 2.6: Cấu trúc láng giềng: K-NN, K-Means & DBSCAN
    # -------------------------------------------------------------------------
    print("\n[P2 - 5/6] Phân tích 2.6 (K-NN label purity, K-Means elbow, DBSCAN k-dist)...")
    res_2_6 = analyze_neighborhood_and_clustering(pca_df, seed=42)

    tab18_path = os.path.join(tab_dir, "tab18_knn_neighborhood_purity.csv")
    res_2_6["purity_df"].to_csv(tab18_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab18_path}")

    tab19_path = os.path.join(tab_dir, "tab19_clustering_evaluation_kmeans_dbscan.csv")
    res_2_6["kmeans_df"].to_csv(tab19_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab19_path}")

    fig12_path = os.path.join(fig_dir, "fig12_distance_distributions.png")
    plot_distance_and_knn_purity(res_2_6["pairwise_distances_sample"], res_2_6["purity_df"], fig12_path)
    print(f" -> Đã lưu: {fig12_path}")

    fig13_path = os.path.join(fig_dir, "fig13_kmeans_evaluation.png")
    plot_kmeans_evaluation(res_2_6["kmeans_df"], fig13_path)
    print(f" -> Đã lưu: {fig13_path}")

    fig14_path = os.path.join(fig_dir, "fig14_dbscan_k_distance.png")
    plot_dbscan_k_distance(res_2_6["k_dist_5"], fig14_path)
    print(f" -> Đã lưu: {fig14_path}")

    # -------------------------------------------------------------------------
    # 2.7: Đánh giá mức độ phù hợp với totalVI
    # -------------------------------------------------------------------------
    print("\n[P2 - 6/6] Phân tích 2.7 (Audit tính sẵn sàng totalVI, tương quan marker RNA-ADT)...")
    res_2_7 = audit_totalvi_readiness(adata, TRAIN_DONORS)

    tab20_path = os.path.join(tab_dir, "tab20_totalvi_input_quality_audit.csv")
    res_2_7["readiness_df"].to_csv(tab20_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab20_path}")

    tab21_path = os.path.join(tab_dir, "tab21_rna_adt_marker_concordance.csv")
    res_2_7["concordance_df"].to_csv(tab21_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu: {tab21_path}")
    print("\n=== TƯƠNG QUAN MARKER SINH HỌC RNA - ADT ===")
    print(res_2_7["concordance_df"][["marker_pair", "pearson_r", "spearman_rho", "gene_zero_rate_pct", "adt_zero_rate_pct"]])

    fig15_path = os.path.join(fig_dir, "fig15_rna_adt_marker_concordance.png")
    plot_rna_adt_marker_concordance(res_2_7["paired_data"], res_2_7["concordance_df"], fig15_path)
    print(f" -> Đã lưu: {fig15_path}")

    p2_elapsed = time.time() - p2_start
    print(f" ✓ HOÀN THÀNH PHẦN II TRONG {p2_elapsed:.2f} GIÂY!")


def main():
    parser = argparse.ArgumentParser(description="Kịch bản tự động hóa EDA toàn diện (2.1 đến 2.7).")
    parser.add_argument(
        "--phase",
        choices=["all", "1", "2"],
        default="all",
        help="Chọn giai đoạn thực thi: '1' (Mục 2.1), '2' (Mục 2.2-2.7), hoặc 'all' (Cả hai giai đoạn, mặc định)."
    )
    args = parser.parse_args()

    overall_start = time.time()
    print("=" * 70)
    print(f" QUY TRÌNH EDA TOÀN DIỆN CHO DỰ ÁN BONE MARROW CITE-SEQ (PHASE: {args.phase.upper()})")
    print("=" * 70)

    # 1. Đọc cấu hình
    config_path = os.path.join(PROJECT_ROOT, "configs", "data.yml")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    raw_path = os.path.join(PROJECT_ROOT, cfg["raw_path"])
    fig_dir = os.path.join(PROJECT_ROOT, cfg["figures_dir"])
    tab_dir = os.path.join(PROJECT_ROOT, cfg["tables_dir"])

    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    # 2. Đọc AnnData một lần duy nhất
    print(f"\n[DỮ LIỆU ĐẦU VÀO] Đang đọc file AnnData từ: {raw_path}")
    adata = ad.read_h5ad(raw_path)
    print(f" -> Tải thành công! Kích thước: {adata.shape[0]:,} tế bào x {adata.shape[1]:,} đặc trưng.")

    # 3. Thực thi theo tùy chọn phase
    if args.phase in ["all", "1"]:
        run_phase1_audit(adata, tab_dir, fig_dir)

    if args.phase in ["all", "2"]:
        run_phase2_supplementary(adata, tab_dir, fig_dir)

    total_elapsed = time.time() - overall_start
    print("\n" + "=" * 70)
    print(f" TOÀN BỘ QUY TRÌNH EDA ĐÃ HOÀN TẤT THÀNH CÔNG TRONG {total_elapsed:.2f} GIÂY!")
    print(f" Bảng kết quả: {tab_dir}")
    print(f" Biểu đồ kết quả: {fig_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
