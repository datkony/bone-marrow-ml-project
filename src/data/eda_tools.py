"""
Module eda_tools.py
Cung cấp các hàm tính toán thống kê và trực quan hóa chuyên sâu cho dữ liệu single-cell CITE-seq BMMC.
Được thiết kế để tối ưu hóa bộ nhớ trên ma trận thưa (scipy.sparse.csr_matrix).
"""

import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns


def audit_metadata(adata):
    """
    Kiểm tra tổng quan cấu trúc, kích thước, các trường và tính toàn vẹn của AnnData.
    """
    n_cells, n_features = adata.shape
    gex_mask = (adata.var["feature_types"] == "GEX").values
    adt_mask = (adata.var["feature_types"] == "ADT").values
    
    n_gex = int(gex_mask.sum())
    n_adt = int(adt_mask.sum())
    
    # Kiểm tra missing trong obs
    obs_missing = adata.obs[["cell_type", "DonorID", "Site"]].isna().sum().to_dict()
    
    # Tên đặc trưng trùng
    dup_var_count = int(adata.var_names.duplicated().sum())
    
    # Phân nhóm cell_type theo số lượng donor có mặt
    ct_donor_ct = adata.obs.groupby("cell_type")["DonorID"].nunique()
    classes_ge7 = ct_donor_ct[ct_donor_ct >= 7].index.tolist()
    classes_all9 = ct_donor_ct[ct_donor_ct == 9].index.tolist()
    
    cells_in_33 = int(adata.obs["cell_type"].isin(classes_ge7).sum())
    cells_in_21 = int(adata.obs["cell_type"].isin(classes_all9).sum())
    
    overview = {
        "Thuoc_tinh": [
            "Tong so te bao (N)",
            "Tong so dac trung (P)",
            "So luong Gene (RNA/GEX)",
            "So luong Khang the (Protein/ADT)",
            "So luong loai te bao (cell_type)",
            "So luong nguoi hien (DonorID)",
            "So luong dia diem thu thap (Site)",
            "Gia tri thieu cell_type",
            "Gia tri thieu DonorID",
            "Gia tri thieu Site",
            "So dac trung trung ten (duplicate var_names)",
            "Tap chinh (lop co mat >= 7 donor)",
            "Tap doi chung 1 (toan bo 45 lop)",
            "Tap doi chung 2 (lop co mat ca 9 donor)"
        ],
        "Gia_tri": [
            f"{n_cells:,}",
            f"{n_features:,}",
            f"{n_gex:,}",
            f"{n_adt:,}",
            f"{adata.obs['cell_type'].nunique()}",
            f"{adata.obs['DonorID'].nunique()}",
            f"{adata.obs['Site'].nunique()}",
            f"{obs_missing.get('cell_type', 0)}",
            f"{obs_missing.get('DonorID', 0)}",
            f"{obs_missing.get('Site', 0)}",
            f"{dup_var_count}",
            f"{len(classes_ge7)} lop ({cells_in_33:,} te bao; {cells_in_33/n_cells*100:.2f}%)",
            f"45 lop ({n_cells:,} te bao; 100.00%)",
            f"{len(classes_all9)} lop ({cells_in_21:,} te bao; {cells_in_21/n_cells*100:.2f}%)"
        ]
    }
    return pd.DataFrame(overview)


def compute_categorical_summary(adata):
    """
    Tính bảng phân bố cell_type, donor, site và các bảng chéo.
    """
    n_cells = adata.n_obs
    
    # 1. Bảng phân bố cell_type chi tiết
    ct_counts = adata.obs["cell_type"].value_counts().reset_index()
    ct_counts.columns = ["cell_type", "count"]
    ct_counts["percentage"] = (ct_counts["count"] / n_cells) * 100.0
    
    donor_counts_per_ct = adata.obs.groupby("cell_type")["DonorID"].nunique().to_dict()
    site_counts_per_ct = adata.obs.groupby("cell_type")["Site"].nunique().to_dict()
    
    ct_counts["n_donors"] = ct_counts["cell_type"].map(donor_counts_per_ct)
    ct_counts["n_sites"] = ct_counts["cell_type"].map(site_counts_per_ct)
    ct_counts["is_main_33"] = ct_counts["n_donors"] >= 7
    ct_counts["is_all_9"] = ct_counts["n_donors"] == 9
    
    # 2. Bảng chéo Donor x Site
    crosstab_donor_site = pd.crosstab(
        adata.obs["DonorID"], 
        adata.obs["Site"], 
        margins=True, 
        margins_name="Total"
    )
    
    # 3. Bảng chéo cell_type x DonorID
    crosstab_ct_donor = pd.crosstab(
        adata.obs["cell_type"], 
        adata.obs["DonorID"], 
        margins=True, 
        margins_name="Total"
    )
    
    # 4. Bảng chéo cell_type x Site
    crosstab_ct_site = pd.crosstab(
        adata.obs["cell_type"], 
        adata.obs["Site"], 
        margins=True, 
        margins_name="Total"
    )
    
    return {
        "cell_type_dist": ct_counts,
        "crosstab_donor_site": crosstab_donor_site,
        "crosstab_ct_donor": crosstab_ct_donor,
        "crosstab_ct_site": crosstab_ct_site
    }


def compute_sparse_matrix_statistics(matrix, name="Matrix"):
    """
    Tính toán thống kê toàn ma trận cho scipy.sparse.csr_matrix một cách giải tích và chính xác tuyệt đối:
    mean, median, variance, std, min, max, Q1, Q3, IQR, CV, skewness, kurtosis, zero_rate.
    """
    n_rows, n_cols = matrix.shape
    total_elements = n_rows * n_cols
    nnz = matrix.nnz
    zeros = total_elements - nnz
    zero_fraction = zeros / total_elements
    
    data = matrix.data
    
    if nnz == 0:
        return {
            "Matrix": name, "N_Rows": n_rows, "N_Cols": n_cols, "Total_Elements": total_elements,
            "NNZ": 0, "Zero_Fraction(%)": 100.0, "Min": 0.0, "Max": 0.0, "Mean": 0.0,
            "Variance": 0.0, "Std": 0.0, "CV": 0.0, "Median": 0.0, "Q1": 0.0, "Q3": 0.0,
            "IQR": 0.0, "Skewness": 0.0, "Kurtosis": 0.0
        }
    
    min_val = float(min(0.0, data.min())) if zeros > 0 else float(data.min())
    max_val = float(data.max())
    
    # 1. Mean & Variance
    sum_val = float(data.sum())
    mean = sum_val / total_elements
    
    sum_sq = float((data.astype(np.float64) ** 2).sum())
    mean_sq = sum_sq / total_elements
    variance = mean_sq - (mean ** 2)
    std = float(np.sqrt(max(0.0, variance)))
    cv = (std / mean) if mean != 0 else 0.0
    
    # 2. Skewness & Kurtosis
    # m_k = 1/N * [ sum((x - mean)^k) + zeros * (0 - mean)^k ]
    dev = data.astype(np.float64) - mean
    sum_dev3 = float((dev ** 3).sum()) + float(zeros) * ((-mean) ** 3)
    m3 = sum_dev3 / total_elements
    skewness = (m3 / (std ** 3)) if std > 0 else 0.0
    
    sum_dev4 = float((dev ** 4).sum()) + float(zeros) * ((-mean) ** 4)
    m4 = sum_dev4 / total_elements
    kurtosis = (m4 / (std ** 4) - 3.0) if std > 0 else 0.0  # Excess kurtosis
    
    # 3. Phân vị giải tích (Exact Analytical Quantiles)
    # Giả định các phần tử nonzero >= 0 (đúng với UMI counts và log1p normalized RNA/ADT)
    pos_data = np.sort(data[data > 0])
    n_pos = len(pos_data)
    n_zeros_total = total_elements - n_pos
    
    def get_quantile(p):
        idx = int(np.round(p * (total_elements - 1)))
        if idx < n_zeros_total:
            return 0.0
        else:
            pos_idx = idx - n_zeros_total
            return float(pos_data[min(pos_idx, n_pos - 1)])
            
    q1 = get_quantile(0.25)
    median = get_quantile(0.50)
    q3 = get_quantile(0.75)
    iqr = q3 - q1
    
    return {
        "Phan_doan": name,
        "So_dong": n_rows,
        "So_cot": n_cols,
        "Tong_phan_tu": total_elements,
        "So_phan_tu_khac_0": nnz,
        "Do_thua_Zero_Rate(%)": zero_fraction * 100.0,
        "Min": min_val,
        "Max": max_val,
        "Mean": mean,
        "Variance": variance,
        "Std": std,
        "CV": cv,
        "Q1": q1,
        "Median": median,
        "Q3": q3,
        "IQR": iqr,
        "Skewness": skewness,
        "Kurtosis(excess)": kurtosis
    }


def compute_feature_level_statistics(matrix, feature_names, feature_type="GEX"):
    """
    Tính thống kê từng đặc trưng (theo cột của CSR matrix).
    """
    csc = matrix.tocsc()
    n_cells = matrix.shape[0]
    
    means = np.array(csc.mean(axis=0)).flatten()
    
    # Tính variance từng cột
    # E[X^2] - (E[X])^2
    csc_sq = csc.copy()
    csc_sq.data = csc_sq.data ** 2
    means_sq = np.array(csc_sq.mean(axis=0)).flatten()
    vars_ = np.maximum(0, means_sq - (means ** 2))
    stds = np.sqrt(vars_)
    
    # Max từng cột
    # Dùng csc để tìm max
    maxs = np.zeros(matrix.shape[1])
    for j in range(matrix.shape[1]):
        col_data = csc.data[csc.indptr[j]:csc.indptr[j+1]]
        if len(col_data) > 0:
            maxs[j] = col_data.max()
            
    # Zero rate từng cột
    nnz_per_col = np.diff(csc.indptr)
    zero_rates = (1.0 - (nnz_per_col / n_cells)) * 100.0
    
    df = pd.DataFrame({
        "feature_name": feature_names,
        "feature_type": feature_type,
        "mean": means,
        "variance": vars_,
        "std": stds,
        "max": maxs,
        "zero_rate_pct": zero_rates
    })
    return df
