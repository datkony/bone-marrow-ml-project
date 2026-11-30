"""
Script run_pca_dt_gnb.py
Pipeline thực thi:
1. Đọc cấu hình từ pca.yaml và classification.yaml.
2. Nạp dữ liệu MuData / AnnData (.h5mu hoặc .h5ad) và chia tập theo DonorID.
3. Tiền xử lý chuẩn (HVG seurat_v3 trên train, log1p RNA, CLR ADT) & Fit PCA (chống rò rỉ dữ liệu).
4. Vẽ biểu đồ Scree Plot, Cumulative EVR (fig16) và Scatter PC1-PC4 (fig17).
5. Chạy Decision Tree và GaussianNB trên biểu diễn 'raw' và 'pca' (tại ngưỡng evr_target).
6. Lưu bảng tổng hợp metric, per-class report, chi phí và biểu đồ so sánh (fig18).
"""

import os
import argparse
import yaml
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import các module nội bộ của dự án
from src.models.classifiers import run_dt_and_gnb
from src.visualization.pca_plots import (
    plot_scree_and_evr,
    plot_pca_scatter_pairs,
    plot_dt_gnb_comparison,
)


# ---------------------------------------------------------------------------
# 1. Lớp tiền xử lý PCA (tương thích hoàn toàn với pca_plots.py)
# ---------------------------------------------------------------------------

class PCAPreprocessor:
    """
    Fit StandardScaler + PCA chỉ trên tập Train.
    Tính toán Cumulative EVR và ánh xạ số PCs đạt các ngưỡng evr_thresholds.
    """

    def __init__(
        self,
        n_components: int = 300,
        evr_thresholds: list = None,
        evr_target: float = 0.90,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.evr_thresholds = evr_thresholds or [0.80, 0.90, 0.95]
        self.evr_target = evr_target
        self.random_state = random_state

        self.scaler_ = StandardScaler()
        self.pca_ = None
        self.n_features_in_ = None
        self.cumulative_evr_ = None
        self.evr_threshold_map_ = {}
        self.target_n_pcs_ = None

    def fit(self, X_train: np.ndarray) -> "PCAPreprocessor":
        self.n_features_in_ = X_train.shape[1]
        max_pcs = min(self.n_components, X_train.shape[0], X_train.shape[1])

        print(f"  [PCA] Fit StandardScaler + PCA ({max_pcs} components) trên {X_train.shape[0]:,} train cells...")
        X_scaled = self.scaler_.fit_transform(X_train)

        self.pca_ = PCA(n_components=max_pcs, random_state=self.random_state)
        self.pca_.fit(X_scaled)

        self.cumulative_evr_ = np.cumsum(self.pca_.explained_variance_ratio_)

        # Tìm số PCs tối thiểu đạt từng ngưỡng EVR
        for thr in self.evr_thresholds:
            idx = np.searchsorted(self.cumulative_evr_, thr)
            n_pcs = int(idx + 1) if idx < len(self.cumulative_evr_) else len(self.cumulative_evr_)
            self.evr_threshold_map_[thr] = n_pcs

        # Xác định số PCs cho ngưỡng mục tiêu chính (evr_target)
        idx_target = np.searchsorted(self.cumulative_evr_, self.evr_target)
        self.target_n_pcs_ = (
            int(idx_target + 1) if idx_target < len(self.cumulative_evr_) else len(self.cumulative_evr_)
        )
        print(f"  [PCA] Ngưỡng EVR: {self.evr_threshold_map_} | Mục tiêu ({self.evr_target*100:.0f}%): {self.target_n_pcs_} PCs")
        return self

    def transform(self, X: np.ndarray, n_pcs: int = None) -> np.ndarray:
        X_scaled = self.scaler_.transform(X)
        X_pca = self.pca_.transform(X_scaled)
        if n_pcs is not None:
            return X_pca[:, :n_pcs]
        return X_pca


# ---------------------------------------------------------------------------
# 2. Hàm tiện ích tiền xử lý CITE-seq (RNA + ADT)
# ---------------------------------------------------------------------------

def clr_transform(adt_matrix: np.ndarray, pseudocount: float = 1.0) -> np.ndarray:
    """Centered Log-Ratio (CLR) theo từng tế bào (hàng) cho dữ liệu ADT."""
    log_x = np.log(adt_matrix + pseudocount)
    geo_mean = np.mean(log_x, axis=1, keepdims=True)
    return log_x - geo_mean


def to_dense(mat) -> np.ndarray:
    """Chuyển ma trận thưa sang dense float32 để tiết kiệm RAM và tương thích GaussianNB."""
    if sp.issparse(mat):
        return mat.toarray().astype(np.float32)
    return np.asarray(mat, dtype=np.float32)


def load_and_preprocess_citeseq(data_path: str, pca_cfg: dict, cls_cfg: dict):
    """
    Đọc dữ liệu .h5mu hoặc .h5ad, lọc cell_type, chia train/val/test theo DonorID,
    và tiền xử lý RNA + ADT không rò rỉ dữ liệu.
    """
    print(f"\n[1/5] Đang nạp dữ liệu từ: {data_path}")
    if data_path.endswith(".h5mu"):
        import mudata as md
        mdata = md.read_h5mu(data_path)
        adata_rna = mdata.mod["rna"].copy()
        adata_adt = mdata.mod["adt"].copy() if ("adt" in mdata.mod and pca_cfg.get("use_adt", True)) else None
    else:
        adata_rna = sc.read_h5ad(data_path)
        adata_adt = None

    obs = adata_rna.obs.copy()
    target_col = cls_cfg["target_col"]
    min_donors = cls_cfg.get("benchmark_classes_min_donors", 7)

    # Lọc các cell_type xuất hiện ở >= min_donors
    donor_counts = obs.groupby(target_col)["DonorID"].nunique()
    valid_classes = donor_counts[donor_counts >= min_donors].index.tolist()
    keep_mask = obs[target_col].isin(valid_classes).values

    adata_rna = adata_rna[keep_mask].copy()
    if adata_adt is not None:
        adata_adt = adata_adt[keep_mask].copy()
    obs = adata_rna.obs.copy()

    # Chia index theo DonorID
    train_donors = set(cls_cfg["train_donors"])
    val_donor = cls_cfg["val_donor"]
    test_donor = cls_cfg["test_donor"]

    train_idx = obs["DonorID"].isin(train_donors).values
    val_idx = (obs["DonorID"] == val_donor).values
    test_idx = (obs["DonorID"] == test_donor).values

    print(f"  -> Số lớp hợp lệ (>= {min_donors} donors): {len(valid_classes)}")
    print(f"  -> Số tế bào | Train: {train_idx.sum():,} | Val: {val_idx.sum():,} | Test: {test_idx.sum():,}")

    # --- Xử lý RNA ---
    rna_layer = pca_cfg.get("rna_layer", "counts")
    if rna_layer in adata_rna.layers:
        adata_rna.X = adata_rna.layers[rna_layer].copy()

    # Tìm HVG chỉ trên tập Train (seurat_v3 yêu cầu raw counts)
    n_hvg = pca_cfg.get("n_hvg", 2000)
    adata_train_tmp = adata_rna[train_idx].copy()
    sc.pp.highly_variable_genes(adata_train_tmp, n_top_genes=n_hvg, flavor="seurat_v3")
    hvg_mask = adata_train_tmp.var["highly_variable"].values

    # Normalize & log1p toàn bộ trên tập HVG
    adata_hvg = adata_rna[:, hvg_mask].copy()
    sc.pp.normalize_total(adata_hvg, target_sum=pca_cfg.get("normalize_target_sum", 10000))
    if pca_cfg.get("log1p", True):
        sc.pp.log1p(adata_hvg)

    X_rna = to_dense(adata_hvg.X)

    # --- Xử lý ADT (nếu bật) ---
    if adata_adt is not None and pca_cfg.get("use_adt", True):
        X_adt_raw = to_dense(adata_adt.X)
        if pca_cfg.get("adt_transform", "clr") == "clr":
            X_adt = clr_transform(X_adt_raw, pseudocount=pca_cfg.get("pseudocount", 1.0))
        else:
            # z-score fit trên train
            adt_scaler = StandardScaler()
            adt_scaler.fit(X_adt_raw[train_idx])
            X_adt = adt_scaler.transform(X_adt_raw)
        X_all = np.hstack([X_rna, X_adt])
        print(f"  -> Đặc trưng đầu vào: {X_rna.shape[1]} HVG RNA + {X_adt.shape[1]} ADT = {X_all.shape[1]} chiều")
    else:
        X_all = X_rna
        print(f"  -> Đặc trưng đầu vào: {X_rna.shape[1]} HVG RNA")

    y_all = obs[target_col].astype(str).values

    splits = {
        "X_train": X_all[train_idx],
        "y_train": y_all[train_idx],
        "X_val": X_all[val_idx],
        "y_val": y_all[val_idx],
        "X_test": X_all[test_idx] if test_idx.sum() > 0 else None,
        "y_test": y_all[test_idx] if test_idx.sum() > 0 else None,
        "obs_train": obs.iloc[train_idx].reset_index(drop=True),
    }
    return splits


# ---------------------------------------------------------------------------
# 3. Pipeline chính
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Chạy PCA, Scree/EVR plots, Decision Tree và GaussianNB")
    parser.add_argument("--data", type=str, default="data/bone_marrow_citeseq.h5mu", help="Đường dẫn file .h5mu hoặc .h5ad")
    parser.add_argument("--pca_config", type=str, default="configs/pca.yaml", help="File cấu hình PCA")
    parser.add_argument("--cls_config", type=str, default="configs/classification.yaml", help="File cấu hình phân loại")
    parser.add_argument("--run_test", action="store_true", help="Có đánh giá trên tập test_donor hay không")
    args = parser.parse_args()

    # Đọc cấu hình YAML
    with open(args.pca_config, "r", encoding="utf-8") as f:
        pca_cfg = yaml.safe_load(f)["pca"]
    with open(args.cls_config, "r", encoding="utf-8") as f:
        cls_cfg = yaml.safe_load(f)["classification"]

    fig_dir = pca_cfg.get("figures_dir", "results/figures")
    tab_dir = pca_cfg.get("tables_dir", "results/tables")
    model_dir = pca_cfg.get("model_dir", "results/models/pca")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # Bước 1: Nạp và tiền xử lý dữ liệu
    splits = load_and_preprocess_citeseq(args.data, pca_cfg, cls_cfg)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test = splits["X_test"] if args.run_test else None
    y_test = splits["y_test"] if args.run_test else None

    # Bước 2: Fit PCA trên tập Train & lưu bảng EVR
    print("\n[2/5] Chạy phân tích PCA & tính toán EVR...")
    pca_prep = PCAPreprocessor(
        n_components=pca_cfg.get("n_components", 300),
        evr_thresholds=pca_cfg.get("evr_thresholds", [0.80, 0.90, 0.95]),
        evr_target=pca_cfg.get("evr_target", 0.90),
        random_state=cls_cfg.get("seed", 42),
    )
    pca_prep.fit(X_train)

    # Lưu artifact PCA và bảng thống kê EVR
    joblib.dump(pca_prep, os.path.join(model_dir, "pca_preprocessor.joblib"))
    evr_df = pd.DataFrame({
        "PC": np.arange(1, len(pca_prep.cumulative_evr_) + 1),
        "EVR": pca_prep.pca_.explained_variance_ratio_,
        "Cumulative_EVR": pca_prep.cumulative_evr_,
    })
    evr_table_path = os.path.join(tab_dir, "tab15_pca_evr_summary.csv")
    evr_df.to_csv(evr_table_path, index=False, encoding="utf-8-sig")
    print(f" -> Đã lưu bảng EVR: {evr_table_path}")

    # Bước 3: Vẽ Scree Plot, Cumulative EVR (fig16) và Scatter Plot (fig17)
    print("\n[3/5] Vẽ biểu đồ Scree Plot, EVR và Scatter PC1-PC4...")
    plot_scree_and_evr(pca_prep, max_pcs=100, save_dir=fig_dir)

    X_train_pca_full = pca_prep.transform(X_train)
    pca_scatter_df = pd.DataFrame(
        X_train_pca_full[:, :4], columns=["PC1", "PC2", "PC3", "PC4"]
    )
    for col in ["cell_type", "DonorID", "Site"]:
        if col in splits["obs_train"].columns:
            pca_scatter_df[col] = splits["obs_train"][col].values
        else:
            pca_scatter_df[col] = "Unknown"

    plot_pca_scatter_pairs(
        pca_scatter_df,
        evr=pca_prep.pca_.explained_variance_ratio_,
        n_pcs=4,
        color_by=["cell_type", "DonorID", "Site"],
        save_dir=fig_dir,
    )

    # Bước 4: Chuẩn bị tham số cho Decision Tree và GaussianNB từ classification.yaml
    dt_cfg = cls_cfg["models"]["decision_tree"]
    gnb_cfg = cls_cfg["models"]["gaussian_nb"]

    dt_kwargs = {
        "max_depth": dt_cfg.get("max_depth", None),
        "min_samples_leaf": dt_cfg.get("min_samples_leaf", 1),
        "class_weight": dt_cfg.get("class_weight", "balanced"),
        "random_state": dt_cfg.get("random_state", 42),
    }
    gnb_kwargs = {
        "var_smoothing": float(gnb_cfg.get("var_smoothing", 1e-9)),
    }

    combined_summaries = []
    combined_costs = []

    # Chạy trên biểu diễn 'raw' (nếu có trong config)
    representations = cls_cfg.get("representations", ["raw"])
    if "raw" in representations:
        print("\n[4/5] Huấn luyện & Đánh giá DT + GaussianNB trên dữ liệu RAW...")
        res_raw = run_dt_and_gnb(
            X_train, y_train, X_val, y_val, X_test, y_test,
            representation="raw",
            dt_kwargs=dt_kwargs,
            gnb_kwargs=gnb_kwargs,
            tab_dir=tab_dir,
            fig_dir=fig_dir,
        )
        combined_summaries.append(res_raw["summary_df"])
        combined_costs.append(res_raw["cost_df"])

    # Chạy thêm trên biểu diễn 'pca' (tại số PC đạt evr_target)
    n_pcs_opt = pca_prep.target_n_pcs_
    rep_pca_name = f"pca_{n_pcs_opt}pcs"
    print(f"\n[4b/5] Huấn luyện & Đánh giá DT + GaussianNB trên dữ liệu PCA ({n_pcs_opt} PCs)...")

    X_train_pca = X_train_pca_full[:, :n_pcs_opt]
    X_val_pca = pca_prep.transform(X_val, n_pcs=n_pcs_opt)
    X_test_pca = pca_prep.transform(X_test, n_pcs=n_pcs_opt) if X_test is not None else None

    res_pca = run_dt_and_gnb(
        X_train_pca, y_train, X_val_pca, y_val, X_test_pca, y_test,
        representation=rep_pca_name,
        dt_kwargs=dt_kwargs,
        gnb_kwargs=gnb_kwargs,
        tab_dir=tab_dir,
        fig_dir=fig_dir,
        save_per_class=False,  # Tránh ghi đè file per-class của bản raw
    )
    combined_summaries.append(res_pca["summary_df"])
    combined_costs.append(res_pca["cost_df"])

    # Lưu bảng tổng hợp gộp cả 'raw' và 'pca' (vì run_dt_and_gnb ghi đè tab22/tab25 ở mỗi lần gọi)
    full_summary_df = pd.concat(combined_summaries, ignore_index=True)
    full_cost_df = pd.concat(combined_costs, ignore_index=True)
    full_summary_df.to_csv(os.path.join(tab_dir, "tab22_dt_gnb_summary.csv"), index=False, encoding="utf-8-sig")
    full_cost_df.to_csv(os.path.join(tab_dir, "tab25_dt_gnb_cost.csv"), index=False, encoding="utf-8-sig")

    # Bước 5: Vẽ biểu đồ so sánh DT vs GaussianNB (fig18)
    print("\n[5/5] Vẽ biểu đồ so sánh Decision Tree vs GaussianNB...")
    plot_dt_gnb_comparison(res_raw["summary_df"] if "raw" in representations else res_pca["summary_df"], save_dir=fig_dir)

    print("\n=== HOÀN TẤT TOÀN BỘ PIPELINE PCA + DECISION TREE + GAUSSIAN NB ===")


if __name__ == "__main__":
    main()