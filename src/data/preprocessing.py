"""
Module preprocessing.py
Triển khai pipeline tiền xử lý và PCA không rò rỉ dữ liệu (data-leakage-free)
cho dự án phân loại tế bào tủy xương CITE-seq BMMC.

Quy trình (chỉ fit trên tập train):
1. Lọc 33 lớp benchmark (>= 7 donors).
2. Chọn 2.000 HVG (seurat_v3) fit trên train.
3. RNA: normalize (target_sum=10.000) → log1p.
4. ADT: CLR transform fit trên train.
5. Hợp nhất RNA (HVG) + ADT thành ma trận đặc trưng.
6. StandardScaler fit trên train → transform train/val/test.
7. PCA fit trên train → transform train/val/test.
8. Xác định n_pcs theo ngưỡng EVR (mặc định 90%), báo cáo 80%/95%.
"""

import os
import time
import pickle
import platform
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Donor split constants (đồng bộ với splits.yaml / data.yml)
# ---------------------------------------------------------------------------
TRAIN_DONORS = [10886, 11466, 12710, 15078, 16710, 18303, 19593]
VAL_DONOR    = 13272
TEST_DONOR   = 28045


# ---------------------------------------------------------------------------
# 1. Lọc benchmark 33 lớp
# ---------------------------------------------------------------------------

def get_benchmark_classes(adata: ad.AnnData, min_donors: int = 7) -> list:
    """
    Trả về danh sách cell types xuất hiện ở >= min_donors donors.
    Chỉ dùng toàn bộ adata.obs (không rò rỉ nhãn test).
    """
    ct_donor = adata.obs.groupby("cell_type")["DonorID"].nunique()
    return sorted(ct_donor[ct_donor >= min_donors].index.tolist())


def filter_benchmark_cells(adata: ad.AnnData, benchmark_classes: list) -> ad.AnnData:
    """Lọc AnnData để chỉ giữ các tế bào thuộc benchmark_classes."""
    mask = adata.obs["cell_type"].isin(benchmark_classes)
    return adata[mask].copy()


# ---------------------------------------------------------------------------
# 2. Lựa chọn HVG (seurat_v3) - fit trên train only
# ---------------------------------------------------------------------------

def select_hvg_train_only(
    adata_train: ad.AnnData,
    n_hvg: int = 2000,
    rna_layer: str = "counts"
) -> list:
    """
    Chọn n_hvg Highly Variable Genes (phương pháp seurat_v3) chỉ trên
    tập train. Trả về danh sách gene names.

    Yêu cầu scanpy (nếu không có, fallback sang top-variance gene).
    """
    try:
        import scanpy as sc
        # Tạo bản sao tạm để tính HVG, không sửa adata_train gốc
        tmp = adata_train.copy()
        gex_mask = (tmp.var["feature_types"] == "GEX").values
        tmp_rna = tmp[:, gex_mask].copy()
        if rna_layer in tmp_rna.layers:
            tmp_rna.X = tmp_rna.layers[rna_layer].copy()
        sc.pp.highly_variable_genes(
            tmp_rna,
            n_top_genes=n_hvg,
            flavor="seurat_v3",
            layer=None  # đã copy counts vào X
        )
        hvg_names = tmp_rna.var_names[tmp_rna.var["highly_variable"]].tolist()
        return hvg_names
    except Exception as e:
        print(f"  [HVG] scanpy seurat_v3 thất bại ({e}). Fallback: top-variance.")
        gex_mask = (adata_train.var["feature_types"] == "GEX").values
        gex_names = adata_train.var_names[gex_mask]
        counts_csr = adata_train.layers[rna_layer].tocsc()[:, gex_mask]
        # Tính variance từng gene trên train
        means = np.array(counts_csr.mean(axis=0)).flatten()
        means_sq = np.array(counts_csr.power(2).mean(axis=0)).flatten()
        variances = np.maximum(0.0, means_sq - means ** 2)
        top_idx = np.argsort(variances)[::-1][:n_hvg]
        return [gex_names[i] for i in top_idx]


# ---------------------------------------------------------------------------
# 3. RNA transform: normalize → log1p
# ---------------------------------------------------------------------------

def rna_normalize_log1p(
    matrix_csr: sp.csr_matrix,
    target_sum: float = 10_000,
    fitted_target_sum: float = None
) -> np.ndarray:
    """
    Chuẩn hóa ma trận RNA (csr) theo library size rồi áp dụng log1p.
    - target_sum: library size chuẩn hóa.
    - Hàm này không có tham số fit (normalize là hàm deterministic),
      nên có thể gọi trực tiếp cho cả train, val, test với cùng target_sum.
    Returns: numpy ndarray float32 shape (n_cells, n_genes)
    """
    # Tính library size từng tế bào
    lib_sizes = np.asarray(matrix_csr.sum(axis=1)).flatten()
    lib_sizes = np.where(lib_sizes == 0, 1.0, lib_sizes)  # tránh chia 0
    # Chuẩn hóa
    scale_factors = target_sum / lib_sizes
    # Nhân từng hàng với scale factor (sparse operation)
    normalized = matrix_csr.multiply(scale_factors[:, np.newaxis]).toarray().astype(np.float32)
    # log1p
    np.log1p(normalized, out=normalized)
    return normalized


# ---------------------------------------------------------------------------
# 4. ADT CLR transform - fit trên train only (geometric mean từ train)
# ---------------------------------------------------------------------------

class ADTCLRTransformer:
    """
    Centered Log-Ratio (CLR) transform cho dữ liệu ADT.
    Fit: tính geometric mean (trên train) → không dùng thông tin val/test.
    Transform: log(x + pseudocount) - geometric_mean_across_features.
    """
    def __init__(self, pseudocount: float = 1.0):
        self.pseudocount = pseudocount
        self.geo_mean_per_cell_train_ = None   # Chỉ để tham khảo, không dùng để transform
        self._is_fitted = False

    def fit(self, matrix: np.ndarray) -> "ADTCLRTransformer":
        """
        Fit trên tập train: không cần lưu tham số vì CLR transform
        theo chuẩn tính geometric mean theo feature theo từng cell (rowwise).
        Phương pháp này không có tham số phụ thuộc tập fit.
        """
        self._is_fitted = True
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        """
        CLR transform: log(x + pseudo) - mean(log(x + pseudo)) theo cột (feature-wise).
        Input: (n_cells, n_adts), dense hoặc sparse.
        Output: (n_cells, n_adts) numpy ndarray float32.
        """
        if sp.issparse(matrix):
            matrix = matrix.toarray()
        matrix = matrix.astype(np.float32)
        log_mat = np.log(matrix + self.pseudocount)
        # Geometric mean theo feature (rowwise CLR - chuẩn trong CITE-seq)
        row_means = log_mat.mean(axis=1, keepdims=True)
        return (log_mat - row_means).astype(np.float32)

    def fit_transform(self, matrix: np.ndarray) -> np.ndarray:
        self.fit(matrix)
        return self.transform(matrix)


# ---------------------------------------------------------------------------
# 5. Hợp nhất RNA HVG + ADT
# ---------------------------------------------------------------------------

def build_feature_matrix(
    adata: ad.AnnData,
    hvg_names: list,
    adt_transformer: ADTCLRTransformer,
    rna_layer: str = "counts",
    target_sum: float = 10_000
) -> np.ndarray:
    """
    Xây dựng ma trận đặc trưng (n_cells, n_hvg + n_adt) từ AnnData:
    - RNA: lọc HVG → normalize → log1p
    - ADT: CLR transform
    - Hợp nhất theo cột

    Trả về numpy ndarray float32.
    """
    gex_mask = (adata.var["feature_types"] == "GEX").values
    adt_mask = (adata.var["feature_types"] == "ADT").values

    # RNA HVG slice
    gex_var_names = adata.var_names[gex_mask]
    hvg_indices = [np.where(gex_var_names == g)[0][0]
                   for g in hvg_names if g in gex_var_names]
    # Lấy counts layer RNA rồi lọc HVG
    if rna_layer in adata.layers:
        rna_csr = adata.layers[rna_layer].tocsr()[:, np.where(gex_mask)[0]]
    else:
        rna_csr = adata.X.tocsr()[:, np.where(gex_mask)[0]]
    rna_hvg_csr = rna_csr[:, hvg_indices]
    rna_transformed = rna_normalize_log1p(rna_hvg_csr, target_sum=target_sum)

    # ADT
    adt_csr = adata.X.tocsr()[:, np.where(adt_mask)[0]]
    adt_transformed = adt_transformer.transform(adt_csr)

    # Hợp nhất
    X = np.hstack([rna_transformed, adt_transformed])
    return X


# ---------------------------------------------------------------------------
# 6. Pipeline PCA không rò rỉ dữ liệu
# ---------------------------------------------------------------------------

class PCAPreprocessor:
    """
    Pipeline tiền xử lý + PCA theo chuẩn không rò rỉ dữ liệu.

    Quy trình:
    1. Fit scaler (StandardScaler) trên X_train.
    2. Fit PCA trên X_train_scaled.
    3. Xác định n_pcs theo ngưỡng EVR.
    4. Transform X_train / X_val / X_test.
    """

    def __init__(
        self,
        n_components: int = 300,
        evr_thresholds: list = None,
        evr_target: float = 0.90,
        random_state: int = 42
    ):
        self.n_components = n_components
        self.evr_thresholds = evr_thresholds or [0.80, 0.90, 0.95]
        self.evr_target = evr_target
        self.random_state = random_state

        self.scaler_ = StandardScaler(with_mean=True, with_std=True)
        self.pca_    = None
        self.n_features_in_ = None
        self.n_pcs_selected_ = None          # Số PC chọn theo evr_target
        self.evr_threshold_map_ = {}         # {threshold: n_pcs}
        self.cumulative_evr_ = None          # Mảng EVR tích lũy
        self._is_fitted = False

    def fit(self, X_train: np.ndarray) -> "PCAPreprocessor":
        """Fit scaler + PCA trên X_train."""
        self.n_features_in_ = X_train.shape[1]
        n_comp = min(self.n_components, X_train.shape[0], X_train.shape[1])
        print(f"  Fit StandardScaler trên {X_train.shape[0]:,} train cells x {X_train.shape[1]:,} features...")
        t0 = time.time()
        X_scaled = self.scaler_.fit_transform(X_train)
        print(f"  Fit PCA n_components={n_comp}...")
        self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
        self.pca_.fit(X_scaled)
        fit_time = time.time() - t0
        print(f"  PCA fit xong trong {fit_time:.2f}s.")

        self.cumulative_evr_ = np.cumsum(self.pca_.explained_variance_ratio_)

        # Xác định n_pcs tại các ngưỡng EVR
        for thr in self.evr_thresholds:
            idxs = np.where(self.cumulative_evr_ >= thr)[0]
            self.evr_threshold_map_[thr] = int(idxs[0] + 1) if len(idxs) > 0 else n_comp

        # Chọn n_pcs theo evr_target
        self.n_pcs_selected_ = self.evr_threshold_map_.get(
            self.evr_target,
            self.evr_threshold_map_[min(self.evr_thresholds, key=lambda x: abs(x - self.evr_target))]
        )
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray, n_pcs: int = None) -> np.ndarray:
        """
        Transform X (đã không fit scaler/PCA trên nó).
        n_pcs: Số PC dùng; mặc định dùng n_pcs_selected_.
        """
        assert self._is_fitted, "PCAPreprocessor chưa được fit!"
        n = n_pcs or self.n_pcs_selected_
        X_scaled = self.scaler_.transform(X)
        return self.pca_.transform(X_scaled)[:, :n]

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        self.fit(X_train)
        return self.transform(X_train)

    def get_evr_summary(self) -> pd.DataFrame:
        """Trả về bảng số PC tại các ngưỡng EVR."""
        rows = []
        for thr, n_pcs in self.evr_threshold_map_.items():
            actual_evr = self.cumulative_evr_[n_pcs - 1]
            rows.append({
                "evr_threshold_%": round(thr * 100, 0),
                "n_pcs_required": n_pcs,
                "actual_cum_evr_%": round(actual_evr * 100, 4),
                "is_target": (thr == self.evr_target)
            })
        return pd.DataFrame(rows).sort_values("evr_threshold_%")

    def save(self, save_dir: str):
        """Lưu fitted preprocessor dưới dạng pickle."""
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "pca_preprocessor.pkl")
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"  Đã lưu PCAPreprocessor -> {path}")

    @classmethod
    def load(cls, save_dir: str) -> "PCAPreprocessor":
        path = os.path.join(save_dir, "pca_preprocessor.pkl")
        with open(path, "rb") as f:
            obj = pickle.load(f)
        print(f"  Đã tải PCAPreprocessor từ {path}")
        return obj


# ---------------------------------------------------------------------------
# 7. Hàm tích hợp: chạy toàn bộ preprocessing pipeline
# ---------------------------------------------------------------------------

def run_preprocessing_pipeline(
    adata: ad.AnnData,
    cfg: dict,
    benchmark_classes: list = None,
    verbose: bool = True
) -> dict:
    """
    Chạy toàn bộ pipeline tiền xử lý + PCA theo cấu hình cfg["pca"].
    Trả về dict chứa:
        {
          "X_train": ndarray,  "y_train": ndarray,
          "X_val":   ndarray,  "y_val":   ndarray,
          "X_test":  ndarray,  "y_test":  ndarray,
          "X_train_pca": ndarray, "X_val_pca": ndarray, "X_test_pca": ndarray,
          "pca_preprocessor": PCAPreprocessor,
          "adt_transformer": ADTCLRTransformer,
          "hvg_names": list,
          "feature_names_raw": list,
          "benchmark_classes": list,
          "split_info": dict,
          "fit_time_sec": float,
        }

    Đảm bảo:
    - HVG, scaler, PCA chỉ được fit trên 7 train donors.
    - Val/Test chỉ được transform (không fit).
    """
    pc = cfg["pca"]
    train_donors = pc["train_donors"]
    val_donor    = pc["val_donor"]
    test_donor   = pc["test_donor"]
    n_hvg        = pc.get("n_hvg", 2000)
    rna_layer    = pc.get("rna_layer", "counts")
    target_sum   = pc.get("normalize_target_sum", 10_000)
    pseudocount  = pc.get("pseudocount", 1.0)
    n_components = pc.get("n_components", 300)
    evr_thresholds = pc.get("evr_thresholds", [0.80, 0.90, 0.95])
    evr_target   = pc.get("evr_target", 0.90)

    overall_start = time.time()

    # -- Lọc 33 lớp benchmark --
    if benchmark_classes is None:
        benchmark_classes = get_benchmark_classes(adata, min_donors=7)
    if verbose:
        print(f"[1/5] Benchmark classes: {len(benchmark_classes)} lớp.")
    adata_b = filter_benchmark_cells(adata, benchmark_classes)

    # -- Chia donor split --
    obs = adata_b.obs
    train_mask = obs["DonorID"].isin(train_donors).values
    val_mask   = (obs["DonorID"] == val_donor).values
    test_mask  = (obs["DonorID"] == test_donor).values

    adata_train = adata_b[train_mask]
    adata_val   = adata_b[val_mask]
    adata_test  = adata_b[test_mask]

    split_info = {
        "n_train": int(train_mask.sum()),
        "n_val":   int(val_mask.sum()),
        "n_test":  int(test_mask.sum()),
        "n_classes": len(benchmark_classes),
    }
    if verbose:
        print(f"[1/5] Split: Train={split_info['n_train']:,} | Val={split_info['n_val']:,} | Test={split_info['n_test']:,}")

    # -- Fit HVG trên train only --
    if verbose:
        print(f"[2/5] Chọn {n_hvg} HVG (seurat_v3) trên train only...")
    hvg_names = select_hvg_train_only(adata_train, n_hvg=n_hvg, rna_layer=rna_layer)
    if verbose:
        print(f"  → {len(hvg_names)} HVGs được chọn.")

    # -- Fit ADT CLR transformer trên train only --
    if verbose:
        print("[3/5] Fit ADT CLR transformer trên train only...")
    adt_mask_var = (adata_b.var["feature_types"] == "ADT").values
    adt_train_csr = adata_train.X.tocsr()[:, np.where(adt_mask_var)[0]]
    adt_transformer = ADTCLRTransformer(pseudocount=pseudocount)
    adt_transformer.fit(adt_train_csr.toarray())

    # -- Xây dựng ma trận đặc trưng (RNA HVG + ADT) --
    if verbose:
        print("[4/5] Xây dựng ma trận đặc trưng RNA+ADT cho train/val/test...")

    def build_X(adata_split):
        return build_feature_matrix(
            adata_split, hvg_names, adt_transformer,
            rna_layer=rna_layer, target_sum=target_sum
        )

    X_train = build_X(adata_train)
    X_val   = build_X(adata_val)
    X_test  = build_X(adata_test)

    y_train = adata_train.obs["cell_type"].values
    y_val   = adata_val.obs["cell_type"].values
    y_test  = adata_test.obs["cell_type"].values

    feature_names_raw = hvg_names + adata_b.var_names[adt_mask_var].tolist()
    if verbose:
        print(f"  → X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

    # -- Fit PCA trên train, transform train/val/test --
    if verbose:
        print(f"[5/5] Fit + Transform PCA (n_components={n_components}, EVR targets={evr_thresholds})...")
    pca_prep = PCAPreprocessor(
        n_components=n_components,
        evr_thresholds=evr_thresholds,
        evr_target=evr_target
    )
    X_train_pca = pca_prep.fit_transform(X_train)
    X_val_pca   = pca_prep.transform(X_val)
    X_test_pca  = pca_prep.transform(X_test)

    if verbose:
        print(f"\n  === KẾT QUẢ PCA ===")
        print(f"  Số PC chọn theo EVR {evr_target*100:.0f}%: {pca_prep.n_pcs_selected_}")
        for thr, n_pcs in sorted(pca_prep.evr_threshold_map_.items()):
            print(f"  EVR >= {thr*100:.0f}%: {n_pcs} PCs")
        print(f"  X_train_pca: {X_train_pca.shape} | X_val_pca: {X_val_pca.shape}")

    total_time = time.time() - overall_start
    if verbose:
        print(f"\n  ✓ Pipeline hoàn thành trong {total_time:.2f}s")

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
        "X_train_pca": X_train_pca,
        "X_val_pca":   X_val_pca,
        "X_test_pca":  X_test_pca,
        "pca_preprocessor": pca_prep,
        "adt_transformer":  adt_transformer,
        "hvg_names":        hvg_names,
        "feature_names_raw": feature_names_raw,
        "benchmark_classes": benchmark_classes,
        "split_info":       split_info,
        "fit_time_sec":     total_time,
    }
