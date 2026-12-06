"""
Ma trận biểu diễn cho phân loại (Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.3 dòng 143, §6 dòng 210):
raw (P = 2.134 sau tiền xử lý), PCA-90 và totalVI.

- raw/PCA: `Preprocessor` và PCA chỉ fit trên đúng các hàng fold-train/split-train được truyền vào; PCA giữ số PC
  nhỏ nhất đạt `evr_target` EVR tích lũy trên chính tập fit đó (§5.2). Trước PCA nhân trọng số khối
  `modality_weighting` (configs/pca.yaml; §5.1, B học trên chính tập fit); raw giữ A (§5.3: A là baseline cho ma trận kết hợp).
- totalVI: encoder cố định (train trên donor train); chỉ đọc embedding `d<n_latent>.npz`, không fit lại.
"""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.eda.base import EDAContext
from src.preprocessing.pipeline import Preprocessor
from src.reduction.pca import modality_weights
from src.totalvi.encoder import emb_path


class RepresentationBuilder:
    def __init__(self, ctx: EDAContext, prep_cfg: dict, pca_cfg: dict, n_latent: int | None,
                 standardize_latent: bool = False):
        self.ctx, self.prep_cfg = ctx, prep_cfg
        self.evr_target, self.weighting = pca_cfg["evr_target"], pca_cfg["modality_weighting"]
        self.n_latent, self.standardize_latent = n_latent, standardize_latent
        self._prep: dict[str, Preprocessor] = {}  # raw và PCA dùng chung một lần học HVG/scaler trên cùng tập hàng
        self._z = None

    def _preprocess(self, fit_rows, val_rows):
        key = hashlib.sha256(fit_rows.tobytes()).hexdigest()
        if key not in self._prep:
            self._prep = {key: Preprocessor(**self.prep_cfg).fit(self.ctx, fit_rows)}  # chỉ giữ một bản (RAM)
        prep = self._prep[key]
        return prep.transform(self.ctx, fit_rows), prep.transform(self.ctx, val_rows)

    def _totalvi(self) -> np.ndarray:
        """Ma trận latent xếp theo hàng AnnData (NaN cho tế bào không có embedding)."""
        if self._z is None:
            with np.load(emb_path(self.n_latent)) as f:
                ids = np.concatenate([f["cell_id_train"], f["cell_id_val"]])
                z = np.vstack([f["z_train"], f["z_val"]]).astype(np.float32)
            pos = self.ctx.adata.obs_names.astype(str).get_indexer(ids)
            if (pos < 0).any():
                raise ValueError("Embedding totalVI có cell_id không nằm trong AnnData hiện tại")
            self._z = np.full((self.ctx.adata.n_obs, z.shape[1]), np.nan, dtype=np.float32)
            self._z[pos] = z
        return self._z

    def covers(self, kind: str, rows: np.ndarray) -> bool:
        return kind != "totalvi" or not np.isnan(self._totalvi()[rows, 0]).any()

    def build(self, kind: str, fit_rows: np.ndarray, val_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """(X_fit, X_val, meta) với mọi tham số học chỉ từ `fit_rows`."""
        if kind in ("raw", "pca"):
            x_fit, x_val = self._preprocess(fit_rows, val_rows)
            if kind == "raw":
                return x_fit, x_val, {"n_features": x_fit.shape[1]}
            w = modality_weights(x_fit, self.prep_cfg["n_hvg"], self.weighting)
            x_fit, x_val = x_fit * w, x_val * w
            pca = PCA(n_components=self.evr_target, svd_solver="covariance_eigh").fit(x_fit)
            x_fit, x_val = pca.transform(x_fit), pca.transform(x_val)
            meta = {"n_features": pca.n_components_, "evr_cumulative": float(pca.explained_variance_ratio_.sum()),
                    "modality_weighting": self.weighting}
        elif kind == "totalvi":
            z = self._totalvi()
            x_fit, x_val = z[fit_rows], z[val_rows]
            meta = {"n_features": z.shape[1]}
        else:
            raise ValueError(f"representation không hợp lệ: {kind!r}")
        if self.standardize_latent:
            sc = StandardScaler().fit(x_fit)
            x_fit, x_val = sc.transform(x_fit), sc.transform(x_val)
        return x_fit.astype(np.float32), x_val.astype(np.float32), meta
