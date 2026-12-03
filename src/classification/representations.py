"""
Tạo ma trận biểu diễn cho phân loại: raw (2.134 đặc trưng), PCA và totalVI.

Nguyên tắc chống rò rỉ (Proposal §5, §5.1, §5.2, §6):
- Với raw/PCA, `Preprocessor` và PCA chỉ được fit trên đúng các hàng train/fold-train được truyền vào.
- totalVI là encoder cố định đã train trên train donor split; bước này chỉ đọc embedding đã lưu, không fit lại.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.eda.base import EDAContext
from src.preprocessing.pipeline import Preprocessor
from src.totalvi.encoder import emb_path


@dataclass
class Representation:
    """Ma trận đã fit trên train/fold-train và transform sang validation tương ứng."""

    x_fit: np.ndarray
    x_val: np.ndarray
    meta: dict

    def take(self, d: int) -> tuple[np.ndarray, np.ndarray]:
        """Lấy d chiều đầu; PCA lồng nhau nên d nhỏ là tiền tố của d lớn (§5.2)."""
        return self.x_fit[:, :d], self.x_val[:, :d]


class RepresentationBuilder:
    """Builder có cache embedding totalVI đã nạp; raw/PCA luôn fit mới theo hàng được yêu cầu."""

    def __init__(self, ctx: EDAContext, prep_cfg: dict, pca_cfg: dict, dims: list[int],
                 standardize_latent: bool = True):
        self.ctx = ctx
        self.prep_cfg = prep_cfg
        self.pca_cfg = pca_cfg
        self.dims = sorted(set(int(d) for d in dims))
        self.max_d = max(self.dims)
        self.standardize_latent = standardize_latent
        self._totalvi: dict[int, dict[str, np.ndarray]] = {}
        # Cache Preprocessor theo đúng tập hàng fit: raw và PCA dùng chung một lần học HVG/scaler.
        self._prep: dict[str, Preprocessor] = {}

    def _totalvi_embedding(self, d: int) -> dict[str, np.ndarray]:
        if d not in self._totalvi:
            f = emb_path(d)
            if not f.exists():
                raise FileNotFoundError(f"Thiếu embedding totalVI d={d}: {f.as_posix()}")
            with np.load(f) as z:
                self._totalvi[d] = {k: z[k] for k in z.files}
        return self._totalvi[d]

    def _preprocess(self, rows: np.ndarray) -> tuple[Preprocessor, np.ndarray]:
        key = hashlib.sha256(rows.tobytes()).hexdigest()
        if key not in self._prep:
            self._prep[key] = Preprocessor(**self.prep_cfg).fit(self.ctx, rows)
        prep = self._prep[key]
        return prep, prep.transform(self.ctx, rows)

    def build(self, kind: str, fit_rows: np.ndarray, val_rows: np.ndarray, d: int | None = None) -> Representation:
        """Fit biểu diễn trên `fit_rows`, transform `fit_rows` và `val_rows`.

        kind = "raw": 2.000 HVG + 134 ADT sau z-score.
        kind = "pca": raw rồi PCA; với d=None giữ max(dims) thành phần để chọn d, ngược lại đúng d.
        kind = "totalvi": đọc embedding encoder cố định của đúng d.
        """
        if kind == "raw":
            prep, x_fit = self._preprocess(fit_rows)
            x_val = prep.transform(self.ctx, val_rows)
            return Representation(x_fit, x_val, {"representation": kind, "n_features": x_fit.shape[1],
                                                 "fit_on": "split-train/fold-train"})

        if kind == "pca":
            n_comp = self.max_d if d is None else int(d)
            prep, x_fit = self._preprocess(fit_rows)
            x_val = prep.transform(self.ctx, val_rows)
            pca = PCA(n_components=n_comp, svd_solver="covariance_eigh").fit(x_fit)
            z_fit, z_val = pca.transform(x_fit), pca.transform(x_val)
            if self.standardize_latent:
                scaler = StandardScaler().fit(z_fit)
                z_fit, z_val = scaler.transform(z_fit), scaler.transform(z_val)
            return Representation(z_fit.astype(np.float32), z_val.astype(np.float32),
                                  {"representation": kind, "n_features": z_fit.shape[1],
                                   "evr_cumulative": float(pca.explained_variance_ratio_.sum()),
                                   "n_components": n_comp, "standardized": self.standardize_latent,
                                   "fit_on": "split-train/fold-train"})

        if kind == "totalvi":
            if d is None:
                raise ValueError("totalVI cần d cụ thể (mỗi d là một mô hình riêng)")
            z = self._totalvi_embedding(int(d))
            names = self.ctx.adata.obs_names.astype(str)
            ids = np.concatenate([z["cell_id_train"], z["cell_id_val"]])
            pos = names.get_indexer(ids)
            if (pos < 0).any():
                raise ValueError("Embedding totalVI có cell_id không nằm trong AnnData hiện tại")
            all_z = np.vstack([z["z_train"], z["z_val"]]).astype(np.float32)
            row_to_zindex = np.full(len(names), -1, dtype=np.int64)
            row_to_zindex[pos] = np.arange(len(pos))
            if (row_to_zindex[fit_rows] < 0).any() or (row_to_zindex[val_rows] < 0).any():
                raise ValueError("Không tìm thấy đủ embedding totalVI cho các tế bào của split")
            z_fit, z_val = all_z[row_to_zindex[fit_rows]], all_z[row_to_zindex[val_rows]]
            if self.standardize_latent:
                scaler = StandardScaler().fit(z_fit)
                z_fit, z_val = scaler.transform(z_fit), scaler.transform(z_val)
            return Representation(z_fit.astype(np.float32), z_val.astype(np.float32),
                                  {"representation": kind, "n_features": int(d), "n_latent": int(d),
                                   "standardized": self.standardize_latent,
                                   "fit_on": "totalVI train donor split (encoder cố định)"})

        raise ValueError(f"representation không hợp lệ: {kind!r}")

    def available(self, kind: str) -> bool:
        if kind in ("raw", "pca"):
            return True
        if kind == "totalvi":
            return all(emb_path(d).exists() for d in self.dims)
        return False

    def covers(self, kind: str, rows: np.ndarray) -> bool:
        """True nếu artifact của biểu diễn phủ đủ các hàng được yêu cầu.

        totalVI hiện chỉ lưu embedding của donor train/validation; random split cần encode thêm
        (encoder cố định), nên trả False thay vì fit lại encoder.
        """
        if kind != "totalvi":
            return True
        ids = set()
        for d in self.dims:
            z = self._totalvi_embedding(d)
            ids |= set(np.concatenate([z["cell_id_train"], z["cell_id_val"]]).tolist())
        names = self.ctx.adata.obs_names.astype(str).to_numpy()[rows]
        return all(n in ids for n in names)
