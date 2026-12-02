"""
Encoder totalVI (Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.2): tọa độ latent = trung bình hậu nghiệm của z,
encoder cố định sau khi train (validation/test chỉ đi qua encoder, không train lại).

Bước phân loại đọc embedding đã lưu bằng `load_embedding(d)`; mã hóa dữ liệu mới bằng `load_model` + `encode`.
"""

from __future__ import annotations

import numpy as np

from src.eda.base import ROOT

OUT = ROOT / "results" / "reduction"


def encode(model, adata) -> np.ndarray:
    """z = E[q(z|x)] cho từng tế bào; AnnData mới được scvi-tools ánh xạ theo cấu hình lúc train."""
    return model.get_latent_representation(adata, give_mean=True).astype(np.float32)


def model_dir(n_latent: int, step: str = "totalvi"):
    return OUT / step / "models" / f"d{n_latent}"


def emb_path(n_latent: int, step: str = "totalvi"):
    return OUT / step / "embeddings" / f"d{n_latent}.npz"


def load_model(n_latent: int, adata, step: str = "totalvi"):
    import scvi

    return scvi.model.TOTALVI.load(str(model_dir(n_latent, step)), adata=adata)


def load_embedding(n_latent: int, step: str = "totalvi") -> dict[str, np.ndarray]:
    """{'z_train', 'z_val', 'cell_id_train', 'cell_id_val'} của donor split."""
    with np.load(emb_path(n_latent, step)) as f:
        return dict(f)
