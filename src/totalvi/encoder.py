"""
Encoder totalVI (Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.1, §5.2): tọa độ latent = trung bình hậu nghiệm của z,
mô hình cố định sau khi train (validation/test chỉ suy luận, không train lại).

Bước phân loại: `selected_n_latent()` (chọn theo ELBO donor validation) rồi `load_embedding(d)`; mã hóa dữ liệu mới
(vd donor test) bằng `load_model` + `encode`, AnnData tạo bằng `src.totalvi.train.to_anndata` với cùng danh sách HVG.
"""

from __future__ import annotations

import json

import numpy as np

from src.eda.base import ROOT

OUT = ROOT / "results" / "reduction"
SELECTED = OUT / "totalvi" / "selected.json"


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
    """{'z_train', 'z_val', 'cell_id_train', 'cell_id_val'}: toàn bộ tế bào donor train / donor validation."""
    with np.load(emb_path(n_latent, step)) as f:
        return dict(f)


def selected_n_latent() -> int:
    """n_latent được chọn theo ELBO donor validation (bước `totalvi`, §5.1)."""
    return json.loads(SELECTED.read_text(encoding="utf-8"))["n_latent"]
