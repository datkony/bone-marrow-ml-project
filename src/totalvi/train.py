"""
Huấn luyện totalVI theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.1 và §5.2; cấu hình configs/totalvi.yaml;
lý thuyết docs/totalvi.md.

Đầu vào: counts của đúng 2.000 HVG chọn trên train + counts 134 ADT; không log1p/CLR/z-score; không dùng cell_type (§5.1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PROTEIN_KEY = "protein_expression"


def to_anndata(ctx, rows: np.ndarray, hvg: np.ndarray, batch_key: str | None = None):
    """AnnData counts cho totalVI: X = counts RNA (cột `hvg`), obsm[PROTEIN_KEY] = counts ADT."""
    import anndata as ad

    obs = ctx.obs.iloc[rows][[batch_key]].astype(str) if batch_key else pd.DataFrame(index=ctx.adata.obs_names[rows])
    a = ad.AnnData(ctx.counts_gex[rows][:, hvg].astype(np.float32), obs=obs, var=pd.DataFrame(index=ctx.gex_names[hvg]))
    a.obsm[PROTEIN_KEY] = pd.DataFrame(ctx.counts_adt[rows].toarray(), index=a.obs_names, columns=ctx.adt_names)
    return a


def train(adata, n_latent: int, seed: int, accelerator: str, batch_key: str | None = None, **train_kwargs):
    """Fit TOTALVI; mặc định scvi-tools: 90/10 train/validation nội bộ của tập train, early stopping theo validation loss."""
    import scvi

    scvi.settings.seed = seed
    scvi.model.TOTALVI.setup_anndata(adata, protein_expression_obsm_key=PROTEIN_KEY, batch_key=batch_key)
    model = scvi.model.TOTALVI(adata, n_latent=n_latent)
    model.train(accelerator=accelerator, **train_kwargs)
    return model
