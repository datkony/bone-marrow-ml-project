"""
Huấn luyện totalVI theo Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.1 "Nhánh totalVI"; cấu hình configs/totalvi.yaml;
lý thuyết docs/totalvi.md.

Đầu vào: counts của đúng 2.000 HVG chọn trên train + counts 134 ADT; không log1p/CLR/z-score; không dùng cell_type (§5.1).
Tham số train (lr, batch_size, train_size, early stopping, reduce_lr_on_plateau) lấy nguyên từ configs/totalvi.yaml.
Checkpoint: `scvi.train.SaveCheckpoint` lưu mô hình tốt nhất theo validation loss trong `checkpoint_dir`; chạy lại thì train
tiếp từ checkpoint mới nhất (trọng số + vị trí trong lịch KL warmup; optimizer Adam khởi tạo lại). Xong thì giữ mô hình
cuối ở `final/` để chạy lại bước (vd sửa báo cáo) chỉ cần nạp.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROTEIN_KEY = "protein_counts"  # §5.1: obsm["protein_counts"]; RNA counts ở layers["counts"]
LAYER = "counts"
MONITOR = "elbo_validation"
CKPT = re.compile(r"epoch=(\d+)-step=(\d+)")


def to_anndata(ctx, rows: np.ndarray, hvg: np.ndarray, batch_key: str | None = None):
    """AnnData counts cho totalVI (§5.1): layers["counts"] = counts RNA (cột `hvg`), obsm[PROTEIN_KEY] = counts ADT."""
    import anndata as ad

    obs = ctx.obs.iloc[rows][[batch_key]].astype(str) if batch_key else pd.DataFrame(index=ctx.adata.obs_names[rows])
    a = ad.AnnData(obs=obs, var=pd.DataFrame(index=ctx.gex_names[hvg]),
                   layers={LAYER: ctx.counts_gex[rows][:, hvg].astype(np.float32)})
    a.obsm[PROTEIN_KEY] = pd.DataFrame(ctx.counts_adt[rows].toarray(), index=a.obs_names, columns=ctx.adt_names)
    return a


def _checkpoint_cb(**kw):
    """scvi SaveCheckpoint; bỏ kiểm tra NaN trên loss của batch khi training plan không trả loss.

    scvi-tools 1.3.3: TOTALVI dùng AdversarialTrainingPlan (manual optimization) nên `training_step` trả None và
    `SaveCheckpoint.on_train_batch_end` lỗi `torch.isnan(None)`. Loss hữu hạn vẫn được kiểm ở bước pipeline.
    """
    from scvi.train import SaveCheckpoint

    class Ckpt(SaveCheckpoint):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if loss is not None:
                super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

    return Ckpt(**kw)


def latest_checkpoint(ckpt_dir: Path) -> tuple[Path, int, int] | None:
    """(thư mục, tổng số epoch đã xong, global step) của checkpoint mới nhất.

    Mỗi lần chạy ghi vào `from-epoch=E-step=S/` (E, S: tiến độ lúc bắt đầu); bên trong SaveCheckpoint đặt tên
    `epoch=e-step=s-...` đếm lại từ 0, nên tổng = E + e + 1 epoch, S + s bước.
    """
    found = []
    for p in ckpt_dir.glob("from-*/epoch=*"):
        (oe, os_), (e, s) = (map(int, CKPT.search(x).groups()) for x in (p.parent.name, p.name))
        found.append((p, oe + e + 1, os_ + s))
    return max(found, key=lambda c: c[1]) if found else None


def train(adata, n_latent: int, seed: int, accelerator: str, max_epochs: int, checkpoint_dir: Path,
          batch_key: str | None = None, **train_kwargs):
    """Fit TOTALVI với tham số `train_kwargs` (configs/totalvi.yaml: train_size 0,9, early stopping theo elbo_validation).

    Trả (model, info). info = {epochs, resumed_from_epoch, step, seconds, early_stopped}. Kết thúc: trọng số của epoch
    có validation loss thấp nhất, lưu ở `checkpoint_dir/final/` + `train_info.json`. Nếu mô hình cuối đã dừng sớm hoặc
    đủ `max_epochs` thì chỉ nạp lại (sửa phần báo cáo không phải train lại).
    """
    import scvi

    scvi.settings.seed = seed  # cùng seed + cùng dữ liệu → DataSplitter chia train/validation nội bộ giống lần trước
    scvi.model.TOTALVI.setup_anndata(adata, layer=LAYER, protein_expression_obsm_key=PROTEIN_KEY, batch_key=batch_key)
    final, info_f = checkpoint_dir / "final", checkpoint_dir / "final" / "train_info.json"
    prev = json.loads(info_f.read_text()) if info_f.exists() else None
    if prev and (prev["early_stopped"] or prev["epochs"] >= max_epochs):
        return scvi.model.TOTALVI.load(str(final), adata=adata), prev
    ck = (final, prev["epochs"], prev["step"]) if prev else latest_checkpoint(checkpoint_dir)
    done, step, kw = 0, 0, {}
    if ck:
        path, done, step = ck
        model = scvi.model.TOTALVI.load(str(path), adata=adata)
        n_warm = int(0.75 * adata.n_obs)  # số bước KL warmup mặc định của TOTALVI.train
        w0 = min(1.0, step / n_warm)  # tiếp tục đúng đoạn còn lại của lịch KL warmup tuyến tính
        kw = {"plan_kwargs": {"min_kl_weight": w0}, "n_steps_kl_warmup": max(n_warm - step, 1) if w0 < 1 else 0}
    else:
        model = scvi.model.TOTALVI(adata, n_latent=n_latent)
    t0 = time.time()
    cb = _checkpoint_cb(dirpath=str(checkpoint_dir / f"from-epoch={done}-step={step}"), monitor=MONITOR, load_best_on_end=True)
    model.train(max_epochs=max_epochs - done, accelerator=accelerator, callbacks=[cb], **kw, **train_kwargs)
    new = len(model.trainer.logger.history["elbo_train"])
    info = {"epochs": done + new, "resumed_from_epoch": done, "step": step + model.trainer.global_step,
            "seconds": round(time.time() - t0 + (prev["seconds"] if prev else 0), 1), "early_stopped": done + new < max_epochs}
    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    model.save(str(final), overwrite=True)
    info_f.write_text(json.dumps(info))
    return model, info
