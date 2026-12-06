"""
Split và tập lớp cho bước phân loại (Proposal_do_an_hoc_may_ban_cuoi_cung.md §4, §6).

Nguồn split duy nhất là `results/splits/tables/assignments.csv` (bước `splits`); file này chỉ đọc.
- Donor: fit = tế bào C_train của 7 donor train, outer validation = tế bào C_train của donor 13272. Mỗi fold CV có
  tập lớp riêng C^(f)_train (m_f donor fold-train, §4); fold-train/fold-val chỉ giữ tế bào thuộc C^(f)_train.
- Random: fit/validation/fold đã nằm trong C_train ∩ 7 donor train; tập lớp = C_train.
Donor test 28045 không bao giờ được đọc.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.splits import SplitStep, classes_in_donors
from src.eda.base import EDAContext
from src.preprocessing.pipeline import ASSIGNMENTS

PROTOCOLS = ("donor", "random")
M_F = SplitStep.default_params["fold_min_donors"]


@dataclass(frozen=True)
class Fold:
    """Một fold CV trong train: hàng fit, hàng validation và danh sách nhãn cố định của fold."""

    name: str
    fit: np.ndarray
    val: np.ndarray
    labels: np.ndarray


@dataclass
class SplitSpec:
    """Một split ngoài: train để fit cuối, validation để báo cáo, các fold CV trong train để chọn siêu tham số."""

    protocol: str
    name: str
    fit: np.ndarray
    val: np.ndarray
    labels: np.ndarray
    folds: list[Fold] = field(default_factory=list)


def load_assignments(ctx: EDAContext) -> pd.DataFrame:
    """Đọc assignments và kiểm tra đúng thứ tự tế bào với AnnData."""
    a = pd.read_csv(ASSIGNMENTS, dtype=str, keep_default_na=False)
    if not np.array_equal(a["cell_id"].to_numpy(), ctx.adata.obs_names.astype(str).to_numpy()):
        raise ValueError("assignments.csv không khớp thứ tự tế bào; chạy lại giai đoạn splits.")
    a["in_scope"] = a["in_scope"] == "True"
    return a


def _donor(a, y, donor, c_train) -> SplitSpec:
    part, cv = a["donor_part"].to_numpy(), a["donor_cv_fold"].to_numpy()
    folds = []
    for f in sorted(set(cv[part == "train"])):
        ftr, fva = (part == "train") & (cv != f), (part == "train") & (cv == f)
        labels = classes_in_donors(y[ftr], donor[ftr], M_F)  # §4: chỉ từ donor fold-train
        folds.append(Fold(f"fold_{f}", np.flatnonzero(ftr & np.isin(y, labels)), np.flatnonzero(fva & np.isin(y, labels)), labels))
    scope = a["in_scope"].to_numpy()
    return SplitSpec("donor", "donor_7_1_1", np.flatnonzero(scope & (part == "train")),
                     np.flatnonzero(scope & (part == "val")), c_train, folds)


def _random(a, col, c_train) -> SplitSpec:
    v = a[col].to_numpy()
    fit = np.flatnonzero((v != "") & (v != "V"))
    folds = [Fold(f"fold_{f}", fit[v[fit] != f], fit[v[fit] == f], c_train) for f in sorted(set(v[fit]))]
    return SplitSpec("random", col, fit, np.flatnonzero(v == "V"), c_train, folds)


def build_splits(ctx: EDAContext, a: pd.DataFrame, cfg: dict) -> list[SplitSpec]:
    """Danh sách split theo cấu hình (`protocols`, `random_columns`); không dùng donor test."""
    unknown = set(cfg["protocols"]) - set(PROTOCOLS)
    if unknown:
        raise ValueError(f"protocol không hợp lệ: {sorted(unknown)}")
    y, donor = ctx.obs["cell_type"].astype(str).to_numpy(), ctx.donor.to_numpy()
    c_train = np.sort(np.unique(y[a["in_scope"].to_numpy()]))
    out = [_donor(a, y, donor, c_train)] if "donor" in cfg["protocols"] else []
    if "random" in cfg["protocols"]:
        cols = [c for c in a.columns if c.startswith("RATIO_")]
        out += [_random(a, c, c_train) for c in cols]
    return out
