"""
Chuẩn bị split và nhãn cho bước phân loại.

Nguồn split duy nhất là `results/splits/tables/assignments.csv` do bước `splits` tạo theo
Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §4, §6. File này chỉ đọc, không tạo split mới.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.eda.base import EDAContext
from src.preprocessing.pipeline import ASSIGNMENTS

PROTOCOLS = ("donor", "random")


@dataclass(frozen=True)
class Fold:
    """Một fold validation nội bộ trong train (không phải outer validation)."""

    name: str
    fit: np.ndarray
    val: np.ndarray


@dataclass
class SplitSpec:
    """Một split ngoài: train để fit cuối, validation để báo cáo, cùng các fold CV trong train."""

    protocol: str
    name: str
    fit: np.ndarray
    val: np.ndarray
    folds: list[Fold] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def load_assignments(ctx: EDAContext) -> pd.DataFrame:
    """Đọc assignments và kiểm tra đúng thứ tự tế bào với AnnData."""
    a = pd.read_csv(ASSIGNMENTS, dtype={"cell_id": str})
    ids = ctx.adata.obs_names.astype(str).to_numpy()
    if not np.array_equal(a["cell_id"].to_numpy(), ids):
        raise ValueError("assignments.csv không khớp thứ tự tế bào; chạy lại giai đoạn splits.")
    return a


def encode_labels(ctx: EDAContext, a: pd.DataFrame) -> tuple[np.ndarray, LabelEncoder, np.ndarray]:
    """Mã hóa nhãn của toàn bộ tế bào trong phạm vi 33 lớp; trả y, encoder và mặt nạ phạm vi.

    Encoder chỉ dùng để đổi tên lớp sang số nguyên cho sklearn; nó không phải tham số dự đoán.
    Tập train của từng split vẫn là nơi duy nhất model nhìn thấy nhãn.
    """
    scope = a["in_scope"].to_numpy(bool)
    y_text = ctx.obs["cell_type"].astype(str).to_numpy()
    le = LabelEncoder().fit(y_text[scope])
    y = np.full(len(y_text), -1, dtype=np.int32)
    y[scope] = le.transform(y_text[scope])
    return y, le, scope


def _partitions(protocol: str, a: pd.DataFrame, cfg: dict) -> list[SplitSpec]:
    scope = a["in_scope"].to_numpy(bool)
    out: list[SplitSpec] = []
    if protocol == "donor":
        fit = np.flatnonzero(scope & (a["donor_part"] == "train").to_numpy())
        val = np.flatnonzero(scope & (a["donor_part"] == "val").to_numpy())
        folds = []
        for f in sorted(a.loc[fit, "donor_cv_fold"].unique()):
            f = str(f)
            if f == "":
                continue
            fv = fit[a.loc[fit, "donor_cv_fold"].astype(str).to_numpy() == f]
            ff = np.setdiff1d(fit, fv, assume_unique=True)
            folds.append(Fold(f"fold_{f}", ff, fv))
        out.append(SplitSpec("donor", "donor_7_1_1", np.sort(fit), np.sort(val), folds,
                             {"n_train": len(fit), "n_val": len(val), "cv_folds": len(folds)}))
    elif protocol == "random":
        for ratio in cfg["random_ratios"]:
            for seed in cfg["random_seeds"]:
                col = f"{ratio}_s{seed}"
                v = a[col].astype(str).to_numpy()
                fit = np.flatnonzero(scope & (v != "") & (v != "V"))
                val = np.flatnonzero(scope & (v == "V"))
                folds = []
                for f in sorted(set(v[fit]) - {""}):
                    fv = fit[v[fit] == f]
                    ff = np.setdiff1d(fit, fv, assume_unique=True)
                    folds.append(Fold(f"fold_{f}", ff, fv))
                out.append(SplitSpec("random", col, np.sort(fit), np.sort(val), folds,
                                     {"ratio": ratio, "seed": int(seed), "n_train": len(fit),
                                      "n_val": len(val), "cv_folds": len(folds)}))
    else:
        raise ValueError(f"protocol không hợp lệ: {protocol!r}")
    return out


def build_splits(a: pd.DataFrame, cfg: dict) -> list[SplitSpec]:
    """Sinh danh sách split theo thứ tự cấu hình; không dùng donor test."""
    protocols = cfg.get("protocols", list(PROTOCOLS))
    unknown = set(protocols) - set(PROTOCOLS)
    if unknown:
        raise ValueError(f"protocol không hợp lệ: {sorted(unknown)}")
    return [s for p in protocols for s in _partitions(p, a, cfg)]


def train_subsample(rows: np.ndarray, y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Lấy mẫu phân tầng theo lớp trong train cho learning curve; không chạm validation."""
    if fraction >= 1:
        return rows
    idx = np.arange(len(rows))
    # train_test_split với stratify giữ tỷ lệ lớp; nếu lớp quá hiếm, giảm số mẫu tối thiểu.
    from sklearn.model_selection import train_test_split

    take, _ = train_test_split(idx, train_size=fraction, stratify=y[rows], random_state=seed)
    return rows[np.sort(take)]
