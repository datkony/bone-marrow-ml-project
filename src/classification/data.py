"""
Split và tập lớp cho bước phân loại (Proposal_do_an_hoc_may_ban_cuoi_cung.md §4, §6).

Nguồn split duy nhất là `results/splits/tables/assignments.csv` (bước `splits`); file này chỉ đọc.
- Donor: fit = tế bào C_train của 7 donor train, validation = tế bào C_train của donor 13272.
- Random: fit/validation lấy trực tiếp từ các cột `<RATIO>_s<seed>` trên **toàn bộ 9 donor**,
  đúng 3 seed 30, 42, 52; tập lớp = C_train. **Không CV**: không có fold trong train.
Donor test 28045 không bao giờ được đọc.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.eda.base import EDAContext
from src.preprocessing.pipeline import ASSIGNMENTS

PROTOCOLS = ("donor", "random")
RATIO_ORDER = ("RATIO_4_1", "RATIO_7_3", "RATIO_6_4")
SEED_ORDER = (30, 42, 52)


@dataclass(frozen=True)
class SplitSpec:
    """Một split ngoài: train để fit/Chọn siêu tham số, validation để đánh giá (không có fold CV)."""

    protocol: str
    name: str
    fit: np.ndarray
    val: np.ndarray
    labels: np.ndarray
    ratio: str = ""
    seed: int = 0


def load_assignments(ctx: EDAContext) -> pd.DataFrame:
    """Đọc assignments và kiểm tra đúng thứ tự tế bào với AnnData."""
    a = pd.read_csv(ASSIGNMENTS, dtype=str, keep_default_na=False)
    if not np.array_equal(a["cell_id"].to_numpy(), ctx.adata.obs_names.astype(str).to_numpy()):
        raise ValueError("assignments.csv không khớp thứ tự tế bào; chạy lại giai đoạn splits.")
    a["in_scope"] = a["in_scope"] == "True"
    return a


def _donor(a, c_train) -> SplitSpec:
    part = a["donor_part"].to_numpy()
    scope = a["in_scope"].to_numpy()
    return SplitSpec("donor", "donor_7_1_1", np.flatnonzero(scope & (part == "train")),
                     np.flatnonzero(scope & (part == "val")), c_train)


def _random(a, col, c_train) -> SplitSpec:
    v = a[col].to_numpy()
    ratio, seed = col.rsplit("_s", 1)
    return SplitSpec("random", col, np.flatnonzero(v == "T"), np.flatnonzero(v == "V"),
                     c_train, ratio, int(seed))


def build_splits(ctx: EDAContext, a: pd.DataFrame, cfg: dict) -> list[SplitSpec]:
    """Danh sách split theo cấu hình (`protocols`); không dùng donor test, không tạo fold CV."""
    unknown = set(cfg["protocols"]) - set(PROTOCOLS)
    if unknown:
        raise ValueError(f"protocol không hợp lệ: {sorted(unknown)}")
    y = ctx.obs["cell_type"].astype(str).to_numpy()
    c_train = np.sort(np.unique(y[a["in_scope"].to_numpy()]))
    out = [_donor(a, c_train)] if "donor" in cfg["protocols"] else []
    if "random" in cfg["protocols"]:
        allowed_ratios = set(cfg.get("random_ratios") or RATIO_ORDER)
        allowed_seeds = {int(s) for s in (cfg.get("random_seeds") or SEED_ORDER)}
        cols = [c for c in a.columns if c.startswith("RATIO_")
                and c.rsplit("_s", 1)[0] in allowed_ratios
                and c.rsplit("_s", 1)[1].isdigit() and int(c.rsplit("_s", 1)[1]) in allowed_seeds]
        cols.sort(key=lambda c: (RATIO_ORDER.index(c.rsplit("_s", 1)[0]) if c.rsplit("_s", 1)[0] in RATIO_ORDER else 99,
                                 SEED_ORDER.index(int(c.rsplit("_s", 1)[1])) if c.rsplit("_s", 1)[1].isdigit()
                                 and int(c.rsplit("_s", 1)[1]) in SEED_ORDER else 99))
        out += [_random(a, c, c_train) for c in cols]
    return out
