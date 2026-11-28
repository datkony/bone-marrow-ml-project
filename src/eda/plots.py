"""Thành phần vẽ dùng chung cho mọi bước EDA (bảng màu, nhãn donor/split, tiêu đề, trục, đường ngưỡng).

Không đăng ký bước nào; mọi bước import từ đây thay vì tự định nghĩa lại.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

from .base import DONOR_SPLIT, SPLIT_VI

# Okabe–Ito (an toàn cho người mù màu, bỏ đen) + 3 màu Paul Tol khi cần tới 10 nhóm.
ORANGE, SKY, GREEN, YELLOW, BLUE, VERMIL, PURPLE = "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"
OKABE = [ORANGE, SKY, GREEN, YELLOW, BLUE, VERMIL, PURPLE, "#882255", "#44AA99", "#999933"]
GREY = "#999999"
GEX_C, ADT_C, LINE_C = BLUE, ORANGE, VERMIL  # RNA, protein, đường ngưỡng/tham chiếu
SPLIT_COLOR = {"train": BLUE, "val": ORANGE, "test": GREEN}


def tag(n: int, scope: str | None = None) -> str:
    """Dòng phụ đề chuẩn: số tế bào và phạm vi."""
    return f"n = {n:,} tế bào" + (f" · scope = {scope}" if scope else "")


def suptitle(fig, title: str, n: int, scope: str | None = None) -> None:
    fig.suptitle(f"{title}\n{tag(n, scope)}", fontsize=11)


def donor_tick(d: str, sep: str = "\n") -> str:
    """Nhãn trục cho donor kèm vai trò split, ví dụ '13272\\n(validation)'."""
    return f"{d}{sep}({SPLIT_VI[DONOR_SPLIT[d]]})"


def split_handles():
    """Ô màu chú giải cho train / validation / test."""
    return [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.75) for c in SPLIT_COLOR.values()], list(SPLIT_VI.values())


def scatter(ax, x, y, **kw):
    """Scatter nhiều điểm: điểm nhỏ, trong suốt, rasterized."""
    return ax.scatter(x, y, **{"s": 2, "alpha": 0.3, "lw": 0, "color": BLUE, "rasterized": True, **kw})


def ref_lines(ax, xs=(), ys=(), **kw) -> None:
    """Vẽ đường dọc/ngang tại các giá trị hữu hạn mà KHÔNG kéo giãn giới hạn trục hiện tại."""
    lims = ax.get_xlim(), ax.get_ylim()
    style = {"ls": "--", "color": LINE_C, "lw": 1.2, **kw}
    for v in xs:
        if np.isfinite(v):
            ax.axvline(v, **style)
    for v in ys:
        if np.isfinite(v):
            ax.axhline(v, **style)
    ax.set_xlim(lims[0]); ax.set_ylim(lims[1])


def log1p_axis(ax, axis: str) -> None:
    """Trục ở thang log1p nhưng nhãn là giá trị gốc; gọi SAU khi đặt giới hạn trục."""
    lo, hi = np.expm1(ax.get_ylim() if axis == "y" else ax.get_xlim())
    for steps in ([1], [1, 3], [1, 2, 5], [1, 1.5, 2, 3, 5, 7]):
        nice = np.array([0] + [m * 10.0**e for e in range(0, 7) for m in steps])
        nice = nice[(nice >= lo) & (nice <= hi)]
        if len(nice) >= 4:
            break
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(np.log1p(nice)))
    a.set_major_formatter(FuncFormatter(lambda t, _: f"{np.expm1(t):,.0f}"))


def heatmap_text(ax, im, vals: np.ndarray, fmt: str = "{:,}", fontsize: float = 8) -> None:
    """Ghi giá trị vào từng ô heatmap; chữ đen trên nền sáng, trắng trên nền tối, xám cho ô 0."""
    for (i, j), v in np.ndenumerate(vals):
        r, g, b, _ = im.cmap(im.norm(v))
        col = "0.4" if v == 0 else ("black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white")
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize, color=col)
