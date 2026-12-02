"""Thành phần vẽ dùng chung cho mọi bước EDA (bảng màu, tiêu đề, scatter, chữ trong heatmap).

Không đăng ký bước nào; mọi bước import từ đây thay vì tự định nghĩa lại.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

# Okabe–Ito (an toàn cho người mù màu, bỏ đen) + 3 màu Paul Tol khi cần tới 10 nhóm.
ORANGE, SKY, GREEN, YELLOW, BLUE, VERMIL, PURPLE = "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"
OKABE = [ORANGE, SKY, GREEN, YELLOW, BLUE, VERMIL, PURPLE, "#882255", "#44AA99", "#999933"]
GREY = "#999999"
GEX_C, ADT_C, LINE_C = BLUE, ORANGE, VERMIL  # RNA, protein, đường ngưỡng/tham chiếu


def tag(n: int, scope: str | None = None) -> str:
    """Dòng phụ đề chuẩn: số tế bào và phạm vi."""
    return f"n = {n:,} tế bào" + (f" · scope = {scope}" if scope else "")


def suptitle(fig, title: str, n: int, scope: str | None = None) -> None:
    fig.suptitle(f"{title}\n{tag(n, scope)}", fontsize=11, y=1.02)  # trên khung hình: không đè tiêu đề ô con


def scatter(ax, x, y, **kw):
    """Scatter nhiều điểm: điểm nhỏ, trong suốt, rasterized."""
    return ax.scatter(x, y, **{"s": 2, "alpha": 0.3, "lw": 0, "color": BLUE, "rasterized": True, **kw})


def heatmap_text(ax, im, vals: np.ndarray, fmt: str = "{:,}", fontsize: float = 8) -> None:
    """Ghi giá trị vào từng ô heatmap; chữ đen trên nền sáng, trắng trên nền tối, xám cho ô 0."""
    for (i, j), v in np.ndenumerate(vals):
        r, g, b, _ = im.cmap(im.norm(v))
        col = "0.4" if v == 0 else ("black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white")
        ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize, color=col)
