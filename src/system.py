"""
Phần phụ thuộc hệ điều hành, gom một chỗ. Mặc định Windows; macOS/Linux chỉ khác ở các điểm dưới đây.

- Thiết bị train (configs/totalvi.yaml `train.accelerator`): ánh xạ theo `sys.platform`, khóa `default` dùng cho Windows.
- RAM đỉnh của tiến trình: Windows `peak_wset` (psutil); macOS/Linux `getrusage` (đơn vị byte trên macOS, KB trên Linux).
- Console Windows không mặc định UTF-8: `utf8_stdout()` tránh UnicodeEncodeError khi in tiếng Việt.
Mọi đường dẫn ghi ra file dùng `Path.as_posix()` (dấu `/`) nên checkpoint dùng chung được giữa Windows và macOS.
"""

from __future__ import annotations

import sys

OS = sys.platform  # "win32" | "darwin" | "linux"


def accelerator(spec: str | dict) -> str:
    """'auto' / 'cpu' / ... hoặc {default: ..., darwin: ..., linux: ...}; default áp dụng cho Windows và OS không liệt kê."""
    return spec if isinstance(spec, str) else spec.get(OS, spec["default"])


def peak_rss_gb() -> float:
    if OS == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**30
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if OS == "darwin" else rss / 2**20


def utf8_stdout() -> None:
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8")
