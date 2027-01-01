"""
Phần phụ thuộc hệ điều hành, gom một chỗ. Mặc định Windows; macOS/Linux chỉ khác ở các điểm dưới đây.

- RAM đỉnh của tiến trình: Windows `peak_wset` (psutil); macOS/Linux `getrusage` (đơn vị byte trên macOS, KB trên Linux).
- Console Windows không mặc định UTF-8: `utf8_stdout()` tránh UnicodeEncodeError khi in tiếng Việt.
Mọi đường dẫn ghi ra file dùng `Path.as_posix()` (dấu `/`) nên checkpoint dùng chung được giữa Windows và macOS.
"""

from __future__ import annotations

import sys

OS = sys.platform  # "win32" | "darwin" | "linux"


def peak_rss_gb() -> float:
    if OS == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 2**30
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**30 if OS == "darwin" else rss / 2**20


def utf8_stdout() -> None:
    for s in (sys.stdout, sys.stderr):
        reconfigure = getattr(s, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except Exception:
            # Jupyter/Kaggle dùng ipykernel OutStream (đã UTF-8) hoặc stream không hỗ trợ reconfigure.
            pass
