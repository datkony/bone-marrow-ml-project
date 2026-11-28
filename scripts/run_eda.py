"""
Chạy riêng giai đoạn EDA (toàn bộ luồng: src/main.py).

    .venv/bin/python scripts/run_eda.py                       # mọi bước trong configs/eda.yaml
    .venv/bin/python scripts/run_eda.py --steps labels,qc     # chọn bước bằng cờ
    .venv/bin/python scripts/run_eda.py --list                # liệt kê bước đã đăng ký
    .venv/bin/python scripts/run_eda.py --data <file.h5ad> --out <dir>

Đầu ra: <out>/<bước>/{report.md, tables/*.csv, figures/*.png} và <out>/SUMMARY.md.
Mã thoát 1 nếu có kiểm chứng KHÔNG ĐẠT.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eda import REGISTRY  # noqa: E402
from src.eda.runner import DEFAULT_CONFIG, run_eda  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--steps", help="danh sách bước, cách nhau bởi dấu phẩy")
    ap.add_argument("--data", help="ghi đè data_path")
    ap.add_argument("--out", help="ghi đè out_dir")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for name, cls in REGISTRY.items():
            print(f"{name:15s} {cls.title}  params={cls.default_params}")
        sys.exit(0)
    steps = a.steps.split(",") if a.steps else None
    sys.exit(1 if run_eda(a.config, steps, a.data, a.out) else 0)
