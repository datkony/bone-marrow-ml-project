"""
Chạy toàn bộ luồng dự án theo thứ tự giai đoạn.

    .venv/bin/python -m src.main                     # mọi giai đoạn đã triển khai
    .venv/bin/python -m src.main --stages eda        # chọn giai đoạn
    .venv/bin/python -m src.main --stages eda --eda-steps labels,qc \
        --data agents-stuff/eda_dev_sample.h5ad --out agents-stuff/eda_dev

Thêm giai đoạn mới (tiền xử lý, PCA, totalVI, phân loại, K-Means, hồi quy) = thêm một hàm
`(args) -> số lỗi` vào STAGES theo đúng thứ tự chạy.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eda.runner import run_eda  # noqa: E402


def stage_eda(a) -> int:
    steps = a.eda_steps.split(",") if a.eda_steps else None
    return run_eda(steps=steps, data=a.data, out=a.out)


STAGES = {"eda": stage_eda}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(STAGES), help=f"có: {','.join(STAGES)}")
    ap.add_argument("--eda-steps", help="bước EDA, mặc định theo configs/eda.yaml")
    ap.add_argument("--data", help="ghi đè đường dẫn dữ liệu")
    ap.add_argument("--out", help="ghi đè thư mục đầu ra")
    a = ap.parse_args()

    stages = a.stages.split(",")
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        sys.exit(f"Giai đoạn chưa có: {unknown}. Có: {list(STAGES)}")

    n_fail = 0
    for s in stages:
        print(f"===== Giai đoạn: {s} =====")
        n_fail += STAGES[s](a)
    print(f"Xong. Tổng kiểm chứng KHÔNG ĐẠT: {n_fail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
