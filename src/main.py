"""
Chạy toàn bộ luồng: nạp dữ liệu (configs/data.yml) → chia dữ liệu (configs/splits.yaml) → EDA (configs/eda.yaml).

    .venv/bin/python -m src.main        # chạy toàn bộ luồng
    .venv/bin/python -m src.main -v     # thêm: in đường dẫn mọi hình .png đã tạo

Mọi cấu hình nằm trong configs/; không có tham số dòng lệnh nào khác `-v`.
Mỗi lần chạy ghi results/runs/<thời điểm>/run.yaml: config đã dùng, bước/phương pháp, phiên bản thư viện,
git commit, kích thước dữ liệu, kết quả kiểm chứng. Mọi đường dẫn tương đối theo gốc repo.
Thêm giai đoạn = thêm (tên, hàm(adata) -> (số lỗi, [png])) vào STAGES theo thứ tự chạy.
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.data.splits import SplitStep, run_splits  # noqa: E402
from src.eda.runner import run_eda  # noqa: E402

STAGES = [("splits", run_splits), ("eda", run_eda)]
PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "scanpy", "anndata", "matplotlib"]


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def load_data():
    import anndata as ad

    path = ROOT / yaml.safe_load((ROOT / "configs" / "data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]
    print(f"Đọc {rel(path)} ...")
    adata = ad.read_h5ad(path)
    print(f"  {adata.n_obs:,} tế bào × {adata.n_vars:,} đặc trưng")
    return adata, path


def save_run(started: datetime, path: Path, adata, results: dict) -> Path:
    """Ghi lại đúng cấu hình + phương pháp đã chạy để tái lập (protocol §9, G5)."""
    from src.eda.base import REGISTRY

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "docs"], cwd=ROOT, capture_output=True, text=True).stdout)
    configs = {p.name: yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "configs").glob("*.y*ml"))
               if p.stat().st_size}
    eda_steps = configs["eda.yaml"]["eda"]["steps"]
    run = {
        "started": started.isoformat(timespec="seconds"),
        "git_commit": git, "git_dirty": dirty, "python": sys.version.split()[0],
        "packages": {p: version(p) for p in PACKAGES},
        "data": {"path": rel(path), "n_cells": adata.n_obs, "n_features": adata.n_vars},
        "stages": [s for s, _ in STAGES],
        "methods": {"splits": f"{SplitStep.__module__}:{SplitStep.__name__}",
                    "eda": {s: f"{REGISTRY[s].__module__}:{REGISTRY[s].__name__}" for s in eda_steps}},
        "results": results,
        "configs": configs,
    }
    d = ROOT / "results" / "runs" / started.strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.yaml").write_text(yaml.safe_dump(run, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return d / "run.yaml"


def main() -> int:
    ap = argparse.ArgumentParser(description="Chạy toàn bộ luồng; cấu hình trong configs/.")
    ap.add_argument("-v", action="store_true", help="in đường dẫn các hình .png đã tạo")
    verbose = ap.parse_args().v

    started = datetime.now()
    adata, path = load_data()
    results, pngs = {}, []
    for name, fn in STAGES:
        print(f"===== Giai đoạn: {name} =====")
        t0 = time.time()
        n_fail, figs = fn(adata)
        results[name] = {"checks_failed": n_fail, "seconds": round(time.time() - t0, 1),
                         "figures": [rel(f) for f in figs]}
        pngs += figs

    n_fail = sum(r["checks_failed"] for r in results.values())
    print(f"Xong. Kiểm chứng KHÔNG ĐẠT: {n_fail}. Cấu hình lần chạy: {rel(save_run(started, path, adata, results))}")
    if verbose:
        print("Hình đã tạo:")
        print("\n".join(f"  {rel(p)}" for p in pngs))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
