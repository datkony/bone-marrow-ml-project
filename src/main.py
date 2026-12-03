"""
Chạy toàn bộ luồng: EDA (configs/eda.yaml) → chia dữ liệu (configs/splits.yaml) → tiền xử lý + PCA
+ totalVI
(configs/preprocessing.yaml, configs/pca.yaml, configs/totalvi.yaml) → phân loại
(configs/classification.yaml). Dữ liệu: configs/data.yml.

    python -m src.main        # chạy toàn bộ luồng (Windows: .venv/Scripts/python; macOS/Linux: .venv/bin/python)
    python -m src.main -v     # thêm: in đường dẫn mọi hình .png đã tạo

Phần phụ thuộc hệ điều hành (mặc định Windows): src/system.py.

Mọi cấu hình nằm trong configs/; không có tham số dòng lệnh nào khác `-v`.
Mỗi lần chạy ghi results/runs/<thời điểm>/run.yaml: config đã dùng, bước/phương pháp, phiên bản thư viện,
git commit, kích thước dữ liệu, kết quả kiểm chứng. Mọi đường dẫn tương đối theo gốc repo.
Mỗi bước có checkpoint (results/<...>/<bước>/checkpoint.json): dữ liệu, tham số, code, docs không đổi thì bỏ qua.\nThêm giai đoạn = thêm (tên, hàm(load_data, data_key) -> {bước: kết quả}) vào STAGES theo thứ tự chạy.
"""

import argparse
import subprocess
import sys
from datetime import datetime
from functools import cache
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.classification.step import ClassificationStep  # noqa: E402
from src.data.splits import SplitStep  # noqa: E402
from src.eda.base import file_sha256  # noqa: E402
from src.eda.runner import run_eda, run_steps  # noqa: E402
from src.preprocessing.pipeline import PreprocessStep  # noqa: E402
from src.reduction.pca import PCAStep  # noqa: E402
from src.system import OS, utf8_stdout  # noqa: E402
from src.totalvi.evaluate import TotalVIEvalStep  # noqa: E402
from src.totalvi.step import TotalVIPilotStep, TotalVIStep  # noqa: E402

DOCS = ROOT / "docs"
STAGES = [  # thứ tự theo đề cương: EDA → chia dữ liệu → tiền xử lý + PCA + totalVI → phân loại
    ("eda", run_eda),
    ("splits", lambda load, key: run_steps("splits", [SplitStep()], ROOT / "results", load, key, DOCS)),
    ("reduction", lambda load, key: run_steps("reduction", [PreprocessStep(), PCAStep(), TotalVIPilotStep(), TotalVIStep(),
                                                          TotalVIEvalStep()], ROOT / "results" / "reduction",
                                              load, key, DOCS)),
    ("classification", lambda load, key: run_steps("classification", [ClassificationStep()],
                                                   ROOT / "results", load, key, DOCS)),
]
PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "joblib", "scanpy", "anndata", "matplotlib", "torch", "scvi-tools"]


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


DATA_PATH = ROOT / yaml.safe_load((ROOT / "configs" / "data.yml").read_text(encoding="utf-8"))["data"]["raw_path"]


@cache
def load_data():
    """Nạp AnnData một lần, chỉ khi có bước phải chạy (bước có checkpoint hợp lệ không cần dữ liệu)."""
    import anndata as ad

    print(f"Đọc {rel(DATA_PATH)} ...")
    adata = ad.read_h5ad(DATA_PATH)
    print(f"  {adata.n_obs:,} tế bào × {adata.n_vars:,} đặc trưng")
    return adata


def save_run(started: datetime, data_key: str, results: dict) -> Path:
    """Ghi lại đúng cấu hình + phương pháp đã chạy để tái lập (protocol §9, G5)."""
    from src.eda.base import REGISTRY

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "docs"], cwd=ROOT, capture_output=True, text=True).stdout)
    configs = {p.name: yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "configs").glob("*.y*ml"))
               if p.stat().st_size}
    eda_steps = configs["eda.yaml"]["eda"]["steps"]
    run = {
        "started": started.isoformat(timespec="seconds"),
        "git_commit": git, "git_dirty": dirty, "python": sys.version.split()[0], "os": OS,
        "packages": {p: version(p) for p in PACKAGES},
        "data": {"path": rel(DATA_PATH), "sha256": data_key},
        "stages": [s for s, _ in STAGES],
        "methods": {"eda": {s: f"{REGISTRY[s].__module__}:{REGISTRY[s].__name__}" for s in eda_steps},
                    **{c.name: f"{c.__module__}:{c.__name__}" for c in (SplitStep, PreprocessStep, PCAStep, TotalVIPilotStep,
                                                                       TotalVIStep, TotalVIEvalStep, ClassificationStep)}},
        "results": results,
        "configs": configs,
    }
    d = ROOT / "results" / "runs" / started.strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.yaml").write_text(yaml.safe_dump(run, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return d / "run.yaml"


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Chạy toàn bộ luồng; cấu hình trong configs/.")
    ap.add_argument("-v", action="store_true", help="in đường dẫn các hình .png đã tạo")
    verbose = ap.parse_args().v

    started = datetime.now()
    data_key = file_sha256(DATA_PATH)
    results = {}
    for name, fn in STAGES:
        print(f"===== Giai đoạn: {name} =====")
        results[name] = fn(load_data, data_key)

    steps = [r for stage in results.values() for r in stage.values()]
    n_fail = sum(r["checks_failed"] for r in steps)
    print(f"Xong. Kiểm chứng KHÔNG ĐẠT: {n_fail}. Cấu hình lần chạy: {rel(save_run(started, data_key, results))}")
    if verbose:
        print("Hình đã tạo:")
        print("\n".join(f"  {f}" for r in steps for f in r["figures"]))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
