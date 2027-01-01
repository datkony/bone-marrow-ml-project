"""
Chạy toàn bộ luồng: EDA (configs/eda.yaml) → chia dữ liệu (configs/splits.yaml) → tiền xử lý + PCA
+ totalVI
(configs/preprocessing.yaml, configs/pca.yaml, configs/totalvi.yaml) → phân loại
(configs/classification.yaml). Dữ liệu: configs/data.yml.

    python -m src.main        # chạy toàn bộ luồng (Windows: .venv/Scripts/python; macOS/Linux: .venv/bin/python)
    python -m src.main -v     # thêm: in đường dẫn mọi hình .png đã tạo
    python -m src.main --stage splits --stage classification   # chỉ chạy các giai đoạn chọn (theo thứ tự STAGES)

Phần phụ thuộc hệ điều hành (mặc định Windows): src/system.py.

Mọi cấu hình nằm trong configs/; tham số dòng lệnh chỉ có `-v` và `--stage`.
Mỗi lần chạy ghi results/runs/<thời điểm>/run.yaml: config đã dùng, bước/phương pháp, phiên bản thư viện,
git commit, kích thước dữ liệu, kết quả kiểm chứng. Mọi đường dẫn tương đối theo gốc repo.
Mỗi bước có checkpoint (results/<...>/<bước>/checkpoint.json): dữ liệu, tham số, code, docs không đổi thì bỏ qua.\nThêm giai đoạn = thêm (tên, hàm(load_data, data_key) -> {bước: kết quả}) vào STAGES theo thứ tự chạy.
"""

import argparse
import subprocess
import sys
import webbrowser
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
from src.evaluation.generalization import GeneralizationStep  # noqa: E402
from src.evaluation.regression import RegressionStep  # noqa: E402
from src.evaluation.sensitivity import ModalityWeightingStep, PCADimensionStep, PreprocessingSensitivityStep  # noqa: E402
from src.preprocessing.pipeline import PreprocessStep  # noqa: E402
from src.reduction.pca import PCAStep  # noqa: E402
from src.system import OS, utf8_stdout  # noqa: E402
from src.totalvi.evaluate import TotalVIEvalStep  # noqa: E402
from src.totalvi.step import TotalVIStep  # noqa: E402  (TotalVIPilotStep giữ code, nhóm bỏ pilot)

DOCS = ROOT / "docs"
STAGES = [  # thứ tự theo đề cương: EDA → chia dữ liệu → tiền xử lý + PCA + totalVI → phân loại
    ("eda", run_eda),
    ("splits", lambda load, key: run_steps("splits", [SplitStep()], ROOT / "results", load, key, DOCS)),
    ("reduction", lambda load, key: run_steps("reduction", [PreprocessStep(), PCAStep(), TotalVIStep(),
                                                          TotalVIEvalStep()], ROOT / "results" / "reduction",
                                              load, key, DOCS)),
    ("classification", lambda load, key: run_steps("classification", [ClassificationStep()], ROOT / "results", load, key, DOCS)),
    ("classification_sensitivity", lambda load, key: run_steps(
        "classification_sensitivity", [PreprocessingSensitivityStep(), ModalityWeightingStep(), PCADimensionStep()],
        ROOT / "results" / "classification", load, key, DOCS)),
    ("generalization", lambda load, key: run_steps("generalization", [GeneralizationStep()], ROOT / "results",
                                                  load, key, DOCS)),
    ("regression", lambda load, key: run_steps("regression", [RegressionStep()], ROOT / "results" / "evaluation",
                                              load, key, DOCS)),
]
ASSIGNMENTS = ROOT / "results" / "splits" / "tables" / "assignments.csv"
REQUIRES = {"reduction": [ASSIGNMENTS], "classification": [ASSIGNMENTS],
            "generalization": [ASSIGNMENTS, ROOT / "results" / "classification" / "tables" / "summary.csv"],
            "regression": [ASSIGNMENTS, ROOT / "results" / "reduction" / "totalvi" / "selected.json",
                           ROOT / "results" / "classification" / "tables" / "summary.csv"]}  # đầu ra giai đoạn trước cần có khi chạy riêng
PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "joblib", "scanpy", "anndata", "matplotlib", "torch", "scvi-tools"]


def rel(p: Path) -> str:
    """Đường dẫn tương đối theo gốc repo; đường dẫn ngoài repo (vd raw_path tuyệt đối) giữ dạng tuyệt đối."""
    p = Path(p).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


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

    def git(*args):  # máy không có Git (vd Windows sạch) hoặc không phải repo: ghi "unknown"
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            return "unknown"

    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "src", "configs", "docs")
    configs = {p.name: yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "configs").glob("*.y*ml"))
               if p.stat().st_size}
    eda_steps = configs["eda.yaml"]["eda"]["steps"]
    run = {
        "started": started.isoformat(timespec="seconds"),
        "git_commit": commit, "git_dirty": "unknown" if status == "unknown" else bool(status), "python": sys.version.split()[0], "os": OS,
        "packages": {p: version(p) for p in PACKAGES},
        "data": {"path": rel(DATA_PATH), "sha256": data_key},
        "stages": list(results),
        "methods": {"eda": {s: f"{REGISTRY[s].__module__}:{REGISTRY[s].__name__}" for s in eda_steps},
                    **{c.name: f"{c.__module__}:{c.__name__}" for c in (SplitStep, PreprocessStep, PCAStep,
                                                                       TotalVIStep, TotalVIEvalStep, ClassificationStep,
                                                                       PreprocessingSensitivityStep, ModalityWeightingStep,
                                                                       GeneralizationStep, RegressionStep)}},
        "results": results,
        "configs": configs,
    }
    d = ROOT / "results" / "runs" / started.strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.yaml").write_text(yaml.safe_dump(run, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return d / "run.yaml"


def write_gallery(results: dict) -> Path:
    """results/index.html: mọi hình của lần chạy, nhóm theo giai đoạn/bước, kèm link report.md và thư mục kết quả."""
    out = ROOT / "results" / "index.html"
    body = []
    for stage, steps in results.items():
        body.append(f"<h2>{stage}</h2>")
        for step, r in steps.items():
            figs = [Path(f).relative_to("results").as_posix() for f in r["figures"]]
            if not figs:
                continue
            d = Path(figs[0]).parent.parent.as_posix()
            body.append(f'<h3>{step} · <a href="{d}/report.md">report.md</a> · <a href="{d}/">thư mục</a></h3>')
            body += [f'<figure><a href="{f}"><img src="{f}"></a><figcaption>{f}</figcaption></figure>' for f in figs]
    css = "body{font-family:sans-serif;margin:2em}img{max-width:100%;border:1px solid #ccc}" \
          "figure{display:inline-block;width:45%;margin:1em;vertical-align:top}"
    out.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>Kết quả</title><style>{css}</style>'
                   f'</head><body><h1>Kết quả lần chạy</h1>{"".join(body)}</body></html>', encoding="utf-8")
    return out


def main() -> int:
    utf8_stdout()
    ap = argparse.ArgumentParser(description="Chạy toàn bộ luồng; cấu hình trong configs/.")
    ap.add_argument("-v", action="store_true", help="in đường dẫn các hình .png đã tạo")
    ap.add_argument("--stage", action="append", choices=[s for s, _ in STAGES],
                    help="chỉ chạy giai đoạn này (lặp lại để chọn nhiều); mặc định: mọi giai đoạn")
    args = ap.parse_args()
    verbose, chosen = args.v, args.stage or [s for s, _ in STAGES]
    missing = [f"{s}: thiếu {rel(f)}" for s in chosen for f in REQUIRES.get(s, []) if not f.exists() and "splits" not in chosen]
    if missing:
        raise SystemExit("Chưa có đầu ra giai đoạn trước (chạy thêm --stage splits): " + "; ".join(missing))

    if not DATA_PATH.exists() or DATA_PATH.stat().st_size == 0:  # tệp 0 byte (tải hỏng) coi như thiếu
        raise SystemExit(f"Thiếu tệp dữ liệu {rel(DATA_PATH)} (đường dẫn trong configs/data.yml). Tải bằng run.bat "
                         "hoặc theo HUONG_DAN.txt mục 1.")
    started = datetime.now()
    data_key = file_sha256(DATA_PATH)
    results = {}
    for name, fn in [(n, f) for n, f in STAGES if n in chosen]:
        print(f"===== Giai đoạn: {name} =====")
        results[name] = fn(load_data, data_key)

    steps = [r for stage in results.values() for r in stage.values()]
    n_fail = sum(r["checks_failed"] for r in steps)
    print(f"Xong. Kiểm chứng KHÔNG ĐẠT: {n_fail}. Cấu hình lần chạy: {rel(save_run(started, data_key, results))}")
    if verbose:
        print("Hình đã tạo:")
        print("\n".join(f"  {f}" for r in steps for f in r["figures"]))
    print("Kết quả lưu tại:")
    print("\n".join(f"  {rel(ROOT / 'results' / s)}/" for s in results))
    gallery = write_gallery(results)
    print(f"Xem hình: {rel(gallery)} (mở trong trình duyệt)")
    webbrowser.open(gallery.as_uri())
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
