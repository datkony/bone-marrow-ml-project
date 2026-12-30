"""Chạy bước totalvi_folds của bone_marrow_ml_complete.ipynb (mục 9.1) không cần chạy cả notebook.

Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.1 ("train partition tương ứng"), §6: một encoder totalVI (n_latent đã khóa)
cho mỗi fold donor CV. Lấy nguyên văn các cell `TOTALVI_FOLDS_CONFIG`, `_fit` và mục 9.1 từ notebook; các hàm còn lại
(Preprocessor, to_anndata, train, encode, ...) lấy từ src/ (cùng mã đã chép vào notebook).

Đầu ra: results/reduction/totalvi_folds/ (report.md, tables/; models/ và embeddings/ không commit);
checkpoint: checkpoints/totalvi/totalvi_folds_d16_<khóa>/ — bị ngắt thì chạy lại lệnh, train tiếp từ checkpoint.
Cần results/splits (assignments.csv) và results/reduction/totalvi/selected.json.

    caffeinate -i .venv/bin/python scripts/run_totalvi_folds.py > results/logs/totalvi_folds.log 2>&1
"""
import hashlib, json, os, sys, time
import argparse
from pathlib import Path
import numpy as np, pandas as pd, joblib, anndata as ad
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eda.base import EDAContext, EDAResult, TRAIN_DONORS, save_result
from src.preprocessing.pipeline import Preprocessor, ASSIGNMENTS
from src.totalvi.train import to_anndata, train, LAYER, PROTEIN_KEY
from src.totalvi.step import _state_hash, TotalVIStep, CFG
from src.totalvi.encoder import encode, selected_n_latent, SELECTED
from src.system import peak_rss_gb

nb = json.load(open(ROOT / "bone_marrow_ml_complete.ipynb", encoding="utf-8"))
src = ["".join(c["source"]) for c in nb["cells"]]
cfg_src = next(s for s in src if s.startswith("TOTALVI_FOLDS_CONFIG"))
ns = dict(Path=Path, np=np, pd=pd, joblib=joblib, hashlib=hashlib, os=os, OUT=ROOT / "results" / "reduction",
          ASSIGNMENTS=ASSIGNMENTS, EDAContext=EDAContext, EDAResult=EDAResult, Preprocessor=Preprocessor,
          PREPROCESSING_CONFIG={"target_sum": 10000, "n_hvg": 2000, "hvg_flavor": "seurat_v3"},
          to_anndata=to_anndata, train=train, LAYER=LAYER, PROTEIN_KEY=PROTEIN_KEY, TRAIN_DONORS=TRAIN_DONORS,
          selected_n_latent=selected_n_latent, _state_hash=_state_hash, encode=encode, peak_rss_gb=peak_rss_gb,
          TotalVIStep=TotalVIStep, TOTALVI_TRAIN_CONFIG=CFG["train"], TOTALVI_SELECTION_PATH=SELECTED)
for start in ("TOTALVI_FOLDS_CONFIG", "def _fit(", 'FOLDS_STEP = "totalvi_folds"'):
    exec(next(s for s in src if s.startswith(start)), ns)
parser = argparse.ArgumentParser()
parser.add_argument("--dimension", type=int, choices=CFG["totalvi"]["n_latent"])
args = parser.parse_args()
if args.dimension:
    # One process per dimension, each walking its own three folds.
    name = f"totalvi_folds_d{args.dimension}"
    ns["FOLDS_STEP"] = name
    ns["selected_n_latent"] = lambda: args.dimension
    cls = ns["TotalVIFoldsStep"]
    cls.name = name
    cls.default_params = {**cls.default_params, "n_jobs": 1, "max_cores": 4}
print("config:", ns["TotalVIFoldsStep"].default_params, flush=True)

t0 = time.time()
adata = ad.read_h5ad(ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad")
ctx = EDAContext(adata, ROOT / "results" / "reduction", seed=30)
step = ns["TotalVIFoldsStep"]()
res = step.run(ctx)
out = save_result(step, res, ctx)
fails = [c for c in res.checks if not c.passed]
print(f"\nDONE in {(time.time() - t0) / 3600:.2f} h -> {out}")
print(f"checks {len(res.checks) - len(fails)}/{len(res.checks)} pass; fail: {[c.name for c in fails]}")
for f in res.findings: print(" -", f)
print(res.tables["training"].to_string())
print(res.tables["validation_elbo"].to_string())
if fails:
    raise SystemExit("Failed validation checks")
