"""B2 (docs/todo_cuoi_ky_yen.md): phân loại totalVI trên giao thức donor với encoder theo fold donor CV.

Proposal_do_an_hoc_may_ban_cuoi_cung.md §5.3, §6. Dùng nguyên `ClassificationStep` của src/ (cùng lưới, cùng quy tắc chọn
siêu tham số), chỉ thay `RepresentationBuilder` bằng bản trong bone_marrow_ml_complete.ipynb: fold CV dùng encoder học trên
donor fold-train (results/reduction/totalvi_folds/, scripts/run_totalvi_folds.py); fit cuối trên 7 donor train và donor
validation 13272 dùng encoder 7 donor cũ. Chỉ giao thức donor, chỉ biểu diễn totalVI. Donor test 28045 không dùng.

Đầu ra: results/classification/classification_totalvi_folds/ (so với bảng totalVI của results/classification/, encoder chung).

    .venv/bin/python scripts/run_classification_totalvi_folds.py > results/logs/classification_totalvi_folds.log 2>&1
"""
import hashlib, json, sys
from pathlib import Path

import anndata as ad
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.classification.step as cls_step  # noqa: E402
from src.eda.base import EDAContext, TRAIN_DONORS, save_result  # noqa: E402
from src.preprocessing.pipeline import Preprocessor  # noqa: E402
from src.reduction.pca import modality_weights  # noqa: E402
from src.totalvi.encoder import emb_path  # noqa: E402

nb = json.load(open(ROOT / "bone_marrow_ml_complete.ipynb", encoding="utf-8"))
builder_src = next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("class RepresentationBuilder"))
ns = dict(np=np, hashlib=hashlib, EDAContext=EDAContext, Preprocessor=Preprocessor, PCA=PCA, StandardScaler=StandardScaler,
          modality_weights=modality_weights, emb_path=emb_path, TRAIN_DONORS=TRAIN_DONORS,
          OUT=ROOT / "results" / "reduction", FOLDS_STEP="totalvi_folds")
exec(builder_src, ns)
cls_step.RepresentationBuilder = ns["RepresentationBuilder"]
for k in range(3):
    if not (ROOT / "results/reduction/totalvi_folds/embeddings" / f"fold_{k}.npz").exists():
        sys.exit(f"Thiếu embedding fold_{k}: chạy scripts/run_totalvi_folds.py trước.")


class FoldEncoderClassification(cls_step.ClassificationStep):
    name = "classification_totalvi_folds"
    title = "Phân loại totalVI, giao thức donor, encoder theo fold donor CV"
    default_params = {**cls_step.ClassificationStep.default_params, "protocols": ["donor"], "representations": ["totalvi"],
                      "representations_by_protocol": {}}


adata = ad.read_h5ad(ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad")
ctx = EDAContext(adata, ROOT / "results" / "classification", seed=30)
step = FoldEncoderClassification()
res = step.run(ctx)
out = save_result(step, res, ctx)
fails = [c for c in res.checks if not c.passed]
print(f"DONE -> {out}\nchecks {len(res.checks) - len(fails)}/{len(res.checks)} pass; fail: {[c.name for c in fails]}")
for f in res.findings:
    print(" -", f)
