"""Frozen validation of full-train totalVI models on donor 13272."""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scvi
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eda.base import EDAContext, TRAIN_DONORS
from src.preprocessing.pipeline import fitted
from src.totalvi.encoder import OUT, load_model, load_embedding
from src.totalvi.step import CFG, _state_hash
from src.totalvi.train import to_anndata


def main():
    torch.set_num_threads(4)
    seed = CFG["train"]["seed"]
    cv = CFG["totalvi_cv"]
    donor = cv["validation_donor"]
    out = OUT / "totalvi_cell_folds" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    data = ad.read_h5ad(ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad")
    ctx = EDAContext(data, OUT, seed=seed)
    prep, _, _, rows = fitted(ctx)
    tr, va = rows["train"], rows["val"]
    assert set(ctx.donor.iloc[tr]) == set(TRAIN_DONORS)
    assert set(ctx.donor.iloc[va]) == {donor} and len(va) == 7365
    train, val = (to_anndata(ctx, r, prep.hvg, CFG["train"]["batch_key"]) for r in (tr, va))
    folds = np.array_split(np.random.default_rng(seed).permutation(len(va)), cv["validation_cell_folds"])
    assert val.obs_names.is_unique and np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(va)))
    manifest = pd.concat([pd.DataFrame(dict(cell_id=val.obs_names[ix], donor=donor, fold=i, seed=seed))
                          for i, ix in enumerate(folds)])
    metrics, summary = [], []
    for d in CFG["totalvi"]["n_latent"]:
        saved = load_embedding(d)
        for part, a in (("train", train), ("val", val)):
            assert np.array_equal(a.obs_names, saved["cell_id_" + part])
        model = load_model(d, train.copy())
        before = _state_hash(model)
        scores = []
        for i, ix in enumerate(folds):
            cells = val[ix].copy()
            scvi.settings.seed = seed
            score = float(model.get_elbo(cells))
            rec = {k: float(x) for k, x in model.get_reconstruction_error(cells).items()}
            after = _state_hash(model)
            assert before == after and np.isfinite([score, *rec.values()]).all()
            metrics.append(dict(n_latent=d, fold=i, n_cells=len(ix), elbo=score, **rec,
                                hash_before=before, hash_after=after, scvi_version=scvi.__version__))
            scores.append(score)
        folder = "totalvi_folds" if d == 16 else f"totalvi_folds_d{d}"
        prior = pd.read_csv(OUT / folder / "tables/validation_elbo.csv")
        assert set(prior.fold) == {"fold_0", "fold_1", "fold_2"} and len(prior) == 3
        assert np.isfinite(prior.elbo_val).all()
        summary.append(dict(n_latent=d, donor_mean=prior.elbo_val.mean(), cell_mean=np.mean(scores),
                            cell_sd=np.std(scores, ddof=1), six_fold_mean=np.mean([*prior.elbo_val, *scores])))
    result = pd.DataFrame(summary)
    result["selected"] = result.six_fold_mean == result.six_fold_mean.max()
    manifest.to_csv(out / "assignments.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "validation.csv", index=False)
    result.to_csv(out / "summary.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
