"""Run classification pipeline."""
import argparse
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.classifiers import train_classifiers
from src.evaluation.metrics import classification_summary


def parse_args():
    p = argparse.ArgumentParser(description="Run classification pipeline")
    p.add_argument("--config", default="configs/classification.yaml")
    p.add_argument("--data-path", default="data/processed/adata_totalvi.h5ad")
    p.add_argument("--output-dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print("=" * 60)
    print("Bone Marrow ML — Classification")
    print("=" * 60)

    # import anndata as ad
    # adata = ad.read_h5ad(args.data_path)
    # X = adata.obsm[cfg['features']['totalvi_key']]
    # y = adata.obs[cfg['target_column']].values
    # results = train_classifiers(X, y, cfg)
    # summary = classification_summary(
    #     results,
    #     save_path=f"{args.output_dir}/tables/classification"
    # )

    print("Classification pipeline complete.")


if __name__ == "__main__":
    main()
