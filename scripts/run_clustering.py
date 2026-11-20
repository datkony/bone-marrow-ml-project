"""Run K-Means clustering pipeline."""
import argparse
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.clustering.kmeans import elbow_analysis, run_kmeans


def parse_args():
    p = argparse.ArgumentParser(description="Run clustering pipeline")
    p.add_argument("--data-path", default="data/processed/adata_totalvi.h5ad")
    p.add_argument("--use-rep", default="X_totalvi")
    p.add_argument("--n-clusters", type=int, default=10)
    p.add_argument("--output-dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("Bone Marrow ML — Clustering")
    print("=" * 60)

    # import anndata as ad
    # adata = ad.read_h5ad(args.data_path)
    # X = adata.obsm[args.use_rep]

    # elbow_analysis(X, save_path=f"{args.output_dir}/figures/clustering/elbow.png")
    # labels, sil = run_kmeans(X, n_clusters=args.n_clusters)
    # print(f"Silhouette score: {sil:.4f}")

    print("Clustering pipeline complete.")


if __name__ == "__main__":
    main()
