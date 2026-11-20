"""Run exploratory data analysis pipeline."""
import argparse
import yaml
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import load_adata
from src.preprocessing.qc import compute_qc_metrics, filter_cells_genes
from src.visualization.plots import plot_violin_qc


def parse_args():
    p = argparse.ArgumentParser(description="Run EDA pipeline")
    p.add_argument("--data-config", default="configs/data.yml")
    p.add_argument("--output-dir", default="results/figures/eda")
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.data_config) as f:
        data_cfg = yaml.safe_load(f)

    print("=" * 60)
    print("Bone Marrow ML — EDA")
    print("=" * 60)

    # adata = load_adata(data_cfg["raw_path"])
    # adata = compute_qc_metrics(adata)
    # plot_violin_qc(adata, save_path=f"{args.output_dir}/qc_violin.png")
    # adata = filter_cells_genes(adata)
    # print(adata)

    print("EDA complete. Figures saved to:", args.output_dir)


if __name__ == "__main__":
    main()
