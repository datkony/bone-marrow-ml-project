from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import IncrementalPCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad"
TABLE_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_DONORS = [10886, 11466, 12710, 15078, 16710, 18303, 19593]
HVG_COUNTS = [500, 1000, 2000, 3000, 5000, "all"]
N_CELLS = 10_000
N_PCS = 30
K_NEIGHBORS = 15
SEED = 42


def build_matrix(counts, gex_idx, hvg_idx, adt_idx, rows):
    rna_all = counts[rows, :][:, gex_idx].tocsr()
    library_size = np.asarray(rna_all.sum(axis=1)).ravel().astype(np.float64)
    safe_library_size = np.where(library_size > 0, library_size, 1.0)
    rna = rna_all[:, hvg_idx].astype(np.float32).tocsr()
    rna = sp.diags((10_000.0 / safe_library_size).astype(np.float32)) @ rna
    rna.data = np.log1p(rna.data).astype(np.float32)

    adt_raw = counts[rows, :][:, adt_idx]
    adt = adt_raw.toarray() if sp.issparse(adt_raw) else np.asarray(adt_raw)
    adt = adt.astype(np.float32, copy=False)
    log_adt = np.log(adt + 1.0)
    clr = log_adt - log_adt.mean(axis=1, keepdims=True)
    return sp.hstack([rna, sp.csr_matrix(clr)], format="csr", dtype=np.float32)


adata = sc.read_h5ad(DATA)
gex_mask = adata.var["feature_types"].astype(str).to_numpy() == "GEX"
adt_mask = adata.var["feature_types"].astype(str).to_numpy() == "ADT"
gex_idx = np.flatnonzero(gex_mask)
adt_idx = np.flatnonzero(adt_mask)

donor = pd.to_numeric(adata.obs["DonorID"], errors="coerce")
train_rows = np.flatnonzero(donor.isin(TRAIN_DONORS).to_numpy())
rng = np.random.default_rng(SEED)
if len(train_rows) > N_CELLS:
    train_rows = np.sort(rng.choice(train_rows, N_CELLS, replace=False))

counts = adata.layers["counts"].tocsr()
labels = adata.obs["cell_type"].astype(str).to_numpy()[train_rows]
class_names, y = np.unique(labels, return_inverse=True)

train_rna = adata[train_rows, :][:, gex_idx].copy()
train_rna.layers["counts"] = counts[train_rows, :][:, gex_idx].copy()

embeddings = {}
rows = []
for requested in HVG_COUNTS:
    n_hvg = len(gex_idx) if requested == "all" else int(requested)
    if requested == "all":
        hvg_idx = np.arange(len(gex_idx))
    else:
        sc.pp.highly_variable_genes(
            train_rna,
            flavor="seurat_v3",
            layer="counts",
            n_top_genes=n_hvg,
            check_values=True,
            subset=False,
        )
        hvg_idx = np.flatnonzero(train_rna.var["highly_variable"].to_numpy())

    X = build_matrix(counts, gex_idx, hvg_idx, adt_idx, train_rows)
    scaler = StandardScaler(with_mean=False, with_std=True)
    X_scaled = scaler.fit_transform(X).tocsr()

    pca = IncrementalPCA(n_components=N_PCS, batch_size=1024)
    for start in range(0, X_scaled.shape[0], 1024):
        stop = min(start + 1024, X_scaled.shape[0])
        pca.partial_fit(X_scaled[start:stop].toarray())
    Z = pca.transform(X_scaled.toarray()).astype(np.float32)
    embeddings[str(requested)] = Z

    kmeans = KMeans(n_clusters=len(class_names), random_state=SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(Z)
    ari = adjusted_rand_score(y, cluster_labels)
    sil_sample = min(5000, len(Z))
    sil = silhouette_score(Z[:sil_sample], y[:sil_sample])
    nn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1).fit(Z)
    neighbor_idx = nn.kneighbors(return_distance=False)[:, 1:]
    rows.append({
        "n_rna_features": "all" if requested == "all" else n_hvg,
        "n_total_features": n_hvg + len(adt_idx),
        "n_pcs": N_PCS,
        "ARI": ari,
        "kNN_overlap_vs_2000": np.nan,
        "silhouette_by_cell_type": sil,
        "n_train_cells": len(train_rows),
    })
    print(requested, rows[-1], flush=True)

table = pd.DataFrame(rows)

nn_base = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1).fit(embeddings["2000"])
base_neighbors = nn_base.kneighbors(return_distance=False)[:, 1:]
for row_index, row in table.iterrows():
    key = str(row["n_rna_features"])
    Z = embeddings["2000"] if key == "2000" else embeddings[key]
    nn = NearestNeighbors(n_neighbors=K_NEIGHBORS + 1).fit(Z)
    neighbor_idx = nn.kneighbors(return_distance=False)[:, 1:]
    table.at[row_index, "kNN_overlap_vs_2000"] = np.mean([
        len(set(neighbor_idx[i]) & set(base_neighbors[i])) / K_NEIGHBORS
        for i in range(len(Z))
    ])
table.to_csv(TABLE_DIR / "tab22_hvg_sensitivity.csv", index=False)

numeric = table[table["n_rna_features"] != "all"].copy()
numeric["n_rna_features"] = numeric["n_rna_features"].astype(int)
numeric = pd.concat([
    numeric,
    table[table["n_rna_features"] == "all"].assign(n_rna_features=len(gex_idx)),
])

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
metrics = [
    ("ARI", "ARI"),
    ("kNN_overlap_vs_2000", "k-NN overlap (vs. 2000 HVG)"),
    ("silhouette_by_cell_type", "Silhouette"),
]
for ax, (column, title) in zip(axes, metrics):
    ax.plot(numeric["n_rna_features"], numeric[column], marker="o", linewidth=2)
    ax.axvline(2000, color="tab:red", linestyle="--", linewidth=1.5, label="2000 HVG")
    ax.set_title(title)
    ax.set_xlabel("Số RNA features")
    ax.set_ylabel(title)
    ax.grid(alpha=0.25)
    ax.legend()

fig.savefig(FIG_DIR / "fig22_hvg_sensitivity.png", dpi=200, bbox_inches="tight")
plt.close(fig)
