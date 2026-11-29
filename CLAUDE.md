# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Course ML project (docs and team communication in Vietnamese). Multi-class, single-label classification of bone marrow `cell_type` from CITE-seq RNA + protein (GEO GSE194122: 90,261 cells, 13,953 GEX genes, 134 ADT proteins, 45 cell types, 9 donors, 4 sites). Classifiers from three groups (base choice: GaussianNB, multinomial Logistic Regression, RBF SVM; re-selectable from the §5.3 list), each run on the 2,134-feature input (2,000 HVG + 134 ADT), PCA and totalVI. Primary metric: Macro-F1. K-Means clustering and a regression branch (score of one classifier as continuous target; Ridge + RandomForestRegressor) are course-required.

## Source of truth

- **Only `Proposal_hoan_thien_ke_hoach_va_phan_cong3.md`** defines methods. Before implementing a step, find the section it implements and cite it (§) in the step's docs. Do not add analyses or rules the main file does not mention; if it is silent on a needed detail, ask the user or mark it explicitly as a team choice.
- `project_protocol.md` and `Proposal_do_an_hoc_may_ban_cuoi_cung.md` are NOT authoritative (they introduce rules such as train-only `C_train`, `m = q_max + 2`, StratifiedGroupKFold, PCA-90 that conflict with the main file). Ignore them where they differ.

## Main-file rules used so far

- §4 class scope: classes present in ≥ 7 of 9 donors → 33 classes (85,787 cells), an exploratory benchmark disclosed as using all labels; the 45-class data is kept.
- §6 Table 2 donor split: train `10886, 11466, 12710, 15078, 16710, 18303, 19593` (68,539 cells in scope); validation `13272` (6,767); test `28045` (10,481), each with all 33 classes. Test donor is evaluated only after configs/hyperparameters are locked.
- §6 donor CV: `GroupKFold` 3 folds on the 7 train donors; report class coverage per fold.
- §6 random splits: stratified by `cell_type`, train:validation 4:1 / 7:3 / 6:4, ≥ 3 fixed seeds; hyperparameters chosen by CV inside train.
- §5/§6: HVG, scaling, PCA, totalVI and every preprocessing statistic are fit on train/fold-train only. Default HVG = dispersion on log data (seurat_v3 only with counts input). `DonorID`/`Site` are not predictors.

## Data

- AnnData file: `data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad` (path set in `configs/data.yml`; `data/` is git-ignored).
- One matrix holds both modalities: split by `adata.var["feature_types"]` (`"GEX"` / `"ADT"`). `adata.X` is provider-processed (verified: GEX `X` = `counts / GEX_size_factors`, no log; ADT `X` = log1p(counts / geometric mean incl. isotypes)); raw UMI counts are in `adata.layers["counts"]` (totalVI must use counts). Key obs columns: `cell_type`, `DonorID`, `Site`.
- Matrices are large and sparse: keep them `scipy.sparse` (CSR), avoid densifying the full matrix.

## Commands

```bash
# local env (uv; .venv is gitignored). requirements.txt mirrors environment.yml — keep both in sync
uv venv --python 3.10 .venv && uv pip install -r requirements.txt
# or conda: conda env create -f environment.yml && conda activate bone-marrow-ml
python -m src.main       # full pipeline: eda -> splits -> reduction (preprocessing, PCA, totalVI pilot + full); all settings in configs/, no CLI args
python -m src.main -v    # same, then print paths of every generated .png (the only CLI flag)
# python = .venv\Scripts\python (Windows, the default target) or .venv/bin/python (macOS/Linux)
# outputs: results/eda/<step>/, results/splits/, results/reduction/<step>/ (each: report.md, tables/, figures/,
# checkpoint.json), results/runs/<timestamp>/run.yaml (configs, methods,
# package versions, git commit); exit 1 if any check fails. All paths are relative to the repo root.
```

No test suite, linter, or build exists. `report/report.tex` and `presentation/presentation.tex` are LaTeX (compiled PDFs are committed).

## Layout and status

- `src/<stage>/` holds reusable functions; `notebooks/NN_*.ipynb` mirror the pipeline stages in order (00 smoke test → 07 regression; `notebook_template.ipynb` is the template).
- Outputs go to `results/tables/tabNN_*.csv` and `results/figures/figNN_*.png` (numbered, CSVs written with `utf-8-sig`). Logs go to `results/logs/` (`*.log` ignored).
- EDA uses a plugin interface in `src/eda/base.py`: each step is an `EDAStep` subclass with `@register` in its own `src/eda/<module>.py` (auto-imported by `src/eda/__init__.py`) and `run(ctx) -> EDAResult` (tables, figures + captions, pass/fail checks, numeric findings). Theory lives in `docs/eda/<step>.md` (never in code); `save_result` embeds it into `report.md`. Shared plotting helpers in `src/eda/plots.py`. Selecting methods = `eda.steps` in `configs/eda.yaml`; params per step under `eda.params.<name>`.
- `src/main.py` runs `STAGES` in main-proposal order (`eda` → `splits` → `reduction`) through the generic `src/eda/runner.run_steps`; one `EDAContext` per stage lets steps share cached intermediates (e.g. `preprocessing.fitted(ctx)`). Every step goes through `base.run_step`, which checkpoints to `<out>/<step>/checkpoint.json` keyed by sha256(data file, params, step source + base.py + plots.py, docs, and files listed in `step.depends`); unchanged steps are skipped and the AnnData is only loaded if some step must run. A recomputed step wipes its old output dir first.
- `src/data/splits.py` builds the main-file splits (33-class scope, donor 7/1/1, GroupKFold, random 3 ratios × 3 seeds + inner StratifiedKFold) into `results/splits/tables/assignments.csv` with a sha256 manifest. Donor lists come only from `configs/splits.yaml` (also used by `src/eda/base.py`).
- Legacy stage-1 code (`src/data/eda_tools.py`, `src/visualization/eda_plots.py`, `results/tables/tab0*`, `results/figures/fig0*`, notebook 01) predates the interface and contains known errors: it labels provider `X` as log-normalized (GEX `X` is actually `counts / GEX_size_factors`), treats the 36 GEX↔ADT name collisions as duplicate genes,. The `run_classification/clustering/regression.py` scripts, configs other than `data.yml`, and notebooks 02–07 are empty placeholders.
- `src/preprocessing/pipeline.py` (§5.1): `Preprocessor` fit on train rows only — normalize_total(1e4)+log1p over all genes, 2,000 HVG (`flavor="seurat"`), ADT CLR, `StandardScaler`; reused later inside every split/fold. `src/reduction/pca.py` (§5.2): PCA fit on donor-split train, 711 components (d ∈ {30, 50, 100} are prefixes), EVR/score stats, PC1–PC6 15 pairs, MI/η²/Kruskal/silhouette. Neither touches test donor 28045.
- Theory docs: `docs/eda/<step>.md` for EDA steps, `docs/<step>.md` for splits/preprocessing/pca/totalvi/totalvi_pilot/totalvi_eval.
- `src/totalvi/` (§5.1, §5.2): `train.py` (counts AnnData of the train HVG + 134 ADT, `TOTALVI` fit, `batch_key` null, max_epochs 400 + early stopping 45, `SaveCheckpoint` best-model checkpoints in git-ignored `checkpoints/totalvi/` keyed by step/d/seed/train cells; resumes from the latest checkpoint keeping the KL-warmup position; keeps the final model + `train_info.json` in `final/` so rerunning the step (e.g. report edits) only reloads; the 3 n_latent configs train in parallel via `joblib`, `n_jobs` in config), `encoder.py` (posterior-mean z; `load_embedding(d)` for classification), `step.py` (`totalvi_pilot` 10k cells d=30, then `totalvi` d=30/50/100 on donor-split train), `evaluate.py` (`totalvi_eval`, library metrics only: scvi `get_reconstruction_error`/`get_elbo` + posterior-predictive MAE/calibration (Gayoso 2021) on donor validation vs same-size train, scib-metrics `Benchmarker` PCA vs totalVI, latent stats, `pca.association`; exports `encoder_params/d<n>.pkl`). Team decision: all latent dims are the embedding; no ΔNLL dim ranking / 6-dim selection (deviation from §5.2). PCA saves `pca/embeddings/pca.npz` (d ≤ 100). Models (`*.pt`) and `embeddings/*.npz` are git-ignored; checkpoints list every output file and rerun if one is missing.
- OS-specific code lives only in `src/system.py` (Windows is the default target): peak RAM, UTF-8 stdout. totalVI trains on CPU on every OS (`configs/totalvi.yaml`). Serialize paths with `.as_posix()`; `.gitattributes` forces LF so checkpoint hashes match across OSes.
- Hyperparameter grids and settings belong in the matching `configs/*.yaml`.
- `agents-stuff/` is git-ignored scratch space for agent-generated temporary files.
