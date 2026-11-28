# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Course ML project (docs and team communication in Vietnamese). Multi-class, single-label classification of bone marrow `cell_type` from CITE-seq RNA + protein (GEO GSE194122: 90,261 cells, 13,953 GEX genes, 134 ADT proteins, 45 cell types, 9 donors, 4 sites). Compares Decision Tree, Gaussian NB, Softmax-Logistic, LinearSVC (plus `DummyClassifier(most_frequent)` baseline) on three representations: preprocessed raw features (~2,000 HVG + 134 ADT), PCA-90, and totalVI latent. Primary metric: Macro-F1. K-means clustering and a regression branch (Ridge / RandomForestRegressor on Softmax-Logistic teacher scores) are course-required side experiments.

## Source-of-truth documents

- `project_protocol.md` — **locked experimental protocol (v1.0)**. Donor splits, CV, class-benchmark rules, seeds, metrics, hyperparameter grids, leakage rules, test-unlock gates (G0–G5). Read the relevant section before implementing any split, CV, preprocessing, or model code; do not deviate silently.
- `Proposal_do_an_hoc_may_ban_cuoi_cung.md` — final proposal (preprocessing details: RNA normalize/log1p, ADT CLR, modality weighting, totalVI inductive inference, nested OOF for regression). `Proposal_hoan_thien_ke_hoach_va_phan_cong3.md` is an older version.

## Non-negotiable protocol rules (summary)

- Donor split 7/1/1: train `10886, 11466, 12710, 15078, 16710, 18303, 19593`; validation `13272`; test `28045`.
- Donor `28045` must never inform any decision (features, classes, hyperparameters, dimensions, calibration). It is opened only after everything is frozen.
- Random cell splits (4:1, 7:3, 6:4 × seeds `30` main, `42`/`52` sensitivity) use only the 7 train donors, stratified by `cell_type`. CV: `StratifiedKFold(3, shuffle=True, random_state=seed)` for random; `StratifiedGroupKFold(3)` grouped by `DonorID` for donor CV.
- Every fitted transform (HVG, scaling, PCA, totalVI, feature selection) is fit on train/fold-train only, inside the CV pipeline.
- Class benchmark `C_train` comes from train donors only (fold rule `m_f=2`; final `m = q_max + 2` computed from the real fold manifest, not hard-coded).
- `DonorID` and `Site` are never predictors.
- If stratification fails, stop and log it. Do not drop/merge classes or reshuffle seeds to make it run.
- Split/fold manifests are immutable; never overwrite old manifests or results.

## Data

- AnnData file: `data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad` (path set in `configs/data.yml`; `data/` is git-ignored).
- One matrix holds both modalities: split by `adata.var["feature_types"]` (`"GEX"` / `"ADT"`). `adata.X` is processed (RNA log-normalized); raw UMI counts are in `adata.layers["counts"]` (totalVI must use counts). Key obs columns: `cell_type`, `DonorID`, `Site`.
- Matrices are large and sparse: keep them `scipy.sparse` (CSR), avoid densifying the full matrix.

## Commands

```bash
# local env (uv; .venv is gitignored). requirements.txt mirrors environment.yml — keep both in sync
uv venv --python 3.10 .venv && uv pip install -r requirements.txt
# or conda: conda env create -f environment.yml && conda activate bone-marrow-ml
.venv/bin/python -m src.main       # full pipeline: load data -> splits -> eda (all settings in configs/, no CLI args)
.venv/bin/python -m src.main -v    # same, then print paths of every generated .png (the only CLI flag)
# outputs: results/splits/, results/eda/<step>/{report.md,tables/,figures/}, results/runs/<timestamp>/run.yaml (configs, methods,
# package versions, git commit); exit 1 if any check fails. All paths are relative to the repo root.
```

No test suite, linter, or build exists. `report/report.tex` and `presentation/presentation.tex` are LaTeX (compiled PDFs are committed).

## Layout and status

- `src/<stage>/` holds reusable functions; `scripts/run_*.py` are entry points that add the repo root to `sys.path` and import `src.*`; `notebooks/NN_*.ipynb` mirror the pipeline stages in order (00 smoke test → 07 regression; `notebook_template.ipynb` is the template).
- Outputs go to `results/tables/tabNN_*.csv` and `results/figures/figNN_*.png` (numbered, CSVs written with `utf-8-sig`). Logs go to `results/logs/` (`*.log` ignored).
- EDA uses a plugin interface in `src/eda/base.py`: each step is an `EDAStep` subclass with `@register` in its own `src/eda/<module>.py` (auto-imported by `src/eda/__init__.py`) and `run(ctx) -> EDAResult` (tables, figures + captions, pass/fail checks, numeric findings). Theory lives in `docs/eda/<step>.md` (never in code); `save_result` embeds it into `report.md`. Shared plotting helpers in `src/eda/plots.py`. Selecting methods = `eda.steps` in `configs/eda.yaml`; params per step under `eda.params.<name>`. Stats that could drive preprocessing decisions use `ctx.scope_mask("train")`.
- `src/main.py` runs `STAGES` in order (`splits` then `eda`); each stage is `fn(load_data, data_key) -> {step: result}`. Every step goes through `base.run_step`, which checkpoints to `<out>/<step>/checkpoint.json` keyed by sha256(data file, step params, step source + base.py + plots.py, docs); unchanged steps are skipped and the AnnData is only loaded if some step must run. Editing any of those inputs invalidates that step's checkpoint.
- `src/data/splits.py` builds every protocol split (donor 7/1/1, donor CV, `C_train` with `m = q_max + 2` from the real folds, random 3 ratios × 3 seeds) into `results/splits/tables/assignments.csv`. The manifest is immutable: a rerun producing a different `assignments_sha256` aborts. Donor lists come only from `configs/splits.yaml` (also used by `src/eda/base.py`).
- Legacy stage-1 code (`src/data/eda_tools.py`, `src/visualization/eda_plots.py`, `results/tables/tab0*`, `results/figures/fig0*`, notebook 01) predates the interface and contains known errors: it labels provider `X` as log-normalized (GEX `X` is actually `counts / GEX_size_factors`), treats the 36 GEX↔ADT name collisions as duplicate genes, and "locks" 33 classes using all 9 donors (protocol violation). The `run_classification/clustering/regression.py` scripts, configs other than `data.yml`, and notebooks 02–07 are empty placeholders.
- Per protocol, hyperparameter grids and convergence settings belong in the matching `configs/*.yaml`.
- `agents-stuff/` is git-ignored scratch space for agent-generated temporary files.
