# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Course ML project (docs and team communication in Vietnamese). Multi-class, single-label classification of bone marrow `cell_type` from CITE-seq RNA + protein (GEO GSE194122: 90,261 cells, 13,953 GEX genes, 134 ADT proteins, 45 cell types, 9 donors, 4 sites). Classifiers (`DummyClassifier` baseline + Decision Tree, GaussianNB, Softmax–Logistic, LinearSVC; §5.3) each run on the P = 2,134-feature input (2,000 HVG + 134 ADT), PCA and totalVI. Primary metric: Macro-F1. K-Means clustering and a regression branch (Softmax–Logistic teacher score as continuous target; Ridge + RandomForestRegressor) are course-required.

## Source of truth

- **Only `Proposal_do_an_hoc_may_ban_cuoi_cung.md`** (the final plan) defines methods. Before implementing a step, find the section it implements and cite it (§) in the step's docs. Do not add analyses or rules the final plan does not mention; if it is silent on a needed detail, ask the user or mark it explicitly as a team choice.
- `Proposal_hoan_thien_ke_hoach_va_phan_cong3.md` and `project_protocol.md` are NOT authoritative. Existing code and docs were written against `Proposal_hoan_thien_ke_hoach_va_phan_cong3.md` (its § numbers, 33-class scope, seurat HVG, d ∈ {30, 50, 100}); migrate them to the final plan step by step and update the § citations as you go.

## Final-plan rules

- §4 class scope (train-only): `C_train = {c : N_d,c ≥ m}`, `m = q_max + 2`, `N_d,c` = number of the 7 train donors containing class c, `q_max` = largest number of validation donors in one CV fold (expected ≤ 3 → m = 5). Inside each CV fold the class set uses only fold-train donors with `m_f = 2`. Never use labels of donors 13272/28045 to define classes.
- §6 Table 2 donor split: train `10886, 11466, 12710, 15078, 16710, 18303, 19593`; validation `13272` (7,365 cells; the plan's 6,767 is the old 33-class scope); test `28045` (11,035; plan's 10,481 = old scope). Validation/test are not assumed to contain every class (report coverage). Test donor is opened only after benchmark, preprocessing, parameters and models are locked.
- §6 donor CV: `StratifiedGroupKFold` 3 folds on the 7 train donors if donor-disjoint with reasonable class coverage, else `GroupKFold`; report per-fold coverage. Hyperparameters are chosen by CV inside train; donor validation only picks the final config.
- §6 random splits: cells of `C_train` from the **7 train donors only** (never 13272/28045), stratified by `cell_type`, train:validation 4:1 / 7:3 / 6:4; plan seeds 30, 42, 52 (30 = reference).
- §5.1 preprocessing (fit on train/fold-train only): 2,000 HVG with scanpy `flavor="seurat_v3"` on `layer="counts"`; RNA `normalize_total(10,000)` over all genes → `log1p` → keep the locked HVG; ADT CLR per cell with pseudocount 1; z-score. Modality weighting: A (plain concat) = baseline, B (each block × 1/sqrt(trace of train covariance)) = sensitivity check; B met the §5.1 A→B switch rule, so the team locked B for the PCA branch only (`configs/pca.yaml` `modality_weighting`), raw P = 2,134 stays A. `DonorID`/`Site` are not predictors.
- §5.2 PCA: fit on train; main d = smallest number of PCs reaching 90% cumulative EVR on train (also report 80%, 95%); visualize PC1–PC4 (6 pairs) on the same sampled cells/seed for every representation.
- §5.1/§5.2 totalVI: counts of the locked HVG + 134 ADT, `batch_key=None`, seed 30, `max_epochs=400`, early stopping on `elbo_validation` (patience 45), `train_size=0.9`; grid `n_latent` = 16, 32, 64 chosen by donor-validation ELBO; hold-out cells only pass through the frozen encoder.
- §5.3 classifier grids: Decision Tree `criterion` gini/entropy, `max_depth` 10/20/None, `min_samples_leaf` 5/20, `class_weight` None/balanced; GaussianNB `var_smoothing` 1e-9/1e-8/1e-7; Softmax–Logistic L2, `C` 0.1/1/10, `class_weight` None/balanced, `lbfgs`; LinearSVC `C` 0.1/1/10, `class_weight` None/balanced.

## Team decisions (deviations / deferrals)

- K-Means (§5.3) is dropped from the project. Course midterm requirement = dimensionality reduction + visualization and ≥ 2 finished models for classification or regression: the midterm run enables GaussianNB + Softmax–Logistic (+ Dummy baseline); Decision Tree is implemented but disabled in config, LinearSVC deferred to end of term (§8.4 GĐ2/GĐ4 list four classifiers before the midterm — disclose the deviation).
- Notebooks (`notebooks/*.ipynb`) and their Colab exports (`src/reduction/03_pca.py`, `src/models/04_decisiontree.py`, `src/models/05_naivebayes.py`) are kept but not used; everything runs through `python -m src.main`.
- totalVI embedding = all latent dims (no ΔNLL dim ranking / dim selection).
- §8.4 pilot dropped: `TotalVIPilotStep` code kept but removed from `src/main.py`.
- totalVI is used only in the donor protocol (`representations_by_protocol`): the encoder was trained on all 7 train donors, so random-split validation cells were seen (§5.1 "train partition tương ứng"); donor-CV folds were also seen — disclosed limitation.
- Keep 2,000 HVG although n_hvg = 1,000 is equivalent (within fold noise): deliberate deviation from the §5.1 "fewer features" clause (documented in `docs/preprocessing_sensitivity.md`).

## Data

- AnnData file: `data/raw/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad` (path set in `configs/data.yml`; `data/` is git-ignored).
- One matrix holds both modalities: split by `adata.var["feature_types"]` (`"GEX"` / `"ADT"`). `adata.X` is provider-processed (verified: GEX `X` = `counts / GEX_size_factors`, no log; ADT `X` = log1p(counts / geometric mean incl. isotypes)); raw UMI counts are in `adata.layers["counts"]` (totalVI must use counts). Key obs columns: `cell_type`, `DonorID`, `Site`.
- Matrices are large and sparse: keep them `scipy.sparse` (CSR), avoid densifying the full matrix.

## Commands

```bash
# local env (uv; .venv is gitignored). requirements.txt mirrors environment.yml — keep both in sync
uv venv --python 3.10 .venv && uv pip install -r requirements.txt
# or conda: conda env create -f environment.yml && conda activate bone-marrow-ml
python -m src.main       # full pipeline: eda -> splits -> reduction (preprocessing, PCA, totalVI) -> classification; all settings in configs/
python -m src.main -v    # same, then print paths of every generated .png
python -m src.main --stage splits --stage classification  # only the chosen STAGES (repeatable); errors if a prerequisite output is missing
run.bat [download | pipeline [stage...]]  # Windows one-stop: uv .venv + install, download data (gdown), then pipeline; no args = menu (all / one stage / splits+classification / download)
# python = .venv\Scripts\python (Windows, the default target) or .venv/bin/python (macOS/Linux)
# outputs: results/eda/<step>/, results/splits/, results/reduction/<step>/ (each: report.md, tables/, figures/,
# checkpoint.json), results/runs/<timestamp>/run.yaml (configs, methods,
# package versions, git commit); exit 1 if any check fails. Every run prints result dirs and opens
# results/index.html (git-ignored gallery of the run's figures + report links) in the browser. All paths are relative to the repo root.
```

No test suite, linter, or build exists. `report/report.tex` and `presentation/presentation.tex` are LaTeX (compiled PDFs are committed).

## Layout and status

- `src/<stage>/` holds reusable functions; `notebooks/NN_*.ipynb` are kept but unused (see Team decisions).
- Outputs go to `results/tables/tabNN_*.csv` and `results/figures/figNN_*.png` (numbered, CSVs written with `utf-8-sig`). Logs go to `results/logs/` (`*.log` ignored).
- EDA uses a plugin interface in `src/eda/base.py`: each step is an `EDAStep` subclass with `@register` in its own `src/eda/<module>.py` (auto-imported by `src/eda/__init__.py`) and `run(ctx) -> EDAResult` (tables, figures + captions, pass/fail checks, numeric findings). Theory lives in `docs/eda/<step>.md` (never in code); `save_result` embeds it into `report.md`. Shared plotting helpers in `src/eda/plots.py`. Selecting methods = `eda.steps` in `configs/eda.yaml`; params per step under `eda.params.<name>`.
- `src/main.py` runs `STAGES` in main-proposal order (`eda` → `splits` → `reduction`) through the generic `src/eda/runner.run_steps`; one `EDAContext` per stage lets steps share cached intermediates (e.g. `preprocessing.fitted(ctx)`). Every step goes through `base.run_step`, which checkpoints to `<out>/<step>/checkpoint.json` keyed by sha256(data file, params, step source + base.py + plots.py, docs, and files listed in `step.depends`); unchanged steps are skipped and the AnnData is only loaded if some step must run. A recomputed step wipes its old output dir first.
- `src/data/splits.py` (§4, §6) builds donor 7/1/1, donor CV (StratifiedGroupKFold if its min fold coverage ≥ GroupKFold's, else GroupKFold; currently GroupKFold, q_max = 3 → m = 5 → 34 classes in `C_train`), per-fold class sets (`classes_in_donors`, m_f = 2), random 3 ratios × seed 30 inside C_train ∩ 7 train donors + inner StratifiedKFold, into `results/splits/tables/assignments.csv` (`in_scope` = label ∈ C_train) with a sha256 manifest. Donor lists come only from `configs/splits.yaml` (also used by `src/eda/base.py`).
- Legacy stage-1 code (`src/data/eda_tools.py`, `src/visualization/eda_plots.py`, `results/tables/tab0*`, `results/figures/fig0*`, notebook 01) predates the interface and contains known errors: it labels provider `X` as log-normalized (GEX `X` is actually `counts / GEX_size_factors`), treats the 36 GEX↔ADT name collisions as duplicate genes,. The `run_classification/clustering/regression.py` scripts, configs other than `data.yml`, and notebooks 02–07 are empty placeholders.
- `src/preprocessing/pipeline.py` (§5.1): `Preprocessor` fit on train rows only — normalize_total(1e4)+log1p over all genes, 2,000 HVG (`flavor="seurat_v3"` on counts), ADT CLR, `StandardScaler`; reused later inside every split/fold. `src/reduction/pca.py` (§5.2): block weighting B (`modality_weights`, shared with classification/sensitivity), full PCA on donor-train cells, d at 80/90/95% EVR (PCA-90 = main d), PC1–PC4 6 pairs on a shared 5,000-cell sample, MI kNN (k 3/5/10), silhouette; saves 64 PCs to `pca.npz`. `src/classification/` (§5.3, §6): Dummy/DecisionTree/GaussianNB/Softmax–Logistic grids from `configs/classification.yaml`, raw (A) / PCA-90 (B) refit per fold / totalVI (`selected_n_latent()`, donor protocol only), CV-in-train selection with one-step `C` expansion at the grid edge (`expand_at_edge`), per-fold train metrics + §6 overfitting flag, Softmax calibration (Brier/log-loss/reliability), refit-time anomaly check, Macro-F1 on C_train + coverage. `src/evaluation/sensitivity.py` (§5.1, §5.2): `preprocessing_sensitivity`, `modality_weighting` (A vs B), `pca_dimension` (PCA-80/90/95), written to `results/classification/<step>/`. Neither touches test donor 28045.
- Theory docs: `docs/eda/<step>.md` for EDA steps, `docs/<step>.md` for splits/preprocessing/pca/totalvi/totalvi_pilot/totalvi_eval/classification/preprocessing_sensitivity/modality_weighting/pca_dimension.
- `src/totalvi/` (§5.1, §5.2): `train.py` (counts AnnData of the train HVG + 134 ADT, `TOTALVI` fit, `batch_key` null, max_epochs 400 + early stopping 45, `SaveCheckpoint` best-model checkpoints in git-ignored `checkpoints/totalvi/` keyed by step/d/seed/train cells; resumes from the latest checkpoint keeping the KL-warmup position; keeps the final model + `train_info.json` in `final/` so rerunning the step (e.g. report edits) only reloads; the 3 n_latent configs train in parallel via `joblib`, `n_jobs` in config), `encoder.py` (posterior-mean z; `load_embedding(d)` for classification), `step.py` (`totalvi` n_latent 16/32/64 on all donor-train cells, selected by donor-validation ELBO → `selected.json`; `TotalVIPilotStep` kept but not run — team dropped the pilot), `evaluate.py` (`totalvi_eval`, library metrics only: scvi `get_reconstruction_error`/`get_elbo` + posterior-predictive MAE/calibration (Gayoso 2021) on donor validation vs same-size train, scib-metrics `Benchmarker` PCA vs totalVI, latent stats, `pca.association`; exports `encoder_params/d<n>.pkl`). Team decision: all latent dims are the embedding; no ΔNLL dim ranking / 6-dim selection (deviation from §5.2). PCA saves `pca/embeddings/pca.npz` (d ≤ 100). Models (`*.pt`) and `embeddings/*.npz` are git-ignored; checkpoints list every output file and rerun if one is missing.
- OS-specific code lives only in `src/system.py` (Windows is the default target): peak RAM, UTF-8 stdout. totalVI trains on CPU on every OS (`configs/totalvi.yaml`). Serialize paths with `.as_posix()`; `.gitattributes` forces LF so checkpoint hashes match across OSes.
- Hyperparameter grids and settings belong in the matching `configs/*.yaml`.
- `.agents/` is git-ignored scratch space for agent-generated temporary files (`agents-stuff` is a temporary git-ignored symlink to it).
