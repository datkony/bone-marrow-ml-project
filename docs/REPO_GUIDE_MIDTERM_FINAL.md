# Repository guide for the midterm and final

Updated: 8 December 2026. Repository snapshot: `f8abaf1`.

This guide explains the project, the work already implemented, Nguyễn Hải Yến’s responsibilities, and the remaining work for the final. It separates the course requirements from the team’s experimental choices. For the midterm, the practical priority is to explain and present the existing work accurately; the totalVI CV limitation does not require discarding the trained models.

The course requirements below come from [Projects_Ideas_extracted.txt](../Projects_Ideas_extracted.txt), especially sections 2.1–2.4 and “YÊU CẦU ĐẾN BÀI THI GIỮA KỲ”. Implementation details come from the current source, configuration, and saved results. This guide records existing work and recommendations; it does not change the experimental protocol.

## 1. What the project does

The task is supervised, multiclass, single-label classification of bone marrow cells. Given one cell’s RNA and protein measurements, a classifier predicts its `cell_type`, such as `CD14+ Mono`, `HSC`, or `Reticulocyte`.

The Bone Marrow CITE-seq dataset contains:

| Item | Size or meaning |
|---|---|
| Cells | 90,261 |
| RNA measurements | 13,953 genes |
| Protein measurements | 134 antibody-derived tags, or ADT |
| Original cell types | 45 |
| Donors | 9 people |
| Sites | 4 collection/measurement sites |
| Active classification benchmark | 34 classes selected using training-donor labels only |

The scientific question is whether dimensionality reduction produces useful features for classical classifiers, and how results differ when validation cells come from a different donor rather than the same donor pool.

Three feature representations are compared:

| Representation | Input to the classifier |
|---|---|
| Full preprocessed input, called `raw` in code | 2,000 selected RNA genes + 134 proteins = 2,134 features |
| PCA-90 | The smallest number of principal components retaining at least 90% of training variance |
| totalVI | A learned joint RNA–protein representation; the selected model has 16 dimensions |

Here, `raw` means the full **preprocessed feature representation**, not untreated counts. totalVI is a feature-learning method, not the final cell-type classifier. Gaussian Naïve Bayes or Softmax Logistic Regression predicts labels from its embeddings.

Macro-F1 is the primary classification metric. It averages F1 equally across benchmark classes, so rare classes matter alongside common ones. Accuracy, per-class results, coverage, confusion matrices, and calibration provide additional information.

## 2. How the repository is organized

The active pipeline is:

```text
Counts and metadata
    → EDA and integrity audit
    → donor/random assignments and class scope
    → preprocessing, PCA, totalVI, embedding diagnostics
    → classifiers and sensitivity experiments
    → tables, figures, checks, reports, and a run manifest
```

| Location | Purpose |
|---|---|
| [README.md](../README.md) | Overview, responsibilities, data/model download links |
| [HUONG_DAN.txt](../HUONG_DAN.txt) | Setup, data placement, running instructions, troubleshooting |
| [run.bat](../run.bat) | Windows setup/download/run menu and experiment scenarios |
| [src/main.py](../src/main.py) | Active pipeline entry point |
| [configs/](../configs/) | Data paths, splits, preprocessing, training, and classifier settings |
| [src/eda/](../src/eda/) | Integrity, audit, labels, feature statistics, report/checkpoint infrastructure |
| [src/data/splits.py](../src/data/splits.py) | Donor splits, CV assignments, random splits, and class selection |
| [src/preprocessing/pipeline.py](../src/preprocessing/pipeline.py) | Train-fitted HVG selection, RNA normalization, ADT CLR, scaling |
| [src/reduction/pca.py](../src/reduction/pca.py) | PCA, explained variance, plots, and label associations |
| [src/totalvi/](../src/totalvi/) | Training, encoding, model selection, and embedding diagnostics |
| [src/classification/](../src/classification/) | Feature building, classifier tuning, fitting, and evaluation |
| [src/evaluation/sensitivity.py](../src/evaluation/sensitivity.py) | Preprocessing, modality-weighting, and PCA-dimension sensitivity |
| [results/](../results/) | Saved reports, tables, figures, checks, and run manifests |
| [report/](../report/) | LaTeX report source and compiled PDF |
| [presentation/](../presentation/) | LaTeX presentation source and compiled PDF |

Notebooks and the numbered Colab-export scripts are retained as reference work. They are not the active execution path. Regression and clustering launcher/config files are placeholders, not completed experiments. The earlier UI was removed.

Normal execution uses `python -m src.main` or `run.bat`. Individual stages can be requested, for example:

```powershell
.venv\Scripts\python.exe -m src.main --stage classification
```

Read the setup guide first. Running a stage can recompute and replace its generated outputs. Checkpoints skip unchanged steps; run manifests record configurations and package versions. Large data, trained models, and embeddings are distributed separately through the README links rather than committed to Git.

## 3. Midterm requirements and current coverage

The course’s midterm section asks for the required documents, completed dataset selection and preprocessing, and progress through reduction/visualization with at least two completed models for the classification or regression task. Section 2.2 describes at least two reduction methods for the classification project.

| Requirement | Existing work | Submission action |
|---|---|---|
| Dataset selection and description | Dataset, modality structure, donor/site/class summaries | Explain the input, target, and benchmark scope |
| Completed preprocessing | Integrity checks, HVGs, RNA normalization, ADT CLR, scaling | Explain why processing starts from counts |
| Reduction and visualization | PCA and totalVI, six pairs of four plotting axes, statistics and label associations | Explain what each method preserves and what its plots mean |
| At least two classification models | Gaussian NB and Softmax Logistic Regression | Explain methods, settings, results, and overfitting |
| Report | [report.tex](../report/report.tex) and [report.pdf](../report/report.pdf) exist | Correct the interpretation issues in section 8 below |
| Presentation | [presentation.tex](../presentation/presentation.tex) and [presentation.pdf](../presentation/presentation.pdf) exist | Keep claims consistent with the report |
| Source and text instructions | Pipeline, configs, README, `HUONG_DAN.txt`, `run.bat` | Check that the intended run instructions work |

Dummy is a useful baseline; the two substantive midterm classifiers are Gaussian NB and Logistic Regression. totalVI does not replace either classifier.

The supplied course document does not explicitly require CV, a donor-disjoint split, or an independent reserved-test evaluation for the midterm. Those are experimental design choices. Their limitations still need to be stated accurately.

The course also says every member must implement and explain at least one method studied in class. The README assigns totalVI to Yen; confirm instructor acceptance if totalVI was not a taught or approved method.

The requested report format is approximately 15–20 A4 pages, Times New Roman 13, justified, with 1.3–1.5 line spacing. Existing team notes refer to a different body-page target. Check the submission format against the instructor’s latest instructions rather than assuming the team target is an approved exception.

## 4. Work already implemented

| Area | Completed work | Evidence / boundary |
|---|---|---|
| Data integrity | Schema, metadata, finite/nonnegative/integer counts, feature identity, provider transformation checks | [Integrity report](../results/eda/integrity/report.md); saved checkpoint records 19/19 checks passing |
| EDA | Class imbalance, donor/site composition, cross-tabulations, feature statistics and plots | [EDA outputs](../results/eda/) |
| Class scope | Training-only class selection; fold-specific class sets and coverage | [Split report](../results/splits/report.md); active benchmark has 34 classes |
| Splits | Seven train donors, one validation, one reserved test; three-fold donor CV; three random ratios using seed 30 | [Split config](../configs/splits.yaml) |
| Preprocessing | 2,000 HVGs using `seurat_v3` counts; RNA normalization to 10,000 then log1p; ADT CLR; z-score | [Preprocessing report](../results/reduction/preprocessing/report.md) |
| PCA | EVR at 80/90/95%, four-axis plots, statistics, label associations, silhouette | [PCA report](../results/reduction/pca/report.md) |
| totalVI | Separate 16/32/64-dimensional models; validation-ELBO selection; saved models and embeddings | [Training report](../results/reduction/totalvi/report.md); saved checkpoint records 25/25 checks passing |
| Embedding diagnostics | Reconstruction, posterior-predictive diagnostics, latent statistics, Z-PC plots, scIB comparison | [Evaluation report](../results/reduction/totalvi_eval/report.md); saved checkpoint records 7/7 checks passing |
| Classification | Dummy, Gaussian NB, Logistic; grids, CV selection, one-step Logistic grid expansion, refit and validation predictions | [Classification report](../results/classification/report.md) |
| Error analysis | Per-class scores, confusion matrices, train/validation gaps, operational overfitting flags | Classification tables and figures |
| Probability analysis | Logistic Brier scores, log-loss, reliability plots | Evaluates calibration; does not fit a probability calibrator |
| Sensitivity | HVG count, normalization target, CLR pseudocount, block weighting A/B, PCA EVR thresholds | [Sensitivity summary](../results/classification/SUMMARY_classification_sensitivity.md) |
| Reproducibility | Configuration files, checkpoints, source/data hashes, run manifests, downloadable assets | [Run manifests](../results/runs/) and README |
| Deliverables | Report, slides, setup instructions, Windows launcher | Present; final content/format review remains |

Saved passing checks are evidence about the recorded runs, not proof that every scientific claim is established or that a full automated test suite exists. Some older checklists still contain stale UI, assignment, and pending-work entries.

Decision Tree is implemented in the classifier configuration but disabled for the midterm. LinearSVC and the regression branch are not completed. K-Means was dropped by team decision; this is separate from the course’s clustering requirement.

## 5. Yen’s responsibilities

The [README assignment](../README.md) gives Nguyễn Hải Yến responsibility for data/count/metadata checks, class-selection rules, totalVI with frozen inference, and donor/site analysis. This describes assigned responsibility, not sole Git authorship: much of the integrated implementation is committed under `ad`, including work on the `Yen` branch.

### 5.1 Establish what the measurements mean

The input AnnData contains both provider-processed `X` and raw `layers["counts"]`. These cannot be used interchangeably.

The integrity work establishes that:

- RNA `X` matches counts divided by supplied size factors; it is not already log-transformed.
- Protein `X` matches a provider transformation involving a geometric mean and isotype controls, not the project’s intended CLR.
- The 36 overlapping RNA/protein names represent measurements in different modalities, not duplicate genes within the same modality.
- Raw counts are finite, nonnegative integers. Zeros are valid measurements, not automatically missing data.

These findings explain why the pipeline starts from counts and applies explicit transformations. The relevant implementation is [integrity.py](../src/eda/integrity.py).

### 5.2 Explain donors, sites, labels, and benchmark classes

Cells from one donor are related observations. Randomly splitting cells can put that donor on both sides; holding out a donor asks a different question about transfer to another person.

The original data has 45 labels. The active benchmark chooses classes using only the seven training donors: the threshold is `m = q_max + 2`, currently 5 donors, producing 34 classes. Each CV fold uses a class set defined from its own training donors.

The older 33-class rule in descriptive outputs is historical, not the active benchmark. All-cell descriptive EDA must not be confused with using validation/test labels to select training classes. See [labels.py](../src/eda/labels.py) and [splits.py](../src/data/splits.py).

Donor and site are metadata for splitting and analysis, not predictive features. Their effects are partly confounded: an association with donor does not by itself isolate a technical batch effect from differences in cell composition or biology.

### 5.3 Learn a joint RNA–protein representation with totalVI

totalVI is a probabilistic generative model with an encoder and decoder. The encoder produces a short vector for each cell; the decoder models the observed RNA and protein counts. Training balances reconstruction and a latent-distribution penalty through ELBO. Cell-type labels are not supplied to totalVI.

The existing experiment uses:

| Choice | Setting |
|---|---|
| RNA input | Counts for the locked 2,000 HVGs |
| Protein input | Counts for all 134 ADT features |
| External transforms | No log1p, CLR, or z-score applied to totalVI inputs |
| Development pool | All 71,861 cells from the seven training donors, without cell-type filtering |
| Internal split | 90% for weight updates; 10% for training validation/early stopping |
| Dimensions tested | 16, 32, 64 |
| Training | Seed 30; CPU; maximum 400 epochs; early-stopping patience 45 |
| Batch variable | None; donor/site is not supplied as a batch covariate |
| Dimension selection | Highest ELBO on external validation donor `13272` |
| Exported feature vector | Posterior mean of all selected latent dimensions |

Saved external-validation ELBO values are approximately −1379.67, −1388.76, and −1383.55 for dimensions 16, 32, and 64. Higher is better, so dimension 16 is selected in [selected.json](../results/reduction/totalvi/selected.json).

All three models reached 400 epochs; early stopping did not trigger. The selected dimension is the best under the tested settings and budget, not an established universal optimum. Only one seed was run.

### 5.4 Know the main files and outputs

| File | What Yen should be able to explain |
|---|---|
| [train.py](../src/totalvi/train.py) | Counts-based AnnData construction, training settings, checkpoint/restart behavior |
| [step.py](../src/totalvi/step.py) | Running dimensions, selecting by ELBO, exporting features, input/inference checks |
| [encoder.py](../src/totalvi/encoder.py) | Loading models and embeddings; frozen posterior-mean encoding |
| [evaluate.py](../src/totalvi/evaluate.py) | Reconstruction, posterior-predictive diagnostics, latent statistics, scIB |
| [totalvi.yaml](../configs/totalvi.yaml) | Training and evaluation settings |
| [totalvi.md](totalvi.md) | Method and verification documentation |

Each embedding file stores `z_train`, `z_val`, `cell_id_train`, and `cell_id_val`. Cell IDs align features with labels. For dimension 16, the shapes are `(71861, 16)` and `(7365, 16)`.

The local inspection confirmed finite embeddings, unique IDs, and correct donor-partition membership for all three dimensions. Model files were present. The saved checks additionally record unchanged model parameters before/after validation inference and matching repeated encodings.

### 5.5 Interpret the results without overstating them

The [classification summary](../results/classification/tables/summary.csv) reports the following Macro-F1 on the 6,827 cells of donor `13272` belonging to the 34-class benchmark. This is a subset of the 7,365 cells used for totalVI’s label-free validation diagnostics.

| Features | Gaussian NB | Softmax Logistic |
|---|---:|---:|
| Full preprocessed input | 0.357 | 0.776 |
| PCA-90 | 0.627 | 0.765 |
| totalVI-16 | 0.712 | 0.689 |

The evidence supports a useful compression result: totalVI supplies 16-dimensional features with substantially better observed Gaussian NB performance than the full input. It does not establish totalVI as the overall classification winner; Logistic on the full input has the highest observed validation score.

PCA-90 uses 1,347 components in the standalone reduction analysis and 1,345 in the donor classification experiment because those steps fit on different training-cell scopes. That is not a contradiction.

For visualization, PCA is fitted on the totalVI latent space to create Z-PC axes. Their explained variance describes variation within that latent space, not the fraction of original RNA/protein variance preserved. A normal latent prior does not prove that features are independent within each class or that Gaussian NB’s assumptions hold.

## 6. The CV limitation in plain language

**Training the main totalVI model on seven training donors is correct.** The limitation concerns reusing that model when some of those same donors are temporarily treated as held-out CV donors.

| Evaluation data | How it is used | Interpretation |
|---|---|---|
| Seven training donors, divided into classifier CV folds | One totalVI encoder was developed from the complete pool before fold evaluation | Fold-validation measurements influenced the representation; CV is not a fully held-out evaluation of the complete pipeline |
| External validation donor `13272` | Excluded from encoder fitting, but used to select latent dimension | Useful development validation; not an independent final test |
| Reserved test donor `28045` | Not used for the reported predictive test evaluation | Can provide independent final evidence after development choices are locked |

totalVI learns from measurements even without labels. Therefore, excluding validation labels from classifier training does not remove the encoder-exposure limitation. Local inspection found every donor-CV held-out cell represented in the global training embedding; the source confirms the same embedding is reused across folds.

The current CV remains useful for exploratory classifier tuning with a fixed representation, but its optimism is not quantified. It should not establish a fair CV ranking against PCA fitted separately inside every fold. The same qualification applies to totalVI’s CV calibration scores.

The external validation result avoids that particular fitting overlap. Because it also selects latent dimension, it remains a development result. A later independent test adds separate evidence; it does not retroactively repair CV.

### Midterm decision

Keep the existing models and results. Present external-donor results as validation results, mark totalVI CV as exploratory, and leave the test donor reserved. Additional totalVI training is not necessary solely to meet the supplied midterm requirements. This does not waive a stricter instructor instruction or an explicit team commitment to fold-specific training.

### Optional repair with the smallest practical scope

To evaluate a fold-trained pipeline at fixed dimension 16:

1. Keep the current folds, classifier grids, and totalVI training settings.
2. For each fold, select HVGs from its training cells and train a fresh 16-dimensional totalVI model using only those cells. Internal early stopping must also use only that training pool.
3. Encode both sides with that fold’s encoder, without updating it on held-out cells.
4. Reuse each fold’s embeddings across classifier settings; train separate fold classifiers and rerun parameter selection.
5. Use the existing seven-donor embeddings to refit the final classifiers with the newly selected parameters and recalculate external validation results.

This needs three extra encoder fits, not another full dimension search. Keep dimension 16 identified as a fixed development choice; the repaired CV does not independently validate its prior selection. Do not initialize the fold models from the global trained model.

The narrow implementation points are `RepresentationBuilder` in [representations.py](../src/classification/representations.py) and the feature-building call inside `_tune()` in [step.py](../src/classification/step.py). Existing preprocessing, count-input, and training helpers can be reused. Cache fold embeddings outside `results/classification/`, which the stage runner removes when recomputing. Cache identity must cover data, training cells, HVGs, and settings. Update the classification dependency/checkpoint tracking for any newly used training code/configuration.

Changing encoders changes coordinates, so an old classifier cannot simply be attached to a new encoder. CV scores, selected parameters, and final validation predictions may change. Raw/PCA experiments do not need a methodological change for this repair. Report tables and figures affected by new results must be refreshed.

## 7. What remains for the final

### Course requirements and current gaps

| Course section | Requirement | Remaining action |
|---|---|---|
| 2.1 | Data description, error handling, suitable encoding/scaling, description after processing | Retain the existing work and update it if the protocol changes |
| 2.2 | At least two reduction methods, statistical analysis, plots of 4–6 axes in pairs, explained-variance discussion, relation to labels, comparison | Retain PCA/totalVI; explain why totalVI latent EVR is not input EVR and confirm that the presentation satisfies the instructor’s intended comparison |
| 2.3 | At least one of K-Means, GMM, DBSCAN; quantitative relationship to labels and cluster visualization | Complete a clustering experiment unless the instructor explicitly exempts it |
| 2.4(a) | At least three classifiers from the three listed groups, with generative/discriminative and linear/nonlinear coverage | Add the planned SVM and verify the chosen methods cover the requested approaches |
| 2.4(a) | Original and reduced features; train:validation ratios 4:1, 7:3, 6:4; comparisons, overfitting, suitable regularization | Extend experiments to the final classifiers and document coverage |
| 2.4(b) | Visualize and explain predictions versus actual labels | Extend existing confusion/per-class analysis to final results |
| 2.4(c) | Use a selected class’s Logistic/SVM decision score to construct a regression target; at least two regressors | Implement the planned regression branch and explain its target |
| 2.4(c) | Regression on original features and features reduced to one-third of original dimensionality, with the specified split ratios | Implement the one-third representation explicitly; if the baseline is 2,134 features, one-third is approximately 711, with the rounding choice stated |
| General | Report, presentation, source, instructions, and each member’s method explanation | Update all deliverables and check the requested format |

The three classifier groups are:

| Group | Listed methods | Current position |
|---|---|---|
| 1 | K-NN, Decision Tree, Naïve Bayes | Gaussian NB is active; Decision Tree is implemented but disabled |
| 2 | Softmax Logistic Regression, MLP | Softmax Logistic is active |
| 3 | SVM | Planned, not completed |

Dummy is a baseline, not the missing third substantive method. Adding Decision Tree alone would not cover the SVM group. The practical next classifier is the planned LinearSVC, while checking the complete set against the document’s linear/nonlinear wording.

PCA already supplies a reduced representation for the required random-ratio classification experiments. The document does not explicitly say every reduction method must be crossed with every classifier and split, so do not assume totalVI must be retrained for every random ratio without an agreed experimental requirement.

The team’s decision to drop K-Means is not evidence of an instructor exemption from section 2.3. K-Means used internally in scIB diagnostics does not by itself establish that the separate clustering task, analysis, and visualizations are complete.

For regression, the target is a chosen classifier’s score, not a newly measured clinical outcome. State what the regressors learn to approximate. The proposed Ridge and Random Forest regressors are still pending. Use a documented target-generation protocol, such as training out-of-fold teacher scores and a teacher fitted only on the corresponding training data for held-out inputs. The existing 16-dimensional totalVI representation does not satisfy the separate one-third-dimensional requirement.

### Additional team-plan work

The [verification checklist](verify_checklist.md) also lists seeds 42/52, sensitivity to fold class thresholds, learning curves, distribution-shift measures, automated tests, and a clean-Windows run. These are team-plan or engineering tasks, not all explicit course requirements. Some entries are stale; verify their actual outputs before changing their status.

An independent donor-test evaluation is part of the team’s planned final assessment. Finish model development using training/CV/validation data, record the selected features, dimension, algorithms, parameters, and preprocessing, then evaluate the reserved donor with frozen fitting choices. Development may continue after the midterm; “freeze” refers to the choices used for that final assessment. Do not tune on the test result and continue calling it untouched. One test donor supplies evidence for one donor, not universal generalization.

### Suggested order

1. Resolve course-scope questions: clustering exemption, accepted methods, and report format.
2. Complete SVM comparisons and the missing clustering task if required.
3. Complete score-target regression with two regressors and the one-third representation.
4. Decide whether fully fold-trained totalVI CV is needed for the intended final claims. Implement it if that stronger CV comparison is a deliverable.
5. Finish analysis and lock final assessment choices; evaluate the reserved donor under the documented protocol.
6. Update the report, slides, instructions, and status checklist; verify reproducibility.

These are proposed next steps, not newly assigned individual responsibilities. Coordinate final ownership with the team. Yen’s existing responsibility makes her the natural contributor to totalVI interpretation, donor/site analysis, and any agreed encoder-CV repair.

## 8. Reporting corrections to make before submission

The current report already discloses the encoder-CV limitation in Chapters 5 and 6. Preserve that disclosure and make these targeted corrections:

| Current issue | Correction |
|---|---|
| Chapter 5 says external donor validation is “unaffected” | Say it was excluded from encoder fitting but used for dimension selection; it is development validation |
| CV tables place totalVI beside fold-fitted PCA without a visible qualifier | Mark totalVI CV and CV calibration as exploratory fixed-encoder results |
| Chapters 5/6 compare a validation-score difference with CV SD to decide whether models differ | Report the observed difference; say its uncertainty has not been estimated. CV SD is not a confidence interval for a separate validation difference |
| Gaussian NB improvement is attributed conclusively to independence after reduction | Present the mechanism as a hypothesis. PCA uncorrelatedness overall is not within-class independence, and a totalVI normal prior does not prove Gaussian NB assumptions |
| Chapter 6 says totalVI “cannot be used” for random splits | Say the current globally trained encoder is unsuitable for independent random-validation evaluation; separately trained encoders could be used |
| A small internal loss gap is read as a general absence of overfitting | Restrict the statement to the observed internal loss curves; it does not establish generalization to unseen donors |

Do not replace existing scores merely to improve the narrative. If experiments are rerun, update all dependent tables, plots, parameter choices, and conclusions together.

## 9. What Yen should be ready to explain

- What RNA, ADT, counts, donor, site, and `cell_type` mean.
- Why the provider’s processed matrix is not the pipeline’s starting representation.
- Why 45 source labels become a 34-class classification benchmark.
- How totalVI uses counts without labels, and what its encoder/decoder and ELBO do.
- Why dimensions 16/32/64 were tested and why 16 was selected under this budget.
- Why early-stopping loss decreases while the reported ELBO is maximized: they use opposite sign conventions in this implementation.
- The distinction between internal training validation, external donor validation, and reserved test data.
- How posterior-mean embeddings feed Gaussian NB and Logistic Regression.
- What reconstruction, Z-PC plots, and donor/site diagnostics show and cannot establish.
- Why the seven-donor model is valid, why reused-encoder CV has a limitation, and what fold-specific retraining would change.
- Which midterm results are complete and which final experiments remain pending.

A defensible explanation is: “The totalVI branch learns a compact joint RNA–protein representation. We selected 16 dimensions using external-donor validation ELBO. On that development donor, these features improved Gaussian NB performance relative to the full preprocessed input. Our classifier CV reused one encoder across folds, so those CV results are exploratory; independent final performance has not yet been reported.”
