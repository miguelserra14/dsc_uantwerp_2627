# DSC 2026–2027 (ML4B) – EPC label prediction

Code that produces our predictions of the EPC label (A+ … G) for the 76,906 rows of `DSC_scoring`.
The method, the results and their discussion are in the report (`report/`).

## Contents of the submission

| Path | Contents |
|---|---|
| `code/preprocessing.ipynb` | Main notebook: checks, preprocessing, cross-validation, submission xlsx, test set, explainable AI |
| `code/data_understanding.ipynb` | Tables and figures for the Data Understanding section |
| `code/dsc_utils.py`, `code/dsc_checks.py`, `code/dsc_model.py` | Functions and classes used by the notebooks |
| `code/col_config.py` | Column roles (numeric / nominal / high-cardinality / ordinal / date / ID) and the submission file names |
| `requirements.txt` | Exact package versions (Python 3.12.1) |
| `predictions/` | The submitted predictions (xlsx, template format) |
| `report/` | The report (PDF) |
| `logs/experiments.csv`, `logs/folds.csv` | Every cross-validation run behind the report's tables |

In the repository the notebooks are in `preprocessing/` instead of `code/`. The data, the outputs, the figures and
`col_config.py` are not in git (confidential).

## How to reproduce the predictions

1. Create the environment (once):
   ```
   conda create -n dsc python=3.12.1
   conda activate dsc
   python -m pip install -r requirements.txt
   ```
2. Put `DSC_training.xlsx`, `DSC_scoring.xlsx` and the submission template (file name in `code/col_config.py`) in a
   folder `data/` next to `code/`.
3. Open `code/preprocessing.ipynb` with the `dsc` kernel and run all cells. The data password is asked once; the files
   are decrypted in memory only.
4. The predictions are written to `outputs/submission/` and the figures to `report/figures/`. The export cell prints
   a fingerprint of the predicted labels. To compare with the submitted file directly, copy the xlsx from
   `predictions/` to `outputs/submission/` before running: the export cell then prints
   `same labels as the previous xlsx: True`.

The slow cross-validation runs are off by default (`run_*` flags in the CONFIG cell); their results are in `logs/`.
With the flags off, a run fits the final model, writes the xlsx, scores the test set and makes the XAI figures.
The first cell compares the installed package versions with `requirements.txt` (a warning if they differ).

## Final model (`p1c_meanrank`)

- **Target:** EPC label as a rank, 0 (A+) … 7 (G).
- **Validation:** 85% of the labelled rows for development, 15% held out as a test set (stratified, seed 42). Every
  choice was made by repeated stratified cross-validation on the development rows (3 folds to explore, 5 folds × 3
  repeats for the report; the same folds in every run). The test set was scored once, with the submitted model.
- **Preprocessing**, fitted inside each fold on the training rows only:
  - dates: year, month, weekday, weekend;
  - columns with more than 60% missing values on the training rows are dropped;
  - numeric: converted to numbers, not clipped or scaled; missing values are left to the model;
  - categorical: missing values become "Missing", levels under 1% of the rows become "Other"; nominal columns with at
    most 40 levels are one-hot encoded; columns with more levels are replaced by the smoothed mean rank of their level,
    computed out-of-fold (5 folds) on the training rows;
  - ordinal: rank in a fixed order (unknown levels: −1).
- **Model:** scikit-learn `HistGradientBoostingClassifier`, default hyperparameters, `random_state=42`, fitted on the
  development rows.
- **Decision rule:** the label k with the highest p(k−1) + p(k) + p(k+1), the probability that the prediction is
  within one notch (the official metric). As a consequence, A+ and G are practically never predicted.

## Experiment log (`logs/`)

`experiments.csv` has one row per run (name, CV tier, settings, git commit, mean and standard deviation of each
metric); `folds.csv` has one row per fold. Metrics: 1-notch accuracy (official), exact accuracy and the mean absolute
error on the rank, each with the decision rule above (`_window`) and with the most probable label (`_argmax`).

| Run names | What they are |
|---|---|
| `dummy_prior`, `logreg`, `tree`, `rf_default`, `hgb_default` | Model comparison on the full development set (`explore` tier) |
| `hgb_sub`, `knn_sub`, `svm_rbf_sub` | Slower models on a 15,000-row subsample (compare only with each other) |
| `p1_base`, `p1_*` | One change at a time from the gradient-boosting baseline (`explore` tier) |
| `p1c_ratio`, `p1c_woe`, `p1c_meanrank` | The changes that helped, combined, against `p1_base` (`report` tier) |
| `p1c_meanrank_test` | The test set (tier `test`); the first row is the reported result |

When a name appears more than once, the report uses its last run per tier (earlier rows come from earlier versions of
the code); for the test set, the first row.

## Reproducibility

- Exact package versions in `requirements.txt`.
- One seed (42), passed to every split, cross-validation splitter, model, permutation importance and subsample.
- Running all cells again gives the same labels. The xlsx file itself differs between runs only because Excel stores
  the time it was written.
- Checked on synthetic data of the same shape: a run from the unzipped submission gives exactly the submitted
  predictions.

## Confidentiality

The data are confidential. The code contains no column names: they are only in `col_config.py`, which is kept out
of git together with the data, the outputs and the figures. Notebook outputs are stripped before every commit
(nbstripout). Every error also prints a summary with names and values removed, so it can be discussed without the data
(read it before sharing it). The use of AI tools is described in the report, section "The Use of AI".

Design decisions and their history are in `DESIGN_LOG.md` (repository only).
