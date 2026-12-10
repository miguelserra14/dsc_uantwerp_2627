# Report writer's guide – DSC 2026–2027, EPC challenge

Status: **7 December 2026** (code frozen, test set evaluated, figures produced; report not written yet).
Deadline: **10 December 2026, 23:59** (aim to submit on 9 December).

This guide is for whoever writes the report. It explains what the code does, which runs and checks were
made, where every number and figure is, and how to read and interpret them. Design decisions and their dates are
in `DESIGN_LOG.md` (sections "Roadmap", "Explainable AI", "Report"; until 10 Dec it was the README). The report skeleton is in `report/main.tex` and
`report/sections/*.tex`.

**Two rules before you start**
1. **Confidentiality.** Variable names, data values and results are confidential (Crelan statement on honour). They
   may appear in the final report PDF (it goes only to Blackboard), but **not** in files tracked by git
   (`report/sections/*.tex` on GitHub) and **never** in an AI tool (ChatGPT, Claude, Copilot, …). `DESIGN_LOG.md`
   (Roadmap, "Report workflow", 7 Dec) describes where text with data goes: `report/private/` and
   `report/figures/`, both git-ignored.
2. **Honesty about evidence.** Several improvements were "better in most folds but within noise". Write exactly
   that. Do not claim a gain that the numbers do not show. The examiners reward measured, justified choices, not
   big claims.

---

## Contents
1. [The assignment in one page](#1-the-assignment-in-one-page)
2. [Where everything is](#2-where-everything-is)
3. [How the code works](#3-how-the-code-works)
4. [What was run and checked](#4-what-was-run-and-checked)
5. [How to get the numbers](#5-how-to-get-the-numbers)
6. [How to read each figure and table](#6-how-to-read-each-figure-and-table)
7. [What to write in each section](#7-what-to-write-in-each-section)
8. [Final checklist for the report](#8-final-checklist-for-the-report)
9. [Glossary](#9-glossary)

---

## 1. The assignment in one page
Source: `tutorials/PROJECT_INFO.txt` (course submission instructions).

| Item | Requirement |
|---|---|
| Task | Predict the **EPC label** (energy performance certificate) of each house. 8 ordered classes, best → worst: **A+ > A > B > C > D > E > F > G** |
| Metric | **1-notch accuracy**: a prediction is correct if it is at most one class away from the true label (A for A+ is correct, C for A is wrong) |
| Grade (5 of 20 points) | **Report 4/5**, 1-notch accuracy on the scoring file 1/5. Individual grades adjusted by **peer review** |
| Submission | One zip `DSC_ML4B_GroupXX_Name1_Name2_Name3.zip`, uploaded by one student. It holds the code, the predictions xlsx (all 76,906 scoring rows, labels A+..G, template format) and the report PDF. The code is inspected: it must reproduce the predictions |
| Report | **Max 5 pages** for the CRISP-DM sections. Cover, Use of AI, references and appendices do not count |
| Required sections | Business Understanding · Data Understanding (size, feature types, missing values, distributions, insights) · Data Preparation (missing values, outliers, duplicates, feature engineering, encoding, with the key choices **justified**) · Modeling and Evaluation (models, method, metrics; for a higher score: rationale, **Explainable AI** (expected since 26 Nov), **iterative improvement process**) · Conclusion (insights, business recommendations, concerns) · **Use of AI (mandatory)** · optional Appendix and References |

What this means for the text: the report carries 80% of the grade, so every choice needs a reason and, where we
have one, a measurement. The ablation table, the CV protocol and the XAI figures exist for that.

---

## 2. Where everything is

| What | Where | In git? |
|---|---|---|
| Main pipeline: preprocessing, CV experiments, export, test, zip, XAI | `preprocessing/preprocessing.ipynb` | yes (outputs stripped) |
| Data Understanding tables and figures | `preprocessing/data_understanding.ipynb` | yes (outputs stripped) |
| Code modules (functions and classes) | `preprocessing/dsc_utils.py`, `dsc_checks.py`, `dsc_model.py` | yes |
| Column lists, group tag (confidential) | `preprocessing/col_config.py` (template: `col_config.example.py`) | **no** |
| Experiment log: one row per run | `outputs/experiments.csv` | **no** |
| Experiment log: one row per CV fold | `outputs/folds.csv` | **no** |
| Data Understanding tables (CSV) | `outputs/data_understanding/*.csv` | **no** |
| Data Understanding figures | `report/figures/data_understanding/*.png` | **no** |
| Model / XAI figures | `report/figures/modelling/*.png` | **no** |
| Submission xlsx and zip | `outputs/submission/` | **no** |
| Decisions, dates, run history | `DESIGN_LOG.md` | yes |
| Report skeleton | `report/main.tex`, `report/sections/01…07_*.tex` | yes (data-free) |

The notebooks on disk keep their outputs (printed tables) after a run. You can read them in VS Code. Git removes the
outputs when committing (nbstripout).

---

## 3. How the code works

### 3.1 The big picture
```
training file (labelled)                       scoring file (76,906 rows, no label)
        │                                               │
   column checks ─ label → rank 0..7 (A+=0 … G=7)        │
        │                                               │
   stratified split  ─────────────►  15% TEST (locked; used once, at the end)
        │
   85% DEV ── cross-validation: Pipeline(Preprocessor → model), refitted in every fold
        │        every run logged (experiments.csv / folds.csv)
        │
   choose the model by CV  ──►  fit it on the whole DEV set  ──►  predict SCORING ──► submission xlsx
                                         │
                                         └──► score TEST once ──► final, unbiased performance
                                         └──► XAI on test rows (permutation importance, SHAP, PDP / ICE)
```

Key ideas a reader should take from the report:
- **No leakage.** Everything learned from data (medians, clip bounds, scalers, category frequencies, target
  encodings) is learned on the training rows of each fold only. Validation folds, test and scoring rows are only
  transformed. This holds because the preprocessor is a step inside the scikit-learn `Pipeline`, so
  `cross_validate` refits it in every fold.
- **The test set is untouched until the end.** All choices were made with CV on the dev set. The test set was
  scored once, with the frozen model. That score is the honest estimate of performance on new data.
- **The labels are ordered.** The models predict a probability for each of the 8 classes. The predicted class is
  then chosen with a rule that fits the metric (the "window rule", 3.4).

### 3.2 `preprocessing.ipynb`, section by section
| Section | What it does |
|---|---|
| 0 Environment | Checks that the installed package versions match `requirements.txt` and that the git filter is on. Turns on the "shareable error summary" (error messages without names or values) |
| 1 Configuration | All settings in one `CONFIG` dictionary (seed 42, CV tiers, preprocessing defaults, flags that switch the slow runs on or off, export settings). The column lists come from `col_config.py` |
| 2 Load data + column-type checks | Reads the password-protected Excel files in memory only. Checks that every column is assigned to exactly one type list (numeric, nominal, high-cardinality, ordinal, date, ID, drop) and that "numbers" are not codes in disguise. The run stops if not |
| 3 Target and split | Label → rank 0..7. Stratified 85% dev / 15% test split (`random_state = 42`) |
| 4 Preprocessor | Described in 3.3 |
| 5 Sanity check | Fits the preprocessor once and checks that dev, test and scoring transform to the same columns, without lost rows |
| 6 Metrics and decision rules | 1-notch accuracy, exact accuracy and MAE on the rank, each with the window rule and with argmax (3.4) |
| 7 Evaluation harness | `run_experiment`: cross-validation on dev, logging every run. `compare_runs`: fold-by-fold comparison of two runs |
| 8 Baselines | Dummy (class frequencies only), HistGradientBoosting (HGB), random forest |
| 9 Phase 1 | One-factor-at-a-time ablations on HGB, the model comparison (course models), and Phase 1b (combinations of the winners) |
| 10 Export | Fits the chosen model on dev, predicts the 76,906 scoring rows and writes the template xlsx. Checks: row count, labels A+..G only, no empty labels, template columns kept, file read back equals the predictions, same labels as the previous run, plus a fingerprint |
| 10b Test set | Scores the submitted model **once** on the 15% test set, logs it (tier `test`) and draws the confusion matrix. A rerun warns that the first logged result is the one to report and checks that the scores are identical |
| 11 Zip | Builds the submission zip, laid out like the repository so Run All also works in the unzipped folder: `code/` (both notebooks, the three modules, `col_config.py`), `requirements.txt`, `README.md`, `predictions/` (xlsx), `report/` (PDF), `logs/` (`experiments.csv`, `folds.csv`: the evidence for every CV number in the report) |
| 12 Explainable AI | Permutation importance, SHAP, PDP / ICE and an analysis of the rows that are 2+ notches off, all on test rows with the submitted model |

### 3.3 The preprocessor and the final (submitted) pipeline
The preprocessor (`dsc_model.py`, class `Preprocessor`) applies these steps in order. All statistics are learned
on the training rows.

| Step | Default setting (baseline `p1_base`) | Final model `p1c_meanrank` |
|---|---|---|
| Dates | → year, month, weekday, is-weekend; raw date dropped | same |
| Columns with > 60% missing (on train) | dropped | same |
| Numeric outliers | clipped at the 1st / 99th percentile | **not clipped** (trees split on order, so clipping and scaling change nothing for them) |
| Numeric missing values | median + a 0/1 "was missing" indicator | **kept as missing (NaN)**: HGB learns at each split which side missing values go to ("native NaN") |
| Numeric scaling | z-score | **none** |
| Categories: missing | own level "Missing" | same |
| Categories: rare levels (< 1% of rows) and unseen levels | → "Other" | same |
| Nominal with ≤ 40 levels | one-hot (one 0/1 column per level) | same |
| Nominal with > 40 levels ("high-cardinality") | supervised ratio per class (8 columns per variable), learned **in-sample** | **mean-rank encoding**: one column = the smoothed average EPC rank of houses with that level, learned **out-of-fold** (5 folds) on the training rows |
| Ordinal | rank in a fixed order; unknown → −1 | same |

**Model:** `HistGradientBoostingClassifier` (scikit-learn 1.7.1) with **default hyperparameters**: learning rate
0.1, up to 100 boosting iterations, at most 31 leaves per tree, at least 20 rows per leaf. Early stopping is on
by default for more than 10,000 rows: 10% of the training rows are held out internally to decide when to stop.
`random_state = 42`. **Fitted on the dev set (85%)**, not refitted on 100% (decision of 3 Dec, so that the test
score belongs exactly to the submitted model).

**Decision rule for the submission:** window rule (3.4).

Why each final choice (for Data Preparation):
- **Out-of-fold target encoding.** If a level's average label is learned from the same rows the model trains
  on, each row's own label leaks into its feature. The model then trusts that feature too much, especially for
  rare levels. Out-of-fold encoding computes each training row's value from the other folds only. New rows (validation, test,
  scoring) use the mapping learned on all training rows.
- **Mean rank instead of 8 one-vs-rest columns.** It uses the order of the labels (A+ … G), gives one column per
  variable instead of 8 and is easy to explain ("houses in this level have on average label C-D"). In the 5×3 CV
  run the three encodings were statistically indistinguishable. Mean rank won the tie on simplicity and
  explainability (decided 6 Dec).
- **Native NaN.** Missing values in energy data are often informative (an inspection field left empty). HGB can
  route them to their own side of each split instead of pretending they are the median. The Data
  Understanding notebook measures whether missingness is related to the label (section 5).
- **Smoothing** (m = 1): a level seen in few rows is pulled toward the overall average, so a level that appears
  twice does not get an extreme value.

### 3.4 How models are evaluated
- **Dev / test.** 85% / 15%, stratified on the label, seed 42.
- **Cross-validation on dev**, two tiers, both `RepeatedStratifiedKFold` with seed 42:
  - `explore`: 3 folds × 1 repeat = 3 scores per run (fast; used to screen ideas)
  - `report`: 5 folds × 3 repeats = 15 scores per run (for the numbers in the report)

  The seed is fixed, so **every run of a tier uses exactly the same folds**. Two runs can therefore be compared
  fold by fold (paired), which removes most of the noise that comes from which rows land in which fold.
- **Metrics** (all on the rank 0..7):
  - **1-notch accuracy** (official; higher is better), the primary metric for every choice
  - exact accuracy (higher is better)
  - MAE on the rank: average number of notches off (lower is better)
- **Decision rules.** The model outputs 8 probabilities p(A+) … p(G). Two ways to turn them into one label:
  - *argmax*: the most probable class
  - **window rule** (used for the submission): the class k that maximises p(k−1) + p(k) + p(k+1), i.e. the
    class whose ±1 neighbourhood holds the most probability. Since the metric counts any answer within one notch
    as correct, this rule maximises the **expected 1-notch accuracy** (it is the minimum-expected-cost
    decision for the cost matrix "0 if within one notch, 1 otherwise", as in the course's cost-matrix example).
    **Side effect, by design:** it (almost) never predicts A+ or G. Predicting A covers A+, A and B, which always
    holds at least as much probability as A+ alone. Do not report this as a bug.

  Every run logs both rules, so the report can show what the window rule adds.

### 3.5 `data_understanding.ipynb`, section by section
| Section | Output (table → `outputs/data_understanding/`, figure → `report/figures/data_understanding/`) |
|---|---|
| 3 Size and types | `01_size_and_types.csv` (rows, columns, variables per type, variables / rows with missing values, training vs scoring); `01b_categorical_levels.csv` (levels per categorical variable, levels only seen in scoring) |
| 4 Label | `02_label_distribution` (table + figure); printed: majority label, **best constant prediction for 1-notch accuracy**, mean rank |
| 5 Missing values | `03_missing_values` (share per variable, train vs scoring, plus Cramér's V between "is missing" and the label, and the mean-rank difference missing − present); `03b_missing_rate_per_label` (heat map); `03c_missing_count_per_label.csv` |
| 6 Distributions and association | `04_association_with_label` (Spearman ρ with the rank for numeric / ordinal / date; Cramér's V for nominal); `04b_numeric_summary.csv`; `04c_date_ranges.csv`; figures `04d_numeric_histograms`, `04e_median_per_label`, `04f_mean_rank_per_level` |
| 7 Duplicates | `05_duplicates.csv` (rows that repeat, groups of identical features, how many of those groups have conflicting labels, scoring rows identical to training rows) |
| 8 Column checks | `06_column_checks.csv` (near-constant, identical, highly correlated (|ρ| ≥ 0.95), probable missing-value codes) |
| 9 Drift | `07_psi` (population stability index per variable, table + figure); `07b_adversarial_importance.csv`, `07c_adversarial_auc.csv` |
| 10 Summary | `00_summary.csv`: all key numbers in one table, plus prompts for the "insight → consequence" list |

---

## 4. What was run and checked

### 4.1 Checks of the code (synthetic data)
The AI assistant only ever ran the code on **synthetic (made-up) data**. On synthetic data it was checked
that:
- the preprocessor gives the same columns for dev, test and scoring, without lost rows, and that no
  imputation leaves NaN;
- the out-of-fold encoder encodes every training row without its own label (the same cross-fitting idea as
  scikit-learn's `TargetEncoder`);
- the metrics and both decision rules behave as intended (window rule, missing classes in small folds);
- the export writes a valid template (row count, labels, read-back) and the zip contains every file;
- after the code was split into modules (7 Dec), every result was identical to before: predictions, test
  scores, permutation importance, SHAP values, Data Understanding tables and figures, CV results.

All runs on the **real data** were done locally by the programmer.

### 4.2 Runs on the real data (timeline)
Names below are the `name` column in `experiments.csv`. "Result" is the qualitative outcome recorded in the
README. **Look up the actual numbers** (section 5) before writing them down.

| Date | Run(s) | Tier / rows | Purpose | Result (qualitative) |
|---|---|---|---|---|
| 2 Dec | `p1_base` + one-factor ablations `p1_tree_profile`, `p1_native_nan`, `p1_oof_te`, `p1_woe`, `p1_meanrank`, `p1_regression` | explore (3×1), full dev | Which single change helps HGB? | native NaN better in 3/3 folds; out-of-fold encoding better 3/3; WoE and mean rank each better 3/3; tree profile neutral (expected for trees); **regression on the rank worse 3/3 → dropped**. Gains about the size of the fold-to-fold spread |
| 2 Dec | Phase 1b: `p1c_ratio`, `p1c_woe`, `p1c_meanrank` (native NaN + out-of-fold encoding + tree profile, one per encoding) | explore | Do the winners combine? | All three better than `p1_base` in 3/3 folds; differences between them within noise |
| 4 Dec | Export with `hgb_default` | – | Safety-net submission | Uploaded |
| 6 Dec | `p1_base`, `p1c_ratio`, `p1c_woe`, `p1c_meanrank` | **report (5×3)**, full dev | Confirm with 15 folds | All three better than `p1_base` on average, but **every difference within noise**. Winner `p1c_meanrank` by simplicity / explainability (decided 6 Dec) |
| 6–7 Dec | Baselines `dummy_prior`, `hgb_default`, `rf_default` + model comparison `logreg`, `tree` (full dev) and `hgb_sub`, `knn_sub`, `svm_rbf_sub` (15,000-row subsample) | explore | Course models under the same protocol | Look up in the log (logged 7 Dec) |
| 7 Dec | Freeze → export `p1c_meanrank` fitted on dev → **test set once** (`p1c_meanrank_test`, tier `test`) → XAI figures | test: 15% hold-out | Final performance and explanations | Look up in the log / notebook output |
| 7 Dec | Run All after the code refactor | – | Reproducibility | `same labels as the previous xlsx: True`; zip uploaded |

Not done (cut for time, write them as limitations or next steps, section 7): hyperparameter tuning, domain
features, ensemble / stacking, duplicate handling in the pipeline, conversion of missing-value codes to NaN, refit
on 100% of the labelled data, class weights, DiCE counterfactuals, surrogate tree, tabular foundation models (only
discussed).

Run times, for the reproducibility appendix: one HGB run ≈ 4–12 min in `explore`, about 6× that in `report`. The
Phase 1b confirmation took ≈ 2–5 h.

---

## 5. How to get the numbers

### 5.1 The experiment log
`outputs/experiments.csv` has **one row per run**:

| Column | Meaning |
|---|---|
| `run_id`, `timestamp` | unique id and time of the run |
| `name` | experiment name (table in 4.2) |
| `model`, `profile`, `high_card_method` | short description of the variant |
| `cv_tier`, `cv` | `explore` (3x1), `report` (5x3) or `test` (holdout 15%) |
| `n_rows` | rows used (full dev, or 15,000 for the `_sub` runs, or the test size) |
| `one_notch_window_mean` / `_std` | **the main number**: mean and standard deviation over the folds |
| `exact_window_*`, `mae_window_*` | exact accuracy and MAE, window rule |
| `one_notch_argmax_*`, `exact_argmax_*`, `mae_argmax_*` | the same metrics with argmax |
| `fit_time_mean` | seconds per fit |
| `settings_json` | every scalar setting of the run (preprocessing + model) |
| `git_commit`, `git_dirty` | code version (dirty = there were uncommitted changes) |

`outputs/folds.csv` has **one row per fold** (`run_id`, `repeat`, `fold`, one column per metric). Use it for
fold-by-fold comparisons.

Which rows to use:
- If a name appears more than once for the same tier, use the **latest** row (the earlier ones are reruns or
  older code), **except for the test row**: report the **first** `p1c_meanrank_test` row. Later rows only
  confirm that the scores are identical.
- Ignore any row whose `n_rows` is not the real dev size (or 15,000 for `_sub`, or the test size for `test`).
- The test row has no `_std` (one score, not several folds).

### 5.2 Snippets
Open a **new, separate** notebook in `preprocessing/` (not the submitted one) with the `dsc` kernel. These only read
the CSV files and run in seconds.

```python
import pandas as pd
e = pd.read_csv("../outputs/experiments.csv")
f = pd.read_csv("../outputs/folds.csv")

def last(name, tier):
    rows = e[(e["name"] == name) & (e["cv_tier"] == tier)]
    return rows.iloc[-1]

def fold_scores(name, tier, metric="one_notch_window"):
    rid = last(name, tier)["run_id"]
    return f[f["run_id"] == rid].set_index(["repeat", "fold"])[metric]

def paired(base, other, tier, metric="one_notch_window"):
    d = fold_scores(other, tier, metric) - fold_scores(base, tier, metric)
    return pd.Series({"mean delta": d.mean(), "std of delta": d.std(), "folds better": (d > 0).sum(),
                      "folds worse": (d < 0).sum(), "folds": len(d)})

cols = ["one_notch_window_mean", "one_notch_window_std", "exact_window_mean", "mae_window_mean",
        "one_notch_argmax_mean", "exact_argmax_mean"]
```

**Model comparison table** (explore tier). Two blocks, never mixed:
```python
full = ["dummy_prior", "logreg", "tree", "rf_default", "hgb_default"]
sub  = ["hgb_sub", "knn_sub", "svm_rbf_sub"]
display(pd.DataFrame({n: last(n, "explore")[cols] for n in full}).T.round(4))
display(pd.DataFrame({n: last(n, "explore")[cols] for n in sub}).T.round(4))   # 15,000 rows: compare only inside this block
```

**Ablation table** (report tier, 15 folds, plus the test row):
```python
display(pd.DataFrame({n: last(n, "report")[cols] for n in ["p1_base", "p1c_ratio", "p1c_woe", "p1c_meanrank"]}).T.round(4))
display(pd.DataFrame({n: paired("p1_base", n, "report") for n in ["p1c_ratio", "p1c_woe", "p1c_meanrank"]}).T.round(4))
test = e[(e["name"] == "p1c_meanrank_test") & (e["cv_tier"] == "test")].iloc[0]   # FIRST test row
display(test[[c for c in cols if not c.endswith("_std")]])
```

**One-factor ablations** (explore tier, for Appendix B):
```python
abl = ["p1_tree_profile", "p1_native_nan", "p1_oof_te", "p1_woe", "p1_meanrank", "p1_regression"]
display(pd.DataFrame({n: paired("p1_base", n, "explore") for n in abl}).T.round(4))
```

**Window rule vs argmax**: compare `one_notch_window_mean` with `one_notch_argmax_mean` for the same row (the final
model in `report`, and the test row).

No Python? Open the CSV in Excel, filter on `name` and `cv_tier`, and copy the columns above. For a paired
comparison, filter `folds.csv` on the two `run_id`s, sort both by `repeat` and `fold`, and subtract.

### 5.3 Suggested report tables
1. **Model comparison** (Modeling and Evaluation): rows dummy, logistic regression, decision tree, random forest,
   HGB (full dev), then a separated block KNN / SVM / HGB on the 15,000-row subsample. Columns: 1-notch accuracy
   (mean ± std), exact accuracy, MAE. Caption: "explore tier, 3-fold CV on the dev set, default preprocessing,
   default hyperparameters".
2. **Iterative improvement / ablation**: `p1_base` → final `p1c_meanrank` (report tier), with Δ and "better in x of
   15 folds", then a last row **held-out test set** (the first test row). Optionally the other two encodings, to show the
   tie. The one-factor `explore` rows go to the appendix.
3. **Final model on the test set**: 1-notch accuracy, exact accuracy and MAE, window rule vs argmax; share of rows
   exact / 1 notch off / 2+ notches off (printed in notebook section 10b).

### 5.4 Is a difference real?
- The `_std` is the **spread across folds**. It is not a confidence interval.
- Two runs on the same folds: look at the **paired** delta. If the mean delta is small compared with
  the std of the delta, and the folds are split between better and worse, call it "within noise". "Better in
  15 of 15 folds" is strong evidence. "Better in 9 of 15" is not.
- The 15 folds of the report tier are not independent (3 repeats of the same data), so avoid formal p-values
  unless you use a corrected test. "Better in x of 15 folds, mean Δ = …" is honest and enough.
- CV (dev) and test numbers measure the same thing on different rows. Expect the test score to be close to the
  CV mean, roughly within one fold-std. A much lower test score would suggest overfitting to the CV folds; say so if it happens.
- Rows from different tiers or row counts are **not comparable** (different folds, different data size).
- Sanity checks: the `dummy_prior` window score should be close to the Data Understanding notebook's "best constant
  prediction" (always predicting the best single label). `hgb_default` and `p1_base` (explore) are the same model
  with the same preprocessing and folds, so their scores should be identical. If they differ, check `git_commit`:
  they were then run with different code versions.

---

## 6. How to read each figure and table
General rule for every figure: **associations and model behaviour, not causes.** Write "houses with … tend to get
a worse label", not "… causes a worse label".

### 6.1 Data Understanding (`report/figures/data_understanding/`)
| Figure / table | What it shows | How to read it / what to write | Pitfalls |
|---|---|---|---|
| `02_label_distribution` | Share of each EPC label in the training data | How imbalanced is the label? Which labels are rare? Quote the **best constant prediction** (1-notch accuracy of always predicting one label): it is the floor every model must beat | Rare classes (often A+ and G) are hard to predict and the window rule hardly predicts them anyway |
| `01_size_and_types.csv` | Rows, variables per type, missing values, training vs scoring | The "overall check" sentence of Data Understanding (size, feature types) | – |
| `03_missing_values` | Share missing per variable, training vs scoring; dashed line = 60% drop threshold | Which variables are mostly empty (dropped)? Is the scoring file missing the same things as training? | A big train / scoring difference in missingness is drift |
| `03b_missing_rate_per_label` | For the variables whose missingness relates most to the label: share missing per label | If a row of the heat map changes colour from A+ to G, **being missing carries information** → justifies native NaN / missing indicators instead of plain imputation (Data Preparation) | Missing **not at random** is an insight, not a problem to hide |
| `04_association_with_label` | Strength of each variable's association with the label. Red = higher value → worse label, blue = higher → better (Spearman); grey = nominal (Cramér's V, strength only) | Which variables relate most to the label, and does that make business sense? Compare later with the XAI importance | Spearman captures only monotone relations; Cramér's V grows with the number of levels (compare high-cardinality variables with each other) |
| `04d_numeric_histograms` | Distributions (1st–99th percentile) of the most label-related numeric variables, training filled vs scoring outline | Skewness, spikes (possible codes), whether scoring looks like training | Clipped at 1st / 99th percentile for display only |
| `04e_median_per_label` | Median of each of those variables per label | A monotone line (rising or falling from A+ to G) is a clear pattern worth one sentence | Medians hide the spread |
| `04f_mean_rank_per_level` | Average EPC rank per level of the most label-related categorical variables (dashed = overall mean; n per level shown) | Which levels go with good or bad labels; motivates target encoding (mean rank) | Small n = unreliable bar |
| `05_duplicates.csv` | Repeated rows, groups of identical features, groups with conflicting labels, scoring rows identical to training rows | Decided 7 Dec: **report only**. Write the count and its likely effect: copies in both a training and a validation fold make CV slightly optimistic. Groups with labels 2+ notches apart are noise no model can fix (an upper bound on accuracy). Next step: `GroupKFold` or deduplication | – |
| `06_column_checks.csv` | Near-constant, identical, highly correlated columns; probable missing-value codes (−1, 99, …) | One sentence in Data Understanding or Preparation; codes were **not** converted (limitation) | Correlated pairs also affect the XAI (6.2) |
| `07_psi` | Population stability index per variable, training → scoring. < 0.10 stable, 0.10–0.25 moderate, > 0.25 large | Few large values → the scoring file looks like the training file, so the CV / test score should carry over to the submission | – |
| `07c_adversarial_auc.csv`, `07b_adversarial_importance.csv` | A classifier tries to tell training rows from scoring rows (ROC AUC) and which variables it uses | AUC ≈ 0.5: files look alike. Clearly above 0.5 (say > 0.6): drift, located in the top variables. Link to the PSI figure | An ID-like or date variable can produce a high AUC by itself |
| `00_summary.csv` | All key numbers in one table | Starting point for 3–5 "insight → consequence" bullets (template at the end of the notebook) | – |

### 6.2 Model and XAI (`report/figures/modelling/` and the printed tables in sections 10b and 12)
The explained output is the **expected rank** = Σ k·p(k), a number from 0 (A+) to 7 (G): the model's
probability-weighted average label. Higher = worse. All XAI runs on **test rows** with the submitted model, so
nothing was tuned on them.

| Figure / output | What it shows | How to read it / what to write | Pitfalls |
|---|---|---|---|
| `confusion_matrix_test` | Test set, rows = true label, columns = predicted (window rule). Colour = share of the row, numbers = counts. Green borders = within one notch (counted as correct) | Mass on the diagonal band is good. Name which labels are confused and in which direction | Columns A+ and G are (almost) empty **by design** (window rule, 3.4) |
| Printed in 10b: test scores and "0 (exact) / 1 notch / 2+ notches" shares | Final performance; share of rows exact, 1 off, 2+ off | 1-notch accuracy = exact + 1 notch. The 2+ share is the error that counts | Report the **first** logged test result |
| `xai_permutation_importance` (+ printed table) | How much 1-notch accuracy drops when one variable is randomly shuffled (5,000 test rows, 5 shuffles; error bar = std). Per **original** variable: shuffling a raw column shuffles all its encoded columns | Global, model-agnostic importance, in the unit of the metric itself ("shuffling X costs 4 points of 1-notch accuracy"). Also printed: how many variables have (almost) no importance → candidates to drop (not tested: limitation) | **Correlated variables share importance**: if two variables carry the same information, shuffling one barely hurts, so both can look unimportant. Small negative values = noise (zero) |
| `xai_shap_beeswarm` (+ printed mean \|SHAP\| table and the Spearman rank agreement) | For 100 test rows: each dot = one row's contribution of one variable to its expected rank (positive → pushes toward worse labels). Colour = the variable's value for numeric variables (red high, blue low); grey = categorical | Global view with direction: "high values of X push toward worse labels". **Compare the ranking with permutation importance** (course slide 13): the printed Spearman correlation says how much the two agree; if they disagree, discuss why (correlated variables, different targets: accuracy vs expected rank) | Model-agnostic permutation explainer on raw variables, 100 rows, 50 background rows, minimal evaluations: approximate. Assumes independent variables (correlation caveat again) |
| `xai_shap_waterfall_correct`, `xai_shap_waterfall_off2plus` | One test row each (one predicted exactly, one 2+ notches off): starts from the average expected rank and adds each variable's push to reach the row's prediction | Local explanation: "for this house, X and Y pushed the prediction toward F". The 2+ row shows why the model was wrong (unusual values, missing data, conflicting signals) | One row is an illustration, not evidence. **Never quote the row's actual values in a tracked file** |
| `xai_pdp_ice` | For the top numeric variables (5th–95th percentile on the x-axis): red = average expected rank when the variable is set to that value for all rows (PDP); grey = the same for individual rows (ICE) | Shape of the effect: flat = no effect; monotone = steady effect; thresholds = where the label changes. Grey lines that are not parallel (cross, fan out) = the effect depends on other variables (interactions) | With correlated variables PDP builds unrealistic houses (e.g. a large area with a tiny volume): course slide 15. Missing values are filled with the median only to draw the grid |
| Printed in section 12: "share off by 2+" per true label, and medians "off by 2+" vs "other rows" | Where big errors happen and how those rows differ (including missing values per row) | Concerns / limitations: e.g. "big errors concentrate on label G, on houses with many missing fields" | Based on 5,000 test rows |

### 6.3 Putting XAI into the story (what the course wants)
- Use the course taxonomy (XAI slides, slide 7): **global** (permutation importance, SHAP beeswarm, PDP) vs
  **local** (SHAP waterfall, ICE); **post hoc** (all of ours) vs **intrinsic** (logistic regression coefficients,
  a small decision tree: the model comparison has both, with their accuracy).
- Link the importance results to Data Understanding: do the variables most associated with the label (figure 04)
  also matter most for the model? Agreement makes the model credible. A surprise (a variable that looks unrelated
  but is important, or the reverse) deserves one sentence.
- Business angle: the variables that drive a worse label and that an owner can change (insulation, heating,
  glazing, …, if present) point to the renovations that pay off. This feeds the Conclusion (recourse for owners,
  Crelan's ESG / green-loan goals). Counterfactuals (DiCE) were planned for this but not done: mention as a next step.
- Fairness / concerns (slide 4): check whether a variable that could act as a proxy for a protected or
  sensitive attribute (e.g. location as a proxy for income) is among the top drivers. Discuss in the Conclusion.
- Always one caveat line: correlation, not causation; correlated variables share or swap importance.

---

## 7. What to write in each section
Page budget *(proposed)*: Business Understanding 0.5 · Data Understanding 1 · Data Preparation 1 · Modeling and
Evaluation 2 · Conclusion 0.5 = 5 pages. The skeleton files already contain the paragraph structure and
placeholders (`\todo{…}`, `\figplaceholder{…}`).

### 1 Business Understanding (`01_business_understanding.tex`)
- Problem: Crelan (bank) wants to know the EPC label of houses. Adapt the reasons to what Crelan presented: e.g.
  collateral valuation, green loans, ESG reporting, renovation advice. For a set of houses (the scoring file) the
  label is unknown and must be estimated.
- Goal: predict the label from house characteristics. Success = 1-notch accuracy (being one class off is
  acceptable for the business use: say why). Secondary: understand which characteristics drive the label (XAI).
- Objectives: O1 accurate predictions, O2 explanations the bank can use.
- The business context comes from the team's notes of the Crelan presentation. Write it yourselves, without an AI
  tool (those notes are internal information).

### 2 Data Understanding (`02_data_understanding.tex`)
- Size and feature types (table 01), label distribution + best constant prediction (figure 02), missing values and
  their relation to the label (03, 03b), strongest associations (04 + one of 04d / 04e / 04f), duplicates (05),
  column checks (06), drift (07 + adversarial AUC).
- End with 3–5 **insight → consequence** bullets (each insight leads to a choice in Data Preparation or Modeling).

### 3 Data Preparation (`03_data_preparation.tex`)
- Table or list of the pipeline steps (3.3), each with a **reason**. Where there is a measurement, cite it
  (one-factor ablations: native NaN, out-of-fold encoding, encodings, tree profile).
- Leakage: preprocessor inside the pipeline, refitted per fold; out-of-fold target encoding; test locked.
- Duplicates: counted, not removed (decided after the freeze, so as not to touch the test set again); likely effect
  and next step.
- Feature engineering: date parts only. Domain features were planned but cut for time (limitation).
- Not used and why: SMOTE / oversampling (changes class priors that the 1-notch metric rewards, and creates invalid
  synthetic values in encoded columns), Isolation Forest, cyclical date encoding, missing-code conversion.

### 4 Modeling and Evaluation (`04_modeling_evaluation.tex`)
- Protocol (3.4): dev / test, two CV tiers, same folds, paired comparisons, metrics, test once.
- Decision rule: window rule and why (expected-cost argument); window vs argmax numbers.
- Model comparison table (5.3, table 1): why HGB (best or among the best, handles NaN, fast, no scaling needed).
  Intrinsic models (logistic, tree) as interpretable references.
- Iterative improvement (5.3, table 2): what was tried, in what order, what was kept and why; regression on the
  rank tried and dropped; the honest "within noise" outcome and why the changes are kept anyway
  (no leakage, methodological soundness, simplicity).
- Final model and test result (table 3, confusion matrix).
- Explainability (6.2–6.3): permutation importance, SHAP beeswarm, one waterfall, PDP / ICE; ranking comparison;
  caveats.
- No hyperparameter tuning: say it plainly (default HGB hyperparameters, time). Name the next step
  (`RandomizedSearchCV` with the 1-notch scorer).

### 5 Conclusion (`05_conclusion.tex`)
- Key insights (3), business recommendations (2–3: e.g. where to focus data collection, which characteristics
  to target in renovation advice, how to use a ±1-notch prediction safely), concerns (missing data, drift,
  duplicates, fairness proxies, correlation ≠ causation, model not tuned, predictions near class boundaries).
- Next steps: tuning, domain features, `GroupKFold` / deduplication, refit on 100% of the labelled data, ensembles,
  counterfactuals for owners.

### Use of AI (`06_use_of_ai.tex`, mandatory, not counted)
Facts to use (adapt the wording; the team decides the final text):
- Tool: Claude (Anthropic), used through Claude Code in VS Code as a coding and planning assistant.
- What it did: wrote **generic** code (preprocessing pipeline, CV harness, metrics, export, Data Understanding and XAI
  cells) from the team's design decisions; proposed options that the team chose from (multiple-choice decisions,
  each recorded with its date in `DESIGN_LOG.md`); tested its code on synthetic data only; helped plan the schedule.
- What it did **not** do: it was not given the data, the variable names or descriptions, or the results. The
  team ran everything locally and interpreted the results. Column names live only in a git-ignored config file.
- **Check before writing an absolute "never saw any data":** ask the programmer. On 12 Nov, before the
  confidentiality statement was in place, the assistant read part of a data file. This was reported and the
  content was disregarded. Decide together how to word this honestly.
- Safeguards: git-ignored data / config / outputs, outputs stripped from committed notebooks, error messages
  anonymised before sharing.
- Who wrote the report text: state it truthfully (by the team, or drafted with AI help and edited by the team).

### Appendices (not counted)
- A: course coverage matrix: each course technique → used / tested (with Δ) / considered and rejected, with the reason
  (`DESIGN_LOG.md` Phase 4 lists the rows).
- B: extended results: one-factor ablations (`explore`), all three Phase 1b encodings, extra figures.
- C: reproducibility: Python 3.12.1, `requirements.txt` (exact versions), seed 42 everywhere, Run All, the export
  check (`same labels as the previous xlsx: True`) and the predictions fingerprint, run times. How to rerun from
  the zip: unzip, put the three data files in `data/` next to `code/`, open `code/preprocessing.ipynb` with the
  pinned environment, Run All (the slow CV runs are behind `run_*` flags, off by default; their results are in
  `logs/`). Checked on 7 Dec (synthetic data): the rerun from the unzipped folder gives exactly the submitted predictions.

---

## 8. Final checklist for the report
- [ ] Every number in the text comes from the log or a notebook output, **with the right tier** (report tier for
      the ablation, the first test row for the test score).
- [ ] CV numbers as mean ± std over folds, with the number of folds stated; test score clearly labelled as test.
- [ ] Models on the 15,000-row subsample are not compared with full-dev models.
- [ ] "Within noise" written where it applies; no claims of gains that the paired comparison does not support.
- [ ] XAI section: at least one global and one local method, the course taxonomy, ranking comparison, caveats.
- [ ] Limitations listed: no tuning, no domain features, duplicates not handled, missing codes not converted.
- [ ] No variable names or values in the tracked `.tex` files (only in `report/private/` / the PDF).
- [ ] Counted part ≤ 5 pages; no `\todo` left (`\showtodosfalse` in `main.tex`); figures readable in print.
- [ ] Use of AI section present and accurate.
- [ ] Final PDF compiled **before** the final zip, so the zip picks up the final PDF (`report/main.pdf`). Procedure
      (`DESIGN_LOG.md` task list, 9 Dec): Run All → save the notebook → run the zip cell again → upload.

---

## 9. Glossary
| Term | Meaning |
|---|---|
| Dev / test set | 85% of the labelled data used for all choices / 15% kept aside and scored once at the end |
| Cross-validation (CV) | Split the dev set into k parts; train on k−1, score on the remaining one, rotate. "5×3" = 5 parts, repeated 3 times with different shuffles = 15 scores |
| Fold | One of those train / validate splits |
| Paired comparison | Comparing two runs fold by fold on the **same** folds |
| Ablation | Changing one thing at a time to measure its effect |
| Leakage | Information from the rows being evaluated (or their labels) sneaking into training, which makes scores too optimistic |
| Target encoding | Replacing a category by a statistic of the label for that category (here: mean rank); out-of-fold = computed without the row's own label |
| HGB | Histogram gradient boosting: many small decision trees added one after another, each correcting the previous ones |
| Window rule | Pick the label whose ±1 neighbourhood has the highest total probability |
| Expected rank | Σ k·p(k): probability-weighted average label on the 0 (A+) … 7 (G) scale |
| Permutation importance | Drop in score when one variable is shuffled |
| SHAP | Splits one prediction into additive contributions of each variable, relative to the average prediction |
| PDP / ICE | Average (PDP) and per-row (ICE) prediction as one variable is varied |
| PSI | Population stability index: how much a variable's distribution differs between two files |
| Adversarial validation | A model trying to tell two files apart; AUC ≈ 0.5 means it cannot (no drift) |
| Spearman ρ / Cramér's V | Rank correlation (−1 … 1, with direction) / association strength between two categorical variables (0 … 1) |
