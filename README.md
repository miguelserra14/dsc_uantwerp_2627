# DSC 2026–2027 – Preprocessing decisions

Decisions for the main preprocessing loop, based on the course slides
"Data Preprocessing: Basic" and "Data Preprocessing: Advanced" (Chapter 3.4).
The code is generic and driven by a config; column-to-type assignment is filled in locally.

## General setup
| Topic | Decision |
|---|---|
| Environment | Local Jupyter notebook in VS Code, conda env **`dsc`** (Python 3.12.1) with the exact versions in `requirements.txt` – see [Reproducibility](#reproducibility) |
| Protected data files | The data files are password-protected Excel files. They are decrypted **in memory only** (msoffcrypto-tool); the password is asked with `getpass` and never stored in the notebook |
| Loading cache | Protected files: **no disk cache** (would be an unprotected copy on OneDrive); kept in memory for the kernel session. Unprotected files: `<file>.<sheet>.cache.pkl` next to the source, rebuilt when the source changes (`use_cache` in CONFIG) |
| Project layout | `data/` (Excel files, git-ignored) · `preprocessing/` (`preprocessing.ipynb`, `col_config.py`, `col_config.example.py`) · `requirements.txt` · `README.md` |
| Column assignment | `preprocessing/col_config.py` (target + column lists), loaded by the CONFIG cell; **git-ignored** because variable names are confidential. Template: `preprocessing/col_config.example.py` |
| Local-only settings | Rule (2026-12-01): every setting that holds a **column name** (submission template / ID columns) or a **personal name** (`group_tag`) goes in `col_config.py`, which overrides CONFIG. The notebook's CONFIG keeps placeholders / `None`: nbstripout removes outputs, not code |
| Data files | In `data/` at the project root; the notebook uses `"data_dir": "../data"` (relative to `preprocessing/`). A full path in CONFIG also works. Not tracked by git (see `.gitignore`) |
| Notebook outputs | **nbstripout** git filter (`.gitattributes`): outputs are removed from every committed notebook, so printed column names / counts never reach git. Course notebooks in `tutorials/` are excluded. Every team member runs once: `python -m pip install nbstripout` then, in the repo, `python -m nbstripout --install --attributes .gitattributes` |
| Libraries | Preprocessing logic: pandas / numpy / scikit-learn only (no imbalanced-learn / category_encoders); file reading uses openpyxl, xlrd, msoffcrypto-tool |
| Target | Multiclass, ordered: EPC label mapped to rank 0..7 (A+ = 0 … G = 7) before the pipeline; `to_label` maps back for the export |
| Models consuming the data | Tree-based / boosting (baselines also random forest) |
| Code location | Decided 2026-11-23: **notebook only** (`preprocessing/preprocessing.ipynb`) – preprocessing, metrics, CV harness and baselines in one notebook |
| Output | DataFrames with feature names (X dev, test, scoring; y as ranks) |

## Scope of the first version
Left out for now (may be added later):
- Oversampling (SMOTE / ADASYN)
- External packages (imbalanced-learn, category_encoders)
- Isolation Forest
- Feature interactions / polynomial features

## Splitting
| Topic | Decision |
|---|---|
| Ratios | Decided 2026-11-23 (replaces 70/15/15): **85% dev / 15% test** (from the training file). All model and preprocessing choices by CV on dev; test evaluated **once**, at the end |
| Stratification | Yes, on the target class |
| Random seed | 42 (`CONFIG["random_state"]`, exposed as `SEED`) |
| Scoring file | Only transformed with the pipeline fitted on train, never fitted on |

## Cross-validation and decision rule
Decided 2026-11-23.
| Topic | Decision |
|---|---|
| CV scheme | **Two tiers**, `RepeatedStratifiedKFold` on dev: `explore` 3×1 (fast iteration), `report` 5×3 (numbers for the report). Fixed seed → the **same folds in every run**, so runs are compared fold by fold (`CONFIG["cv_tiers"]`) |
| Pipeline | `Pipeline([("pre", Preprocessor), ("model", ...)])`: the preprocessor is refitted in every fold |
| Metrics | 1-notch accuracy (primary, `PRIMARY = "one_notch_window"`), exact accuracy, MAE on rank |
| Decision rule | **Both measured in every run** (one scorer `SCORING` returning all metric × rule values, one `predict_proba` per fold; probabilities expanded to all 8 classes by `full_proba`, a class missing from a training fold gets 0 – changed 2026-12-01 after a subsample fold missed a rare class): window rule (class k maximising p(k−1)+p(k)+p(k+1)) and argmax. **Window rule for the submission** |
| Baselines (Phase 0) | `DummyClassifier(strategy="prior")` (floor), `HistGradientBoostingClassifier`, `RandomForestClassifier` (200 trees, `min_samples_leaf=5` to limit memory; tuned later), all with the current preprocessing (`run_baselines` in CONFIG) |

## Column-type checks
Decided 2026-11-19, implemented 2026-11-23 (notebook section 2, after the profiling cells, before the split).
| Topic | Decision |
|---|---|
| Training column in no `col_config.py` list | **Error**: the run stops until every column is assigned (replaces "ignored with a warning") |
| `numeric` column that looks like a code | **Error unless listed in `numeric_confirmed`** (new `col_config.py` key: checked by hand, really a number or an ordinal code in the right order). "Looks like a code": 3 to `code_max_levels` (15) whole-number values, whole numbers + a name containing a hint from `code_name_hints`, or a probable missing code |
| Probable missing codes (−1/−9/−99/−999 as the only negative value; 9/99/999/9999 far above the rest) | **Reported only**; conversion to NaN decided in Phase 2 (sentinel values) |
| Ordinal values not in the configured order (train or scoring) | **Warning** with row count and examples; they still become −1. Also warned: a level listed twice, a probable missing code inside an order |
| Numbers stored as text in a `numeric` column | Warning with the share of values that would become missing |
| Shareable output | Added 2026-11-23: a printed **DETAILS** block (confidential) maps anonymous labels C1, C2, … to the column names; the warning / error messages use only labels and reasons (no names, no values) |

## Shareable error summaries
Added 2026-11-23 (imports cell). Every error in the notebook shows the normal traceback (local only: it may contain
column names or values) followed by a **SHAREABLE ERROR SUMMARY** block: quoted text, identifier-like words
(snake_case, camelCase, CAPS) and decimal numbers removed; library file names without paths. Best effort:
**read the block before sharing it** with anyone or any AI tool (an unquoted plain-word name would not be caught).

## Missing values
| Topic | Decision |
|---|---|
| Drop columns | If > 60% missing (measured on train) |
| Numeric imputation | Median |
| Missing indicator | Yes, added for imputed columns |
| Categorical imputation | Separate "Missing" category |

## Outliers and scaling (numeric)
| Topic | Decision |
|---|---|
| Outliers | Clip at 1st / 99th percentile (bounds learned on train) |
| Scaling | Z-score (StandardScaler), configurable: can be switched off or to MinMax |

## Categorical encoding
| Topic | Decision |
|---|---|
| Rare levels | Grouped into "Other" if < 1% of rows (train) |
| Nominal, low cardinality | One-hot encoding, keep all levels, unseen levels ignored |
| High-cardinality threshold | > 40 distinct levels |
| High-cardinality encoding | Hand-written, one-vs-rest per class; both WoE and supervised ratio (Vi) implemented, chosen by a config flag |
| One-vs-rest columns | K columns per variable (one per class) |
| Ordinal | Rank encoding with an explicit order per variable in the config; unknown levels -> -1 |

## Date variables
| Topic | Decision |
|---|---|
| Derived features | Year, month, weekday, is_weekend |
| Cyclical sin/cos | Not used |
| Days since reference date | Not used |
| Raw date column | Dropped after deriving features |

## Implementation details (preprocessing/preprocessing.ipynb)
| Topic | Detail |
|---|---|
| Preprocessor structure | Decided 2026-11-23: **hybrid (approach C)**. Custom pieces (date parts, `Clipper`, `CategoryCleaner`, `HighCardEncoder`, `OrdinalRank`) + sklearn (`SimpleImputer`, `StandardScaler` / `MinMaxScaler`, `OneHotEncoder`) in a `ColumnTransformer`, built inside `Preprocessor` (`BaseEstimator`, `TransformerMixin`) whose settings are plain arguments → each ablation is one `set_params`. Column lists are one argument (`columns`), never logged |
| Category levels as text | Whole-number floats are written as integers (2.0 → "2"), so a code column has the same levels whether or not a file has missing values (`level_text`) |
| Output feature names | One-hot `col__level`; high-card `col__ratio_k` / `col__woe_k` (k = rank); missing indicators `missingindicator_col`; date parts `col__year` … `feature_origin_` maps every output feature to its original variable |
| High-card encoding in CV | `oof_folds` (2026-12-01): 0 = in-sample on the training rows (Phase 0 baseline, default until Phase 1 decides); k ≥ 2 = out-of-fold on the training rows (`StratifiedKFold`, `random_state=SEED`), new rows use the mapping of all training rows. Implemented in `Preprocessor.fit_transform` / `HighCardEncoder.fit_transform` |
| Mean-rank encoding | `high_card_method="meanrank"` (2026-12-01): one column per variable, smoothed mean rank (m-estimate toward the overall mean rank) |
| Native NaN | `impute=None` (2026-12-01): numeric NaN kept (no imputation / indicator), only for models that accept NaN (HGB) |
| Regression on the rank | `RankRegressor` (2026-12-01): regressor on the rank, clipped to 0..7; `predict_proba` = Gaussian over the 8 classes around the predicted rank (`regression_sigma`, default 1 notch), so the same scorers and window / argmax rules apply |
| Model registry | `MODEL_REGISTRY`: name → (model, preprocessor overrides) for every run in sections 8–9; `CONFIG["export_model"]` picks one for the export |
| Order of numeric steps | Clip -> median impute (+ indicator) -> scale |
| Date parts | Treated as numeric afterwards (imputed / clipped / scaled like other numerics) |
| "Missing" category | Never grouped into "Other" |
| Unseen categories (validation folds/test/scoring) | Mapped to "Other"; for high-card encoding they get the class prior (ratio) or 0 (WoE) if "Other" did not occur in train |
| Supervised ratio smoothing | m-estimate toward the class prior, m = 1 (`ratio_smoothing`) |
| WoE adjustment | +0.5 on counts to avoid log(0) (`woe_adjustment`) |
| Columns not listed in CONFIG | Error at load time (see [Column-type checks](#column-type-checks)) |
| Missing indicators | Only for numeric columns that had missing values in train |

## Leakage rules
- Every imputer, clipper, scaler and encoder is fitted on the training rows only (in CV: the training folds).
- WoE / supervised ratio mappings are computed from the training target only.
- Validation folds, test and scoring sets are only transformed.

## Challenge facts that drive the design
Source: course submission instructions (details in `tutorials/PROJECT_INFO.txt`, kept local).
| Fact | Consequence |
|---|---|
| Target = EPC label, 8 **ordered** classes A+ > A > B > C > D > E > F > G | Encode target as rank 0..7; ordinal-aware encodings and decision rule |
| Official metric = **1-notch accuracy** (correct if within one class) | CV harness optimises it; exact accuracy and rank-MAE reported as secondary |
| Grade: report 4/5, 1-notch accuracy 1/5 | Every choice measured and justified (experiment log, ablation table, explainable AI) |
| Updated 2026-11-26: "Please remember to add content about **Explainable AI**" (lab session, Blackboard Tutorial → Week 7) | XAI in Modeling and Evaluation is **required**, not optional: at least one method is implemented and discussed (Phase 4) |
| Code is inspected to verify it **matches the predictions** | Fixed seeds, Run All reproduces the submitted xlsx; final notebook writes the template |
| Predictions for all 76,906 scoring rows, labels "A+".."G", template format | Export cell with checks (row count, valid labels, template columns) |
| "Use of AI" section is mandatory | Keep a log of how AI was used (Claude never saw data or variable descriptions) |
| Peer review adjusts individual grades | Visible, agreed work split within the group |
| Deadline 2026-12-10 23:59 CET, unlimited attempts before | Submit a valid early zip as a safety net; final freeze a few days before |

## Reproducibility
Decided 2026-11-12.
| Topic | Decision |
|---|---|
| Package versions | `requirements.txt` (project root) pins **exact** versions (`==`), including scikit-learn's own dependencies (scipy, joblib, threadpoolctl). Python version 3.12.1 is pinned in the conda command below |
| Environment | Dedicated conda env `dsc`, separate from `base` and other projects |
| Version check | First notebook cell compares installed versions (and Python) with `requirements.txt`: missing package → error; different version → **warning** (must be clean for the final run) |
| Changing a version | Only on purpose: edit `requirements.txt`, reinstall, commit both together, note it in the experiment log |
| Seed | One value, `SEED = CONFIG["random_state"]` (42). **Rule:** pass `random_state=SEED` explicitly to every split, CV splitter, model, permutation importance and subsample. `random.seed` / `np.random.seed` are set too, only as a safety net |
| Deterministic order | Never let column / level order depend on a `set` (string hashing changes per run): use `sorted(...)` or `dict.fromkeys(...)` |

Setup, once per computer (Anaconda Prompt, in the project folder):
```
conda create -n dsc python=3.12.1
conda activate dsc
python -m pip install -r requirements.txt
python -m nbstripout --install --attributes .gitattributes
```
Then in VS Code: *Select Kernel* → *Python Environments* → `dsc`.

## Experiment log
Decided 2026-11-12 (analysis in `design_choices/phase0_choices.txt`, kept local). Both files local and git-ignored.
| Topic | Decision |
|---|---|
| Files | **Two files** linked by `run_id`: `experiments.csv` (one row per experiment, summary) and `folds.csv` (one row per fold) |
| `experiments.csv` columns | `run_id`, `timestamp`, `name`, key settings (`model`, `profile`, `high_card_method`, `decision_rule`), `n_rows`, `settings_json`, `git_commit`, `git_dirty`, mean and std of each metric |
| `folds.csv` columns | `run_id`, `repeat`, `fold`, one column per metric |
| Settings | All scalar settings (preprocessing + model hyperparameters) in one JSON text column, plus the key columns above. **Column lists are never logged** (confidential) |
| Reproducibility | Git commit hash + dirty flag (uncommitted changes) on every row |
| Labelling | Short experiment name only |
| Metric columns | `{metric}_{rule}` for metric ∈ one_notch / exact / mae and rule ∈ window / argmax (`_mean` / `_std` in experiments.csv), plus `cv_tier`, `cv`, `fit_time_mean`. MAE stored as a positive number |
| Location | `outputs/` at the project root (`CONFIG["experiments_dir"]`, git-ignored) |

## Explainable AI
Decided 2026-11-26, after the course session "Explainable AI (XAI)" (slides in `tutorials/slides/`). XAI content is
required in Modeling and Evaluation (see [Challenge facts](#challenge-facts-that-drive-the-design)).
| Topic | Decision |
|---|---|
| Methods | **Grouped permutation importance** (already planned) + **SHAP** (global beeswarm, local waterfall) + **PDP / ICE** (`sklearn.inspection`) + **counterfactuals** (DiCE). LIME not used: unstable between runs (slide 20), SHAP covers the local view. Intrinsic comparison: surrogate tree (still open) |
| Report framing | Course taxonomy global / local × intrinsic / post hoc (slide 7): permutation importance, SHAP summary, PDP = global post hoc; SHAP waterfall, ICE, counterfactuals = local post hoc. Rankings of permutation importance and SHAP compared (slide 13: "always compare and interpret") |
| When | **Phase 3 and Phase 4.** Phase 3: as an improvement tool (slide 19): spurious correlations / leakage, feature ideas from non-linear PDP shapes and interactions, explaining the errors (rows off by ≥ 2 notches), variables with near-zero importance as drop candidates – each idea tested in CV and logged. Phase 4: final figures on the final model |
| Output explained | **Expected rank** Σ k·p(k) as the main output (one number on the ordinal scale: "better / worse label"), plus the per-class view for 1–2 classes (as in the slides) |
| SHAP technique | TreeSHAP on the fitted model in the encoded feature space, values **summed per original variable** with `feature_origin_` (SHAP values are additive). TreeSHAP gives per-class log-odds; the expected rank (a function of probabilities) uses a model-agnostic explainer on a subsample. To check when implementing: TreeSHAP support for multi-class `HistGradientBoostingClassifier` (fallback: permutation explainer on a subsample, or the random forest) |
| PDP / ICE | Directly on the `Pipeline` with the raw variables (no grouping needed); ICE on a subsample (~150 rows, `random_state=SEED`); expected rank via a small wrapper. Caveat for the report: correlated variables give unrealistic combinations (slide 15) |
| Counterfactuals | DiCE on the `Pipeline`, a few houses, target **one notch better** than the prediction, `features_to_vary` restricted to **actionable** variables (new `col_config.py` key `actionable`, filled in by the team: e.g. what a renovation can change). Business link: recourse for home owners / Crelan's ESG goals. Caveat: correlations, not causes (slide 18) |
| Fairness | Slide 4: check whether variables that act as proxies for protected attributes drive predictions; discussed under "concerns" in the Conclusion |
| Packages | `shap` and `dice-ml` added to `requirements.txt` **on purpose** when implemented (exact versions, compatibility with the pinned numpy / scikit-learn checked, noted in the experiment log) |
| Confidentiality | XAI outputs (plots, values, variable names) stay local: `report/figures/` git-ignored, never shared with AI tools. The course Colab exercises run only on course data, **never on project data** (cloud service) |

## Report
Decided 2026-11-12. Skeleton in `report/` (requirements from `tutorials/PROJECT_INFO.txt`, section 4).
| Topic | Decision |
|---|---|
| Tool | LaTeX (Overleaf); `report/main.tex` + one file per section in `report/sections/` (fewer edit conflicts) |
| Structure | Cover · 1 Business Understanding · 2 Data Understanding · 3 Data Preparation · 4 Modeling and Evaluation · 5 Conclusion (counted, max 5 pages, numbered 1–5) · Use of AI (mandatory) · References · Appendices A coverage matrix, B extended results, C reproducibility (not counted, roman numbering) |
| Page budget per section | **Open** – decide later |
| Section owners | **Open** – not assigned yet |
| Placeholders | `\todo{...}` (red; hide with `\showtodosfalse`) and `\figplaceholder{...}` |
| Confidentiality | Tracked `.tex` files contain no variable names or data values; `report/figures/` and the compiled PDF are git-ignored |
| Local build | `pdflatex` → `bibtex` → `pdflatex` ×2 (MiKTeX; `latexmk` needs Perl, which is not installed) |

## Roadmap
Status: **planned, decisions still to be asked** (multiple choice) before each phase.
Items marked *(proposed)* are recommendations, not decisions.
Updated 2026-11-19 with the course session "Modelling and Evaluation (2)" and the handbook's DSC tips (chapter 4);
2026-11-26 with the XAI session; 2026-12-01 schedule compressed (see the latest status below). The phase sections
keep their original dates; the revised schedule takes precedence.

**Status 2026-11-23:** Phase 0 implemented in the notebook (column-type checks, rank target, 85/15 split,
hybrid sklearn-compatible Preprocessor, metrics + both decision rules, two-tier CV harness with the
experiment log, Dummy / HGB / RF baselines), tested on synthetic data only. Still open in Phase 0: the export
cell and a first valid submission; out-of-fold probability storage (open decision).

**Status 2026-11-26:** export (section 9: template filled, row / label / read-back checks; model, fit set and
decision rule in CONFIG) and submission zip (section 10) added. To do locally: run the baselines on the real data,
set `group_tag` (and the template column keys if needed), export, upload the zip as the **safety-net submission**.

**Status 2026-12-01:** XAI methods decided (see [Explainable AI](#explainable-ai)). No code changes since 26 Nov;
the baselines on the real data and the safety-net submission are still to be done locally. Phase 1 (planned 26–30 Nov)
not started → schedule compressed below.

Revised schedule *(proposed 2026-12-01, replaces the one of 2026-11-23; 8 days left to the planned 9 Dec submission)*:
| Dates | Work | Notes |
|---|---|---|
| **1–2 Dec** | **Finish Phase 0:** baselines on the real data, export, **upload the safety-net zip**. **Short Phase 1** (list below) | Most urgent: a valid submission |
| 1–4 Dec (parallel, team) | Phase 2 checks, domain-feature spec sheet, `actionable` list, first drafts of Business and Data Understanding | No code needed |
| **3–4 Dec** | **Phase 3:** XAI as improvement tool (SHAP / PDP / ICE / error analysis → ideas tested in CV), grouped permutation importance, domain features, tuning of the best model (`RandomizedSearchCV`) | 03 Dec session (tabular foundation models): report only |
| **5–6 Dec** | Simple ensemble (probability average, only if it helps in CV) → **freeze** | Stacking only if time allows |
| **7–9 Dec** | Final ablation table (`report` tier 5×3), test once, refit, export, **final XAI figures** (SHAP, PDP / ICE, DiCE), report finished → **submit 9 Dec** | 08 Dec Q&A: last chance for questions |
| 10 Dec 23:59 | Deadline (one day buffer) | |

**Short Phase 1** *(proposed 2026-12-01)* – kept (largest expected gains, and the model comparison table the report needs):
1. "tree" profile (no scaling / clipping);
2. native NaN in HGB vs median + indicator;
3. out-of-fold target encoding for high-cardinality columns;
4. model comparison: course models (KNN, decision tree, logistic regression, random forest, SVM on a subsample) + HGB, `explore` tier;
5. classification vs regression on the rank.

Cut or reduced (listed in the course coverage matrix with the reason): ordinal Frank & Hall decomposition,
`IterativeImputer` / `KNNImputer`, full SVM, class-weight ablation, stacking, tabular foundation models (discussion only).

**Status 2026-12-01 (evening):** short Phase 1 implemented (notebook section 9; export / zip are now sections 10–11),
tested on synthetic data only. Ablations on HGB, one change each vs `p1_base`: tree profile, native NaN, out-of-fold
target encoding (5 folds), WoE, mean-rank encoding, regression on the rank. Model comparison: logistic regression,
decision tree (+ HGB / RF from section 8) on the full dev set; KNN, SVM-RBF and HGB on a stratified subsample of
15,000 dev rows. Fold-by-fold comparison with `compare_runs`.

**Next steps (2026-12-01):**
1. Commit; merge `phase0-foundation` into `main` (`git checkout main && git merge --ff-only phase0-foundation`).
2. Locally: set `group_tag`, Run All, choose `export_model` from the baselines' CV, export, save the notebook, build the zip, **upload to Blackboard**.
3. Team: assign report section owners and the page budget; split the Phase 2 checks, the feature spec sheet and the `actionable` list.
4. ~~Implement the short Phase 1~~ – done 2026-12-01 (notebook section 9, tested on synthetic data); **run it locally** and pick the winners.
5. Email the two open questions (see [Course calendar](#course-calendar-to-use)).
6. Open decision: surrogate tree (yes / no).

### Phase 0 – Foundation (week of 12–18 Nov)
- Preprocessor made sklearn-compatible (`BaseEstimator`, `TransformerMixin`) so it runs inside
  `Pipeline([("pre", ...), ("model", ...)])` and is refitted in every CV fold (no leakage of target encodings).
- Target mapped to rank 0..7 (A+ = 0 … G = 7) with the inverse mapping for the export.
- Metric functions: 1-notch accuracy (primary), exact accuracy, MAE on rank.
- Scorer for 1-notch accuracy used in **all** CV and tuning, built with
  one callable scorer (originally `make_scorer(..., response_method="predict_proba")`) so the decision rule (window or argmax) is applied inside
  the scorer; multi-metric `scoring` dict with `refit` on 1-notch accuracy. All course examples use
  `scoring="accuracy"` (exact accuracy + argmax), which is not the official metric: never reuse them unchanged.
- **Window decision rule** *(proposed)*: predict the class k maximising p(k-1) + p(k) + p(k+1).
  This is the Bayes-optimal rule for 1-notch accuracy given calibrated probabilities; compared with plain argmax.
  Justification for the report: the official metric is a cost matrix (cost 0 if |true − predicted| ≤ 1, else 1),
  and minimising the expected cost – the course's cost-matrix decision (German credit, handbook 3.5) – gives
  exactly this rule. Side effect: it practically never predicts A+ or G (only on ties).
- Out-of-fold probabilities *(proposed)*: the harness stores the predicted probabilities of every run
  (local, git-ignored, linked by `run_id`, same fixed folds). Blends / stacking, window rule vs argmax,
  calibration and the confusion matrix by notch distance can then be evaluated without refitting.
- Evaluation harness: `RepeatedStratifiedKFold`, results (mean ± std, per fold) appended to a local,
  git-ignored `experiments.csv`; test set used once at the end.
- Probe model *(proposed)*: `HistGradientBoostingClassifier` (sklearn, native NaN / categoricals).
- Export cell for the submission template.

### Phase 1 – Biggest expected gains (19–25 Nov)
- Out-of-fold target encoding for high-cardinality columns (backlog 3): `fit_transform` encodes train
  out-of-fold, `transform` uses the full-train mapping; checked against `sklearn.preprocessing.TargetEncoder`.
- Ordinal target encoding (backlog 2) *(proposed default)*: mean rank per category (1 column) or
  cumulative P(rank ≤ k) (7 columns), instead of 8 one-vs-rest columns.
- Separate thresholds: `rare_min_frac` for one-hot, lower `te_min_count` for target encoding; smoothing `m` tuned in CV.
- "tree" profile: no scaling / clipping, low-cardinality nominals as native categoricals.
- Class weights (backlog 8): *(proposed)* **off by default** – 1-notch accuracy is an overall accuracy and rewards
  frequent classes; tested once in the ablation.
- Classification vs regression on the rank + rounding (cut points tuned for 1-notch accuracy), compared under
  the same CV; *(proposed 2026-11-23)* also an ordinal decomposition (Frank & Hall: 7 binary models P(rank > k),
  combined into class probabilities, so the window rule still applies) – sklearn only.
- Missing-value ablation (course slides Prep 1–2): median + indicator · native NaN in HGB ("keep") ·
  `IterativeImputer` · `KNNImputer` (on a subsample if too slow).
- Model comparison table under the same harness and metric: the course models (KNN, decision tree,
  logistic regression, random forest, SVM) + HGB. KNN / SVM / logistic use the scaled profile;
  SVM-RBF is O(n²) → subsample or `LinearSVC`.
- Ablation method (course "for loop" over preprocessing choices, 19 Nov): **one factor at a time** from the
  baseline, compared fold by fold on the same folds; full factorial only for pairs expected to interact
  (e.g. imputation × model profile). A full grid of all options would be hundreds of combinations × 15 folds.
- Tuning with the preprocessor inside the Pipeline: `RandomizedSearchCV` (course, 19 Nov) for large spaces,
  coarse grid first, then finer (handbook 4.1.3); `HalvingRandomSearchCV` as the faster variant.
  Check grids copied from the course: `min_samples_split` must be ≥ 2 (the slide grid has 1 → failed fits);
  the scorer name is `roc_auc`, not `auc` (and neither is our metric).
- Oversampling (SMOTE / ADASYN) *(proposed)*: not used – argued from the metric (changes class priors,
  invalid synthetic values in encoded columns); if tested, only inside training folds.

### Phase 2 – Data understanding checks (19–25 Nov, run locally by the team)
- Duplicates / same property in several rows (backlog 5) → `GroupKFold` if needed.
- Sentinel / capped values → NaN + indicator or `is_capped` flag.
- Near-constant, duplicated, highly correlated columns.
- Drift train vs scoring (backlog 4): adversarial validation + PSI per variable.
- Missingness mechanism (MCAR / MAR / MNAR – selection bias): is being missing related to the EPC label
  or to other variables? Justifies indicators vs imputation in the report.
- Isolation Forest *(proposed)*: anomaly score as a **feature** and as a diagnostic (inspect the most
  anomalous rows for data errors). **Never remove scoring rows** (all 76,906 need a prediction);
  removing training rows is only one ablation line.
- Time features: test cyclical sin/cos for month and whether weekday / weekend add anything.

### Phase 3 – New information and selection (26 Nov – 2 Dec)
- Domain features from a spec sheet filled in by the team (backlog 6): ratios, age instead of year,
  group aggregates, count encoding, missing count per row.
- Grouped permutation importance on held-out folds (backlog 7): per original variable **and per feature group**
  (groups from the business presentation – mapping filled in locally) → answers the business
  question and drives feature removal. Impurity-based `feature_importances_` (course) not used: biased toward
  continuous, high-cardinality and target-encoded features.
- XAI as an improvement tool (decided 2026-11-26, see [Explainable AI](#explainable-ai)): SHAP and PDP / ICE on the
  current best model → spurious correlations / leakage, feature ideas (non-linear shapes → binning or transforms,
  interactions → new features), explanations of the rows off by ≥ 2 notches, near-zero variables as drop candidates.
  Every idea is a CV run in the experiment log (material for the "iterative improvement" part of the report).
- Hyperparameter tuning of the final model(s). Prefer size-independent settings (fractions, early stopping),
  because the final model is refit on more data than it was tuned on (see Phase 4).

### Phase 4 – Freeze and submit (3–10 Dec)
- Ensemble (course slide 8) *(proposed)*: average of the probabilities of diverse models (e.g. HGB + random forest
  + logistic, each with its own preprocessing profile), then the decision rule; or stacking with a logistic
  meta-model on out-of-fold probabilities (it also calibrates them, which the window rule needs). Screened first on
  the stored out-of-fold probabilities; `StackingClassifier` inside the harness (≈ 6× the cost per base model)
  only for the finalists. One line in the ablation table.
- Final ablation table (baseline → + each step), computed **with the final tuned hyperparameters fixed**
  (the models in earlier ablations are under-tuned, handbook 4.3.1).
- Model chosen by CV; test set evaluated once. (Handbook 4.3.2 picks the model with the best test score – not
  followed: the test set would become a validation set and its score optimistic.)
- Final refit on 100% of the labelled data *(proposed, course slide 11)*: `pipeline.fit` on all labelled rows,
  scoring file only transformed (no concatenation of training and scoring frames as in handbook 4.3.2).
- Explainability for the report (**required**, decided 2026-11-26, see [Explainable AI](#explainable-ai)) on the final
  model: grouped permutation importance, SHAP beeswarm (expected rank + 1–2 classes) and 1–2 waterfalls, PDP / ICE for
  the top variables, DiCE counterfactuals (one notch better, actionable variables only), confusion matrix by notch
  distance; limitations (correlated variables, not causal) stated in the report.
- Surrogate tree *(proposed)*: shallow decision tree fitted on the final model's predictions, visualised, with its
  fidelity (agreement with the model) reported – a course technique (intrinsic, global), readable for non-programmers.
- Optional: interpretable linear profile (WoE / ordinal logistic) as comparison or ensemble member.
- Tabular foundation models (03 Dec session) *(proposed)*: only a version that runs **locally** – cloud clients send
  the data to an external server, which the NDA forbids (handbook 4.2). Training-size limits mean subsampling, and the
  session is after the feature freeze → mainly discussion in the report, at most an extra ensemble member.
- **Course coverage matrix** (appendix): every technique from the course slides → considered / tested
  (Δ 1-notch accuracy in CV) / used or rejected, with the reason. Rows from 19 Nov: RandomizedSearchCV, for loop over
  preprocessing, ensemble / stacking, tree visualisation, feature importance (impurity vs permutation),
  SHAP / counterfactuals, retraining on all labelled data; from 26 Nov: LIME (rejected: unstable), SHAP beeswarm /
  waterfall, PDP / ICE, counterfactuals (DiCE), intrinsic models (logistic coefficients, small tree); from 03 Dec:
  tabular foundation models.
- Pipeline freeze ~6 Dec; predictions xlsx from Run All; zip submitted by 9 Dec (one day buffer).

### Open decisions (to ask before implementing)
Decided 2026-11-23 (see [Cross-validation and decision rule](#cross-validation-and-decision-rule)): CV scheme,
data used for CV (85/15), baseline models, window rule vs argmax, preprocessor structure, code location.

Still open: default high-card encoding (mean rank / cumulative / one-vs-rest) · classification vs regression vs
ordinal decomposition (measured in Phase 1).

Added 2026-11-19: store out-of-fold probabilities (yes / no) · final refit on 100% of the labelled data ·
tuning search (randomized / halving / grid) · ensemble (none / probability average / stacking) ·
surrogate tree (yes / no) · tabular foundation models (skip / local test / report only).
Decided 2026-11-26: XAI methods, timing and explained output (see [Explainable AI](#explainable-ai)).

### Course calendar to use
Corrected 2026-11-19 from the timeline in the "Modelling and Evaluation (2)" slides.
- 19 Nov – Modelling + evaluation (2): RandomizedSearchCV, for loop over preprocessing, ensembles, model
  understanding (added to the phases above).
- 26 Nov – Explainable AI methods: done, methods chosen (see [Explainable AI](#explainable-ai)). **Still to ask (by email)**:
  (1) whether variable names may be in code on a private GitHub repo (`col_config.py` is git-ignored for now),
  (2) whether a CV harness with 1-notch accuracy is accepted as validation.
- 03 Dec – Tabular foundation models: after the feature freeze; mainly for the report (local-only rule, Phase 4).
- 08 Dec (Tue 14:00–16:00, room p114) – optional Q&A, last chance for DSC questions. Too late for design
  questions: freeze ~6 Dec, submission 9 Dec.
- 10 Dec 23:59 – submission deadline.

## Backlog mapping
The 8 original backlog ideas are all scheduled above: 1 → Phase 4 (and the harness in Phase 0),
2 → Phases 0–1, 3 → Phase 1, 4–5 → Phase 2, 6–7 → Phase 3, 8 → Phase 1.
