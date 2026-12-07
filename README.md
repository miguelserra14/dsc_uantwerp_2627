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
| Project layout | `data/` (Excel files, git-ignored) · `preprocessing/` (`preprocessing.ipynb`, `data_understanding.ipynb` (from 4 Dec), `dsc_utils.py`, `dsc_checks.py`, `dsc_model.py` (from 7 Dec), `col_config.py`, `col_config.example.py`) · `report/` · `requirements.txt` · `README.md` |
| Column assignment | `preprocessing/col_config.py` (target + column lists), loaded by the CONFIG cell; **git-ignored** because variable names are confidential. Template: `preprocessing/col_config.example.py` |
| Local-only settings | Rule (2026-12-01): every setting that holds a **column name** (submission template / ID columns) or a **personal name** (`group_tag`) goes in `col_config.py`, which overrides CONFIG. The notebook's CONFIG keeps placeholders / `None`: nbstripout removes outputs, not code |
| Data files | In `data/` at the project root; the notebook uses `"data_dir": "../data"` (relative to `preprocessing/`). A full path in CONFIG also works. Not tracked by git (see `.gitignore`) |
| Notebook outputs | **nbstripout** git filter (`.gitattributes`): outputs are removed from every committed notebook, so printed column names / counts never reach git. Course notebooks in `tutorials/` are excluded. Every team member runs once: `python -m pip install nbstripout` then, in the repo, `python -m nbstripout --install --attributes .gitattributes` |
| Libraries | Preprocessing logic: pandas / numpy / scikit-learn only (no imbalanced-learn / category_encoders); file reading uses openpyxl, xlrd, msoffcrypto-tool |
| Target | Multiclass, ordered: EPC label mapped to rank 0..7 (A+ = 0 … G = 7) before the pipeline; `to_label` maps back for the export |
| Models consuming the data | Tree-based / boosting (baselines also random forest) |
| Code location | Decided 2026-11-23: **notebook only** (no `.py` modules) – preprocessing, metrics, CV harness, baselines and export in `preprocessing/preprocessing.ipynb`. Decided 2026-12-03: the Data Understanding tables and figures in a **second notebook** `preprocessing/data_understanding.ipynb` (own loading cell, run by the colleagues); both go in the submission zip. **Decided 2026-12-07 (replaces "notebook only")**: the functions and classes are in three modules next to the notebooks – `dsc_utils.py` (shared by both notebooks: label scale, environment check, shareable error summaries, data reading, figures), `dsc_checks.py` (column-type checks, `col_config.py` setup helpers), `dsc_model.py` (Preprocessor, metrics, decision rules, model wrappers); the notebooks keep the settings, the experiments and the results. Code moved unchanged; the modules go in the zip too. After changing a module: restart the kernel |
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

## Implementation details (preprocessing/dsc_model.py, used by preprocessing.ipynb)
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
| Page budget per section | **Open – decide 3 Dec.** *(Proposed)*: Business Understanding 0.5 · Data Understanding 1 · Data Preparation 1 · Modeling and Evaluation 2 (models, ablation table, XAI) · Conclusion 0.5 = 5 pages |
| Section owners | **Open – decide 3 Dec.** *(Proposed, from the team roles)*: data & domain owner → Business + Data Understanding; evaluation & story owner → Modeling and Evaluation text + Conclusion; programmer → Data Preparation, Use of AI, Appendices (coverage matrix, reproducibility). Everyone reviews the whole report on 8 Dec |
| Placeholders | `\todo{...}` (red; hide with `\showtodosfalse`) and `\figplaceholder{...}` |
| Confidentiality | Tracked `.tex` files contain no variable names or data values; `report/figures/` and the compiled PDF are git-ignored |
| Local build | `pdflatex` → `bibtex` → `pdflatex` ×2 (MiKTeX; `latexmk` needs Perl, which is not installed) |

## Roadmap
Reviewed 2026-12-03 against the course requirements (`tutorials/PROJECT_INFO.txt`, summarised in
[Challenge facts](#challenge-facts-that-drive-the-design)). The **requirements checklist** and the **plan for 3–10 Dec**
take precedence; the phase sections further down are the design record (what was planned and why, original dates),
each with a status line. Earlier schedules (23 Nov, 1 Dec) are in the git history of this file.
Items marked *(proposed)* are recommendations, not decisions.

**Decided 2026-12-03:**
| Topic | Decision |
|---|---|
| Scope of the last week | **Report first, slim code.** Must: Data Understanding code, duplicates check, XAI (grouped permutation importance + SHAP + PDP / ICE), 2–4 domain features, short tuning, ablation table, test set once. Cut: ensemble / stacking (and with it the out-of-fold probability storage), Isolation Forest, cyclical sin/cos, a local tabular foundation model test. DiCE counterfactuals and the surrogate tree only if time is left (8 Dec) |
| Final fit for the scoring file | **Dev only (85%)**, `export_fit_on = "dev"` (already the default): the submitted model is exactly the one scored on the test set. The refit on 100% (course slide 11) is not used; the report names it as a possible gain |
| Data Understanding code | **Separate notebook** `preprocessing/data_understanding.ipynb` with its own loading cell: the colleagues run it in parallel without touching the main notebook. Added to the submission zip |

### Requirements checklist (status 2026-12-03)
| Requirement (`PROJECT_INFO.txt`) | Status | Still to do |
|---|---|---|
| One zip `DSC_ML4B_GroupXX_Name1_Name2_Name3.zip`, uploaded by one student | Section 11 builds it from `group_tag` (adds `data_understanding.ipynb` when it exists) | Never built on the real data. **Safety-net upload today** |
| Code reproduces the predictions (Run All, fixed seeds) | Seeds, version check, slow runs behind CONFIG flags (`run_phase1b` added 3 Dec) | 9 Dec: clean-kernel Run All gives the same xlsx as the one uploaded |
| Predictions xlsx: all 76,906 rows, labels A+..G, template format | Section 10, with checks | First export on the real data (today) |
| Report: max 5 pages, CRISP-DM sections | Skeleton only: every section still has `\todo` | **Biggest gap** (4/5 of the grade): owners and page budget today, drafts from today (plan below) |
| – Business Understanding | Not written | Draft 3–4 Dec (needs no results) |
| – Data Understanding: size, feature types, missing values, distributions, insights | **No code yet** (only the column-type checks) | `data_understanding.ipynb` (4 Dec) → tables and figures → draft 4–5 Dec |
| – Data Preparation: missing values, outliers, duplicates, feature engineering, encoding – key choices justified | Missing values, outliers and encoding implemented and measured (Phase 1 ablations) | **Duplicates not checked**; feature engineering is only the date parts → 2–4 domain features from the team's spec sheet |
| – Modeling and Evaluation: models, method, metrics | Harness, 1-notch accuracy, both decision rules; baselines and Phase 1 runs | Model comparison **not logged** (re-run); short tuning; **no test-set cell yet** (test evaluated once) |
| – Explainable AI (expected since 26 Nov) | Methods decided, **nothing implemented**; `shap` not in `requirements.txt` | Grouped permutation importance, SHAP, PDP / ICE (5–7 Dec) |
| – Iterative improvement process | Experiment log; Phase 1 ablations (`explore`) | Final ablation table from the logged runs (7 Dec) |
| – Conclusion: insights, business recommendations, concerns | Not written | After the XAI results (7–8 Dec) |
| – Use of AI (mandatory) | Skeleton | Draft 3–4 Dec from the README decisions and the git history (Claude wrote generic code tested on synthetic data and never saw data or variable descriptions) |
| Peer review adjusts individual grades | Roles only proposed (programmer / data & domain owner / evaluation & story owner) | Confirm roles and section owners today; keep a short who-did-what list |
| Deadline 10 Dec 23:59, unlimited attempts | Nothing uploaded yet | Safety net today, updated zip 7 Dec, final zip 9 Dec |

### Plan 3–10 Dec
*(proposed 2026-12-03, replaces the schedule of 1 Dec)*. Run times (1 Dec): HGB ≈ 4–12 min per `explore` run,
`report` ≈ 6× that → long runs overnight.
| Day | Code (programmer + Claude) | Team (colleagues) | Report (section owners) |
|---|---|---|---|
| **Thu 3 Dec** | ~~Commit + push, `run_phase1b` flag~~ (done). Export with a Phase 1b combination → **upload the safety-net zip**. Overnight: Phase 1b in `report` (≈ 2–5 h) | Confirm roles, section owners, page budget | Business Understanding, Use of AI |
| **Fri 4 Dec** | Phase 1b winner → baseline + `export_model`. Model comparison re-run, logged (≈ 30–60 min). Claude: `data_understanding.ipynb`, test-set cell, XAI cells | Run `data_understanding.ipynb`; duplicates verdict; spec sheet for 2–4 domain features | Data Understanding |
| **Sat 5 Dec** | XAI as an improvement tool on the winner → domain features and drop candidates tested in `explore`. Overnight: short tuning (`RandomizedSearchCV`, `explore` tier) | Read the XAI figures: business story, feature ideas | Data Preparation |
| **Sun 6 Dec** | Tuned settings chosen → **freeze** (features + pipeline). Overnight: final `report`-tier runs for the ablation table | | Modeling and Evaluation: method part |
| **Mon 7 Dec** | Test set **once**, export (fit on dev), final XAI figures → **upload the updated zip** | Interpret the results | Modeling results, Conclusion |
| **Tue 8 Dec** | DiCE / surrogate tree only if time is left. Q&A 14:00–16:00 (p114) | Review the whole report (5-page limit, no `\todo` left) | Full draft, appendices |
| **Wed 9 Dec** | Clean-kernel Run All → same xlsx as uploaded; zip with the report PDF → **submit** | Proofreading | Final PDF |
| Thu 10 Dec | Buffer only (deadline 23:59) | | |

**Task list (updated 2026-12-04)** – code, local runs, team and report in one list. ✅ done · ⏸ on hold · ☐ to do.
Who: **C** = Claude, **P** = programmer (local runs), **T** = team, **R** = section owners.

*3 Dec*
1. ✅ Commit and push (`d76c627`). **C**
2. ✅ `run_phase1b` CONFIG flag (default `False`; combinations always registered), `export_model = "p1c_woe"`, zip adds
   `data_understanding.ipynb` when it exists. **C**
3. ✅ Safety net: Run All with every `run_*` flag `False` (done 4 Dec) → sections 10–11. Upload to Blackboard: to confirm. **P**
4. ✅ (6 Dec) Phase 1b in `report` (`run_phase1b = True`, 2–5 h, then back to `False`). Winner = best mean delta with most folds
   better; within noise → the simpler / more explainable encoding → new baseline and `export_model`. **P**
5. ⏸ Confirm roles, section owners and page budget (proposal in [Report](#report)). **T**
6. ⏸ Start Business Understanding and Use of AI. **R**

*4 Dec*
7. ✅ (6 Dec) Phase 1b winner → baseline + `export_model`: **`p1c_meanrank`**. **P**
8. ☐ (prepared 6 Dec: `run_baselines` + `run_model_comparison` = `True`, Run All) Model comparison re-run, logged (`run_model_comparison = True`, ≈ 30–60 min). **P**
9. ✅ (7 Dec, tested on synthetic data; `matplotlib` + `shap` pinned in `requirements.txt`, run `pip install -r requirements.txt` once) `data_understanding.ipynb`: loading cell, size / type table, label distribution, missing values (per variable and
   per class), distributions, duplicates, near-constant / duplicated / correlated columns, sentinel codes, adversarial
   validation + PSI (see [Phase 2](#phase-2--data-understanding-checks-1925-nov-run-locally-by-the-team)). **C**
10. ✅ (7 Dec, section 10b, flag `run_test_eval`) Test-set cell: fit on dev, test scored once with both rules, logged. **C**
11. ✅ (7 Dec, section 12, flag `run_xai`; explains the submitted model on test rows) XAI cells: `shap` in `requirements.txt` (exact version, compatibility checked), grouped permutation importance,
    SHAP, PDP / ICE, confusion matrix by notch distance, rows off by ≥ 2 notches. **C**
12. ☐ Run `data_understanding.ipynb`; duplicates verdict; spec sheet with 2–4 domain features. **T**
13. ☐ Data Understanding draft. **R**

*5 Dec*
14. ✂ Cut 7 Dec: XAI as an improvement tool (XAI = final figures only). **P**
15. ☐ Duplicates handled per the verdict; sentinel codes → NaN only if a one-line change. **C / P**
16. ✂ Cut 7 Dec: 2–4 domain features + missing count per row, each tested in `explore`. **C / P**
17. ✂ Cut 7 Dec: drop candidates. **P**
18. ✂ Cut 7 Dec: short tuning (`RandomizedSearchCV`, `explore`, ≈ 20 candidates). **C / P**
19. ☐ Read the XAI figures: business story, feature ideas. **T**
20. ☐ Data Preparation draft. **R**

*6 Dec*
21. ✅ (7 Dec) **Freeze**: `p1c_meanrank`, default HGB hyperparameters. **P**
22. ☐ Overnight: final `report` runs for the cumulative ablation table. **P**
23. ☐ Modeling and Evaluation: method part. **R**

*7 Dec*
24. ✅ (7 Dec) Run All: export, test set **once**, zip, XAI figures. **P**
24b. ✅ (7 Dec) Readability: functions and classes moved to `dsc_utils.py` / `dsc_checks.py` / `dsc_model.py`, duplicates between the notebooks removed; results unchanged (checked on synthetic data). **C**
24c. ☐ Run All after 24b (flags as they are) → the export cell must print `same labels as the previous xlsx: True` → upload the new zip (now with the `.py` modules). **P**
25. ☐ Interpret the results. **T**
26. ☐ Modeling results and Conclusion. **R**

*8 Dec*
27. ☐ Only if time is left: DiCE (`dice-ml`) and surrogate tree. **C / P**
28. ☐ Q&A 14:00–16:00 (p114). **T**
29. ☐ Review the whole report (5-page limit, no `\todo` left). **T**
30. ☐ Full draft and appendices (coverage matrix, reproducibility). **R**

*9 Dec*
31. ☐ Restart the kernel, Run All → `same labels as the previous xlsx: True` (the xlsx file itself always differs: Excel stores the time it was written). **P**
32. ☐ Proofreading, final PDF. **T / R**
33. ☐ Final zip with the report PDF → **submit**. **P**

*10 Dec* – buffer only (deadline 23:59).

Emails *(proposed: not sent)*: question (1) is settled by our own rule (`col_config.py` git-ignored on GitHub, but in
the zip); question (2): the CV harness is justified in the report. Ask at the 8 Dec Q&A only if still needed.

### Progress log
**23 Nov** – Phase 0 implemented (column-type checks, rank target, 85/15 split, hybrid sklearn-compatible Preprocessor,
metrics + both decision rules, two-tier CV harness with the experiment log, Dummy / HGB / RF baselines), tested on
synthetic data only.

**26 Nov** – Export (section 10: template filled, row / label / read-back checks; model, fit set and decision rule in
CONFIG) and submission zip (section 11).

**1 Dec** – XAI methods decided (see [Explainable AI](#explainable-ai)). Phase 1 (planned 26–30 Nov) not started →
schedule compressed and a **short Phase 1** decided: tree profile, native NaN in HGB vs median + indicator, out-of-fold
target encoding, model comparison (course models + HGB, `explore` tier), classification vs regression on the rank.
Cut or reduced (listed in the course coverage matrix with the reason): ordinal Frank & Hall decomposition,
`IterativeImputer` / `KNNImputer`, full SVM, class-weight ablation, stacking, tabular foundation models (discussion
only). Implemented the same day (notebook section 9; export / zip moved to sections 10–11), tested on synthetic data:
ablations on HGB, one change each vs `p1_base` (tree profile, native NaN, out-of-fold target encoding with 5 folds,
WoE, mean-rank encoding, regression on the rank); model comparison: logistic regression, decision tree (+ HGB / RF from
section 8) on the full dev set; KNN, SVM-RBF and HGB on a stratified subsample of 15,000 dev rows; fold-by-fold
comparison with `compare_runs`.

**2 Dec** – Phase 1 ablations run on the real data (`explore` tier, 3 folds, compared fold by fold with `p1_base`;
qualitative summary only, numbers stay in the local log):
| Change | Result | Decision |
|---|---|---|
| Native NaN in HGB | better in 3/3 folds | kept → combinations |
| Out-of-fold target encoding (5 folds) | better in 3/3 folds | kept → combinations |
| WoE / mean-rank encoding | better in 3/3 folds (each) | compared in the combinations |
| Tree profile (no clip / scaling) | neutral (as expected for HGB) | kept in the combinations (simpler) |
| Regression on the rank | worse in 3/3 folds | **dropped**: classification stays |

Gains are small (about the size of their fold-to-fold spread) and 3 folds are weak evidence. **Phase 1b** (notebook
section 9, second cell): native NaN + out-of-fold encoding + tree profile, one per encoding (`p1c_ratio`, `p1c_woe`,
`p1c_meanrank`). `explore` result: all three better than `p1_base` in 3/3 folds; WoE highest, but the differences
between the encodings are within noise. **Decided 2026-12-02: confirm all three in `report` (5×3)**
(`COMBO_TIER = "report"`, `CONFIRM = None`; `p1_base` also runs in `report`, ≈ 2–5 h in total). `latest_run` reuses a
logged `p1_base` only if its row count and logged settings equal the current ones. The model comparison (logistic,
tree, KNN, SVM) was **not logged** – to re-run.

**3 Dec** – Roadmap reviewed against the requirements (checklist, plan and task list above). Nothing run since 2 Dec: the Phase 1b
`report` run, the safety-net upload and the report owners are still open.

**4 Dec** – Run All with the slow flags off → safety-net xlsx / zip with `hgb_default` (VS Code had saved an older notebook over the 3 Dec edits; sources restored 5 Dec from the commit).

**6 Dec** – Phase 1b in `report` (5×3): all three combinations better than `p1_base`, but every difference within noise (qualitative summary, numbers in the local log). **Decided 2026-12-06: winner `p1c_meanrank`** – tie broken by simplicity / explainability (1 column per high-cardinality variable on the ordinal scale, easier SHAP / PDP). New baseline and `export_model`. For the report: the Phase 1 changes are kept for methodological reasons (no in-sample target leakage, native NaN), not for a measurable gain.

**7 Dec** – Test-set cell (10b) and XAI cells (12) added; Run All on the real data: export with `p1c_meanrank` (fit on dev), test set evaluated once, XAI figures. Then the code was made easier to read, **without changing any result**: functions and classes moved from the notebooks to `dsc_utils.py` / `dsc_checks.py` / `dsc_model.py` (copied unchanged), ≈ 150 lines duplicated between the two notebooks removed (environment check, error summaries, data reading, figures), one helper for the experiment-log row, imports in one cell, setup helpers out of the run; `preprocessing.ipynb` from ≈ 1,500 to ≈ 680 lines of code. Checked on synthetic data against the previous version: identical predictions, test scores, permutation importance, SHAP values, Data Understanding tables and figure files, and identical CV results with every experiment flag on. New checks: the export compares the labels with the previous xlsx and prints a fingerprint; a repeated test evaluation checks that the scores are the same.

### Phase 0 – Foundation (week of 12–18 Nov)
**Status 2026-12-03: done**, except the first export on the real data and the safety-net upload (today). Out-of-fold
probability storage: **cut** (only needed for an ensemble / stacking, cut on 3 Dec). Still to add: a **test-set cell**
(fit on dev, test scored once with both rules, logged; the same fitted pipeline predicts the scoring file).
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
**Status 2026-12-03: short version done** (see the [Progress log](#progress-log), 1–2 Dec). Open: Phase 1b in `report`
(winner on 4 Dec) and the logged model comparison re-run. Cut: cumulative P(rank ≤ k) encoding, separate
`te_min_count`, tuning of the smoothing `m`, class-weight ablation, Frank & Hall, `IterativeImputer` / `KNNImputer`.
Tuning moved to 5–6 Dec (Phase 3). Regression on the rank tested and dropped.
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
**Status 2026-12-03: not started → `preprocessing/data_understanding.ipynb`** (decided 3 Dec; Claude writes it on 4 Dec,
the colleagues run it). Content, driven by the Data Understanding section of the report: size and variable-type table
(training and scoring), EPC label distribution (ordered A+..G), missing share per variable and missing rate per label
class (mechanism), distributions of the main variables, duplicates (exact rows, same features with a different label),
near-constant / duplicated / highly correlated columns, probable sentinel codes, train vs scoring drift (adversarial
validation AUC + PSI per variable). Outputs and figures stay local (`report/figures/`, git-ignored). The duplicates
verdict feeds Data Preparation (drop / keep / `GroupKFold`); sentinel codes → NaN only if it is a one-line change.
**Cut:** Isolation Forest, cyclical sin/cos and the weekday / weekend test.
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
**Status 2026-12-03: not started → slim version 5–6 Dec** on the Phase 1b winner: grouped permutation importance, SHAP
and PDP / ICE as improvement tools; **2–4 domain features** from the team's spec sheet (+ missing count per row), each
tested in `explore`; drop candidates tested as one run. Short tuning *(proposed)*: `RandomizedSearchCV` on HGB,
`explore` tier, ≈ 20 candidates, overnight 5→6 Dec. The XAI cells are reused for the final figures (Phase 4).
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
- Hyperparameter tuning of the final model(s). Prefer size-independent settings (fractions, early stopping):
  tuned in CV on folds of the dev set, the final model is fitted on the whole dev set (not on 100%, decided 3 Dec).

### Phase 4 – Freeze and submit (3–10 Dec)
**Status 2026-12-03: slim version 6–9 Dec** (see the [plan](#plan-310-dec)): freeze 6 Dec, final `report` runs
overnight 6→7 Dec, test once + export + final XAI figures 7 Dec, submission 9 Dec. Changes decided 3 Dec: no ensemble /
stacking, final fit on the dev set only, DiCE and surrogate tree only if time is left, tabular foundation models only
discussed in the report.
- **Cut 2026-12-03** (coverage matrix: "considered, not done – time; the gain from Phase 1 combinations was already
  within noise"). Ensemble (course slide 8) *(proposed)*: average of the probabilities of diverse models (e.g. HGB + random forest
  + logistic, each with its own preprocessing profile), then the decision rule; or stacking with a logistic
  meta-model on out-of-fold probabilities (it also calibrates them, which the window rule needs). Screened first on
  the stored out-of-fold probabilities; `StackingClassifier` inside the harness (≈ 6× the cost per base model)
  only for the finalists. One line in the ablation table.
- Final ablation table (baseline → + each step), computed **with the final tuned hyperparameters fixed**
  (the models in earlier ablations are under-tuned, handbook 4.3.1). *(Proposed 2026-12-03, for lack of compute time)*:
  **cumulative** table in the `report` tier from logged runs: `p1_base` → Phase 1b winner → + domain features → + tuning
  (only the last two are new runs); the one-factor `explore` results of Phase 1 go to Appendix B. Rows with default
  hyperparameters are stated as a limitation.
- Model chosen by CV; test set evaluated once. (Handbook 4.3.2 picks the model with the best test score – not
  followed: the test set would become a validation set and its score optimistic.)
- Final fit: **decided 2026-12-03 – dev set only** (`export_fit_on = "dev"`), so the test score belongs to the submitted
  model. The refit on 100% of the labelled data (course slide 11) is named in the report as a possible gain. Either way
  the scoring file is only transformed (no concatenation of training and scoring frames as in handbook 4.3.2).
- Explainability for the report (**required**, decided 2026-11-26, see [Explainable AI](#explainable-ai)) on the final
  model: grouped permutation importance, SHAP beeswarm (expected rank + 1–2 classes) and 1–2 waterfalls, PDP / ICE for
  the top variables, DiCE counterfactuals (one notch better, actionable variables only), confusion matrix by notch
  distance; limitations (correlated variables, not causal) stated in the report. **Since 2026-12-03:** DiCE only if
  time is left on 8 Dec (`dice-ml` is a new package); without it, the counterfactual idea becomes a discussion point in
  the Conclusion (recourse for home owners), using the `actionable` list.
- Surrogate tree *(proposed; since 2026-12-03 only if time is left, 8 Dec)*: shallow decision tree fitted on the final model's predictions, visualised, with its
  fidelity (agreement with the model) reported – a course technique (intrinsic, global), readable for non-programmers.
- Optional: interpretable linear profile (WoE / ordinal logistic) as comparison or ensemble member. *(Since 3 Dec:
  the logistic regression row of the model comparison plays this role.)*
- Tabular foundation models (03 Dec session): **decided 2026-12-03 – report only** (no local test). Only a version that
  runs **locally** would be allowed – cloud clients send the data to an external server, which the NDA forbids
  (handbook 4.2) – and training-size limits mean subsampling.
- **Course coverage matrix** (appendix): every technique from the course slides → considered / tested
  (Δ 1-notch accuracy in CV) / used or rejected, with the reason. Rows from 19 Nov: RandomizedSearchCV, for loop over
  preprocessing, ensemble / stacking, tree visualisation, feature importance (impurity vs permutation),
  SHAP / counterfactuals, retraining on all labelled data; from 26 Nov: LIME (rejected: unstable), SHAP beeswarm /
  waterfall, PDP / ICE, counterfactuals (DiCE), intrinsic models (logistic coefficients, small tree); from 03 Dec:
  tabular foundation models.
- Pipeline freeze 6 Dec; predictions xlsx from Run All; zip submitted by 9 Dec (one day buffer).
- Reproducibility check (9 Dec): restart the kernel, Run All with every slow flag off, the export cell compares the
  labels with the previous xlsx (`same labels as the previous xlsx: True`) and prints a fingerprint of them (the file
  itself differs per run: Excel stores the write time); the zip holds both notebooks, the `dsc_*.py` modules, `col_config.py`,
  `requirements.txt`, README, predictions and report.

### Open decisions (to ask before implementing)
Decided 2026-11-23 (see [Cross-validation and decision rule](#cross-validation-and-decision-rule)): CV scheme,
data used for CV (85/15), baseline models, window rule vs argmax, preprocessor structure, code location.

Decided 2026-11-26: XAI methods, timing and explained output (see [Explainable AI](#explainable-ai)).
Decided 2026-12-02: **classification** (regression on the rank worse in every fold; ordinal decomposition cut).
Decided 2026-12-07: **no tuning, no domain features** (Phase 1 gains already within noise, no spec sheet, time) – named in the report as limitations / next steps; XAI only for the final figures, on the **test rows** with the submitted model (nothing feeds back); freeze = `p1c_meanrank` with default HGB hyperparameters; code in **three `.py` modules** next to the notebooks (replaces "notebook only", see General setup).
Decided 2026-12-06: high-card encoding **mean rank** (`p1c_meanrank` = native NaN + out-of-fold mean-rank encoding + tree profile) – see the Progress log.
Decided 2026-12-03 (see [Roadmap](#roadmap)): scope "report first, slim code" → ensemble **none**, out-of-fold
probabilities **not stored**, tabular foundation models **report only**, surrogate tree and DiCE **only if time is
left**; final fit **dev only**; Data Understanding code in a **separate notebook**.

Still open:
- Report section owners and page budget – team, 3 Dec (proposal in [Report](#report)).
- Duplicates handling (drop / keep / `GroupKFold`) – after `data_understanding.ipynb`, 4–5 Dec.

### Course calendar to use
Corrected 2026-11-19 from the timeline in the "Modelling and Evaluation (2)" slides.
- 19 Nov – Modelling + evaluation (2): RandomizedSearchCV, for loop over preprocessing, ensembles, model
  understanding (added to the phases above).
- 26 Nov – Explainable AI methods: done, methods chosen (see [Explainable AI](#explainable-ai)). Two questions were
  planned for an email: (1) whether variable names may be in code on a private GitHub repo (`col_config.py` is
  git-ignored for now), (2) whether a CV harness with 1-notch accuracy is accepted as validation. *(Proposed 3 Dec: not
  sent – see the note under the Task list.)*
- 03 Dec – Tabular foundation models: report only (decided 3 Dec; local-only rule, Phase 4).
- 08 Dec (Tue 14:00–16:00, room p114) – optional Q&A, last chance for DSC questions. Too late for design
  questions: freeze ~6 Dec, submission 9 Dec.
- 10 Dec 23:59 – submission deadline.

## Backlog mapping
The 8 original backlog ideas are all scheduled above: 1 → Phase 4 (and the harness in Phase 0),
2 → Phases 0–1, 3 → Phase 1, 4–5 → Phase 2, 6–7 → Phase 3, 8 → Phase 1.
Status 2026-12-03: 2 (target as rank, window rule) and 3 (out-of-fold encoding) done; 1 → cumulative ablation table
(7 Dec); 4–5 → `data_understanding.ipynb` (4 Dec); 6–7 → slim Phase 3 (5–6 Dec); 8 (class weights) cut.
