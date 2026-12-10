# DSC 2026–2027 – Design log

Every design decision with its date, the plans and the progress log (until 10 Dec: this file was the README).
Kept in the repository only, not in the submission zip; `README.md` has the short version (how to run, final model).
Later changes to the code (flag names, removed options) are in the git history, not in the sections below.

## General setup
| Topic | Decision |
|---|---|
| Environment | Local Jupyter notebook in VS Code, conda env **`dsc`** (Python 3.12.1) with the exact versions in `requirements.txt` – see [Reproducibility](#reproducibility) |
| Protected data files | The data files are password-protected Excel files. They are decrypted **in memory only** (msoffcrypto-tool); the password is asked with `getpass` and never stored in the notebook |
| Loading cache | Protected files: **no disk cache** (would be an unprotected copy on OneDrive); kept in memory for the kernel session. Unprotected files: `<file>.<sheet>.cache.pkl` next to the source, rebuilt when the source changes (`use_cache` in CONFIG) |
| Project layout | `data/` (Excel files, git-ignored) · `preprocessing/` (`preprocessing.ipynb`, `data_understanding.ipynb` (from 7 Dec), `dsc_utils.py`, `dsc_checks.py`, `dsc_model.py` (from 7 Dec), `col_config.py`, `col_config.example.py`) · `report/` · `requirements.txt` · `README.md` |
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
| "Use of AI" section is mandatory | Keep a log of how AI was used (workflow: the AI writes generic code without the data; the team runs it locally) |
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
| Page budget per section | *(Proposed)*: Business Understanding 0.5 · Data Understanding 1 · Data Preparation 1 · Modeling and Evaluation 2 (models, ablation table, XAI) · Conclusion 0.5 = 5 pages. Checked when compiled on 8 Dec |
| Section owners | **Decided 2026-12-07:** programmer + Claude draft every section; the colleagues write the paragraphs with data (insights, interpretation, business recommendations, concerns) and review the whole report (see [Roadmap](#roadmap)) |
| Data in the report | **Decided 2026-12-07:** numbers from tables generated into `report/figures/tables/`; data paragraphs in `report/private/` (both git-ignored), pulled in with `\InputIfFileExists`. Claude never reads them, nor the compiled PDF or the LaTeX log |
| Placeholders | `\todo{...}` (red; hide with `\showtodosfalse`) and `\figplaceholder{...}` |
| Confidentiality | Tracked `.tex` files contain no variable names or data values; `report/figures/` and the compiled PDF are git-ignored |
| Local build | `pdflatex` → `bibtex` → `pdflatex` ×2 (MiKTeX; `latexmk` needs Perl, which is not installed) |

## Roadmap
Reviewed 2026-12-07 after the freeze, against the course requirements (`tutorials/PROJECT_INFO.txt`, summarised in
[Challenge facts](#challenge-facts-that-drive-the-design)). **The code is done; what remains is the report and the final
submission.** The **requirements checklist** and the **plan for 7–10 Dec** take precedence; the phase sections further
down are the design record (what was planned and why, original dates), each with a status line. Earlier schedules
(23 Nov, 1 Dec, 3 Dec with tasks 1–33) are in the git history of this file.
Items marked *(proposed)* are recommendations, not decisions.

**Decided 2026-12-03:**
| Topic | Decision |
|---|---|
| Scope of the last week | **Report first, slim code.** Must: Data Understanding code, duplicates check, XAI (grouped permutation importance + SHAP + PDP / ICE), ablation table, test set once. Cut: ensemble / stacking (and with it the out-of-fold probability storage), Isolation Forest, cyclical sin/cos, a local tabular foundation model test. DiCE counterfactuals and the surrogate tree only if time is left (8 Dec). *(2–4 domain features and short tuning: cut on 7 Dec, see below)* |
| Final fit for the scoring file | **Dev only (85%)**, `export_fit_on = "dev"` (already the default): the submitted model is exactly the one scored on the test set. The refit on 100% (course slide 11) is not used; the report names it as a possible gain |
| Data Understanding code | **Separate notebook** `preprocessing/data_understanding.ipynb` with its own loading cell: the colleagues run it in parallel without touching the main notebook. Added to the submission zip |

**Decided 2026-12-07:**
| Topic | Decision |
|---|---|
| Freeze | `p1c_meanrank` with default HGB hyperparameters. **No tuning, no domain features** (Phase 1 gains already within noise, no spec sheet, time): named in the report as limitations / next steps. XAI only for the final figures, on the test rows with the submitted model (nothing feeds back) |
| Duplicates | **Report only.** The count from `data_understanding.ipynb` and its likely effect (optimistic CV if the same property is in several folds) go into Data Preparation as a limitation / next step (`GroupKFold`). Pipeline and test result unchanged: the test set stays evaluated once |
| Report workflow | **Claude drafts, data comes in through git-ignored files.** Claude writes all method text without data in the tracked `report/sections/*.tex`. Numbers come from LaTeX tables that a new notebook cell writes to `report/figures/tables/` (git-ignored). Every paragraph that needs data (variable names, values, interpretation) is a slot `\InputIfFileExists{private/<file>}{}{\todo{...}}` filled by the team in `report/private/` (git-ignored). **Claude never reads `report/private/`, `report/figures/`, the compiled PDF or the LaTeX log** |
| Section owners | **Programmer + Claude draft every section.** The colleagues read the Data Understanding and XAI figures, write the paragraphs with data (insights, interpretation, business recommendations, concerns) and review the whole report. Page budget *(proposed)*: Business Understanding 0.5 · Data Understanding 1 · Data Preparation 1 · Modeling and Evaluation 2 · Conclusion 0.5 |

### Requirements checklist (status 2026-12-07)
| Requirement (`PROJECT_INFO.txt`) | Status | Still to do |
|---|---|---|
| One zip `DSC_ML4B_GroupXX_Name1_Name2_Name3.zip`, uploaded by one student | Built on the real data and **uploaded to Blackboard** (7 Dec, after the refactor) | Final zip with the final report PDF, 9 Dec |
| Code reproduces the predictions (Run All, fixed seeds) | Run All after the refactor: `same labels as the previous xlsx: True` (7 Dec). Submission check 7 Dec (Progress log): two blockers for Run All in the unzipped submission fixed; on synthetic data the examiner's rerun gives exactly the submitted predictions | 9 Dec: restart the kernel, Run All once more after the last code change (report-tables cell) |
| Predictions xlsx: all 76,906 rows, labels A+..G, template format | Done: `p1c_meanrank`, fit on dev, checks pass | – |
| Report: max 5 pages, CRISP-DM sections | Skeleton only: every section still has `\todo` | **The only real gap** (4/5 of the grade): drafts 7 Dec, data paragraphs 8 Dec, final 9 Dec |
| – Business Understanding | Not written | Claude drafts 7 Dec (needs no data) |
| – Data Understanding: size, feature types, missing values, distributions, insights | Code done and run; figures in `report/figures/data_understanding/` | Claude: structure + figure slots (7 Dec); team: insight paragraphs (8 Dec) |
| – Data Preparation: missing values, outliers, duplicates, feature engineering, encoding – key choices justified | Implemented and measured (Phase 1 ablations); duplicates checked (report only); feature engineering = date parts | Claude drafts 7 Dec; team: duplicates count sentence (8 Dec) |
| – Modeling and Evaluation: models, method, metrics | Model comparison **logged** (7 Dec), Phase 1b in `report` (6 Dec), test set evaluated once (7 Dec) | Report-tables cell (Claude, 7 Dec) → run (8 Dec); method text (Claude, 7 Dec) |
| – Explainable AI | **Done 7 Dec**: grouped permutation importance, SHAP beeswarm + 2 waterfalls, PDP / ICE, confusion matrix on the test set, rows off by ≥ 2 notches | Team reads the figures (8 Dec); Claude: methods + caveats text (7 Dec) |
| – Iterative improvement process | Phase 1 one-factor ablations (`explore`, 2 Dec) and Phase 1b (`report`, 6 Dec), all logged | Ablation table from the logged runs (no new runs: old task 22 not needed) |
| – Conclusion: insights, business recommendations, concerns | Not written | Claude: structure (7 Dec); team: content (8 Dec) |
| – Use of AI (mandatory) | Skeleton | Claude drafts 7 Dec from the README decisions and the git history |
| Peer review adjusts individual grades | Roles decided 7 Dec (see above) | Short who-did-what list, 9 Dec |
| Deadline 10 Dec 23:59, unlimited attempts | Zip uploaded 7 Dec | Final upload 9 Dec; 10 Dec buffer |

### Plan 7–10 Dec
*(decided 2026-12-07, replaces the plan of 3 Dec)*. No CV runs left: the report-tables cell only reads the logs (seconds).
| Day | Code (programmer + Claude) | Team (colleagues) | Report |
|---|---|---|---|
| **Mon 7 Dec** (afternoon) | ~~Roadmap~~ (done). Claude: `report/private/` + slots, report-tables cell (section 13, tested on a synthetic log) | Start reading the Data Understanding figures | Claude drafts: Business Understanding, Data Preparation, Modeling and Evaluation (method), Use of AI, Appendices A and C; Data Understanding and Conclusion as structure |
| **Tue 8 Dec** | Run section 13 → tables; compile; page count | Data paragraphs in `report/private/`; Q&A 14:00–16:00 (p114) only if a question is left | Cut to 5 pages; surrogate tree / DiCE only if time is left *(proposed: skip)* |
| **Wed 9 Dec** | Restart the kernel, Run All → same labels; save the notebook; zip with the final PDF → **upload**; commit + push | Whole-report review, who-did-what list | Final PDF (no `\todo`, `\showtodosfalse`) |
| Thu 10 Dec | Buffer only (deadline 23:59) | | |

**Task list (2026-12-07)** – ✅ done · ☐ to do. Who: **C** = Claude, **P** = programmer (local runs), **T** = colleagues.
Tasks 1–33 of 3 Dec, in short: done – commit, `run_phase1b`, safety-net and 7 Dec uploads, Phase 1b (winner
`p1c_meanrank`), model comparison logged, `data_understanding.ipynb` (written and run), test-set cell (10b), XAI cells
(12), freeze, Run All after the refactor; cut 7 Dec – XAI as an improvement tool, domain features, drop candidates,
tuning; not needed – the overnight ablation runs (the table comes from logged runs). Everything still open is below.

*7 Dec (afternoon / evening)*
1. ✅ Roadmap updated; decisions of 7 Dec recorded. **C**
2. ☐ `report/private/` in `.gitignore`; in each section one `\InputIfFileExists{private/<section>_<topic>}{}{\todo{...}}`
   slot per data paragraph, with a one-line brief of what to write in the `\todo`. **C**
3. ☐ Notebook section 13 "Report tables" (flag `run_report_tables`; reads `experiments.csv` / `folds.csv` and the logged
   test result, no CV): LaTeX tables in `report/figures/tables/` – model comparison (mean ± std of 1-notch accuracy,
   exact accuracy, MAE on rank; tier and the 15,000-row subsample noted), cumulative ablation (`p1_base` →
   `p1c_meanrank` in `report`, + the held-out test row), Phase 1 one-factor ablations (`explore`, Appendix B), window
   rule vs argmax. Tested on a synthetic log. **C**
4. ☐ Drafts without data: Business Understanding; Data Preparation; Modeling and Evaluation (protocol, decision rule,
   models, iterative process, XAI methods and caveats, limitations: no tuning, no domain features, duplicates); Use of
   AI; Appendix A (course coverage matrix) and C (reproducibility). Data Understanding and Conclusion as structure with
   slots. Figures included by file name (`report/figures/...`). **C**
5. ☐ Read the drafts; correct anything that does not match what was done or decided. **P**
6. ☐ Start reading the Data Understanding figures. **T**

*8 Dec*
7. ☐ Run section 13 → tables; compile (`pdflatex` → `bibtex` → `pdflatex` ×2). **P**
8. ☐ Data paragraphs in `report/private/`: data insights (size, types, missing values, distributions, drift), duplicates
   count, which classes are confused, XAI reading (top drivers, PDP shapes, permutation vs SHAP rankings compared),
   business recommendations, concerns (proxies for protected attributes; correlation is not cause). **T**
9. ☐ Q&A 14:00–16:00 (p114), only if a question is left. **T**
10. ☐ Counted part ≤ 5 pages: cuts in the method text by Claude, in the data paragraphs by the team. **P / C / T**
11. ☐ Only if time is left *(proposed: skip)*: surrogate tree, DiCE. **C / P**

*9 Dec*
12. ☐ Whole-report review: no `\todo` left, `\showtodosfalse`, figures readable → final PDF. **T / P**
13. ☐ Final PDF first (`report/main.pdf`). Then restart the kernel (the `dsc_utils.py` fix of 7 Dec needs it), Run
    All (flags as they are: test re-check + XAI on) → `same labels as the previous xlsx: True` and `same scores as the
    first test evaluation: True` → **save the notebook** → run the **zip cell (11) again**, so the zip holds the
    notebook with these outputs → open the zip: `code/`, `requirements.txt`, `README.md`, `predictions/`, `report/`,
    `logs/` → **upload**. **P**
14. ☐ Who-did-what list for the peer review. **T**
15. ☐ Commit + push (tracked files only). **C / P**

*10 Dec* – buffer only (deadline 23:59).

Emails: not sent (question 1 settled by our own rule – `col_config.py` git-ignored on GitHub, but in the zip;
question 2 – the CV harness is justified in the report). Ask at the 8 Dec Q&A only if still needed.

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

**7 Dec** – Test-set cell (10b) and XAI cells (12) added; Run All on the real data: export with `p1c_meanrank` (fit on dev), test set evaluated once, XAI figures. Then the code was made easier to read, **without changing any result**: functions and classes moved from the notebooks to `dsc_utils.py` / `dsc_checks.py` / `dsc_model.py` (copied unchanged), ≈ 150 lines duplicated between the two notebooks removed (environment check, error summaries, data reading, figures), one helper for the experiment-log row, imports in one cell, setup helpers out of the run; `preprocessing.ipynb` from ≈ 1,500 to ≈ 680 lines of code. Checked on synthetic data against the previous version: identical predictions, test scores, permutation importance, SHAP values, Data Understanding tables and figure files, and identical CV results with every experiment flag on. New checks: the export compares the labels with the previous xlsx and prints a fingerprint; a repeated test evaluation checks that the scores are the same. Run All on the real data after the refactor: `same labels as the previous xlsx: True`, zip **uploaded to Blackboard**; model comparison re-run and **logged**. Roadmap reviewed: code done, the report is the only gap. **Decided 2026-12-07:** duplicates in the report only; report workflow (Claude drafts without data, tables generated, data paragraphs in git-ignored `report/private/`); section owners (programmer + Claude draft, colleagues write the data paragraphs and review) – see the [Roadmap](#roadmap). Report work then put **on hold** (user, 7 Dec); `report/REPORT_GUIDE.md` written for the report writers (code, runs, how to read the results).

**7 Dec – submission check of the code** (synthetic project with the repository layout, fresh process per run = clean kernel; then the zip unpacked into an empty folder + `data/`, as an examiner would run it). Found and fixed, **no effect on the predictions**: (1) outside a git repository – the unzipped submission – the first cell stopped with "nbstripout git filter NOT active", and `requirements.txt` was looked up only at `../` → `check_environment` (`dsc_utils.py`) now skips the git-filter check outside a repository (still enforced inside it) and also looks next to the notebook; (2) in the unzipped folder Run All stopped at the zip cell (it looked for `requirements.txt` / `README.md` at the top while the zip had them in `code/`), so section 12 (XAI) never ran → the zip now has the repository layout (`requirements.txt`, `README.md` at the top). **Decided 2026-12-07:** the experiment log goes in the zip (`logs/experiments.csv`, `logs/folds.csv`: evidence for the report's CV tables, no column names). Result after the fixes: both notebooks run end to end in both layouts; two clean runs give the same labels (same fingerprint) and the same test scores; the examiner's rerun from the unzipped folder gives **exactly the submitted predictions**; xlsx: 76,906 rows, template columns and ID order kept, labels A+..G only. Not checkable without the real files (to do by hand): the sheet name and header of the output xlsx vs the real template; `group_tag` in `col_config.py`.

### Phase 0 – Foundation (week of 12–18 Nov)
**Status 2026-12-07: done** (export on the real data and uploads 4 and 7 Dec; test-set cell 10b added 7 Dec). Out-of-fold
probability storage: **cut** (only needed for an ensemble / stacking, cut on 3 Dec).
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
**Status 2026-12-07: done** (see the [Progress log](#progress-log), 1–7 Dec): Phase 1b in `report` (winner
`p1c_meanrank`, 6 Dec), model comparison logged (7 Dec). Cut: cumulative P(rank ≤ k) encoding, separate
`te_min_count`, tuning of the smoothing `m`, class-weight ablation, Frank & Hall, `IterativeImputer` / `KNNImputer`,
hyperparameter tuning (7 Dec). Regression on the rank tested and dropped.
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
**Status 2026-12-07: done → `preprocessing/data_understanding.ipynb`** (written and run 7 Dec; figures in
`report/figures/data_understanding/`). Duplicates: **report only** (decided 7 Dec, after the freeze). Original plan: Content, driven by the Data Understanding section of the report: size and variable-type table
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
**Status 2026-12-07: cut** (no domain features, no tuning, no drop candidates; XAI only for the final figures, Phase 4) –
named in the report as limitations / next steps. Plan of 3 Dec, for the record: slim version 5–6 Dec on the Phase 1b winner: grouped permutation importance, SHAP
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
**Status 2026-12-07: code done** – freeze `p1c_meanrank` (default HGB hyperparameters), test set evaluated once, export
fit on dev, final XAI figures, zip uploaded. The ablation table comes from logged runs (`p1_base` → `p1c_meanrank`,
`report` tier; no tuning / domain-feature rows). Left: report tables cell, report, final submission 9 Dec (see the
[plan](#plan-710-dec)). Plan of 3 Dec, for the record: freeze 6 Dec, final `report` runs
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
  itself differs per run: Excel stores the write time); the zip (repository layout since 7 Dec) holds `code/` (both notebooks, the `dsc_*.py` modules,
  `col_config.py`), `requirements.txt`, README, `predictions/`, `report/` and `logs/` (experiment log). Save the
  notebook after Run All, then run the zip cell again.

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

Decided 2026-12-07 (see [Roadmap](#roadmap)): duplicates **report only**; report workflow (Claude drafts without data,
tables generated, data paragraphs in git-ignored `report/private/`); section owners (programmer + Claude draft,
colleagues write the data paragraphs and review).

Still open:
- Page budget per section – *(proposed)* in [Report](#report), checked when compiled on 8 Dec.
- Surrogate tree / DiCE – only if time is left on 8 Dec *(proposed: skip)*.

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
Status 2026-12-07: 2 (target as rank, window rule), 3 (out-of-fold encoding), 4–5 (`data_understanding.ipynb`;
duplicates report only) and 7 (grouped permutation importance, final figures) done; 1 → ablation table from logged runs
(report-tables cell, 7–8 Dec); 6 (domain features) and 8 (class weights) cut.
