"""Consistency checks on the experiment log before its numbers go into the report.

Reads outputs/experiments.csv, outputs/folds.csv and outputs/data_understanding/00_summary.csv and checks
the relations that must hold whatever the numbers are (REPORT_GUIDE.md 5.4):

    python preprocessing/check_results.py                 # statuses + numbers
    python preprocessing/check_results.py --status-only   # statuses only, no numbers

The output with numbers is confidential (results on the Crelan data): run it yourself and never paste it into
an AI tool. Status per check: FAIL = the log or the code is wrong; WARN = look at it before writing the number in
the report; PASS = as expected; INFO = context only; SKIP = run not found in the log.
Exit code 1 if any check FAILs.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["one_notch_window", "exact_window", "mae_window", "one_notch_argmax", "exact_argmax", "mae_argmax"]
PRIMARY = "one_notch_window"
FINAL = "p1c_meanrank"                                  # CONFIG["export_model"]
TEST_NAME = f"{FINAL}_test"
FULL_BLOCK = ["dummy_prior", "logreg", "tree", "rf_default", "hgb_default"]   # explore tier, full dev
SUB_BLOCK = ["hgb_sub", "knn_sub", "svm_rbf_sub"]                             # explore tier, 15,000 rows
ENCODINGS = ["p1c_ratio", "p1c_woe", "p1c_meanrank"]                          # report tier, vs p1_base
# Recorded outcome of the one-factor ablations vs p1_base (explore tier, 3 folds; DESIGN_LOG.md, REPORT_GUIDE 4.2)
EXPECTED_ABLATIONS = {"p1_native_nan": "better", "p1_oof_te": "better", "p1_woe": "better",
                      "p1_meanrank": "better", "p1_tree_profile": "neutral", "p1_regression": "worse"}
TOL = 0.002          # 0.2 percentage points: tolerance for "should be at least as good" checks
# Rough plausibility ranges: our own assumptions, not taken from a source (INFO only, never an error)
TYPICAL = {"dummy 1-notch": (0.40, 0.55), "model 1-notch": (0.75, 0.90),
           "model exact": (0.40, 0.60), "model MAE": (0.6, 1.0)}


class Report:
    def __init__(self, status_only):
        self.status_only = status_only
        self.counts = {}

    def section(self, title):
        print(f"\n== {title}")

    def add(self, status, msg, detail=""):
        self.counts[status] = self.counts.get(status, 0) + 1
        print(f"  [{status}] {msg}" + (f": {detail}" if detail and not self.status_only else ""))

    def flag(self, ok, msg, offenders, bad="FAIL"):
        """PASS (no detail) when ok, otherwise `bad` with the list of offenders."""
        self.add("PASS" if ok else bad, msg, "" if ok else offenders)

    def table(self, df):
        if not self.status_only and len(df):
            print("\n".join("      " + line for line in df.to_string().splitlines()))


def pct(x):
    return f"{100 * x:.2f}%"


def pp(x):
    return f"{100 * x:+.2f} pp"


def last_run(e, name, tier):
    rows = e[(e["name"] == name) & (e["cv_tier"] == tier)]
    return None if rows.empty else rows.iloc[-1]


def fold_scores(f, run, metric=PRIMARY):
    return f[f["run_id"] == run["run_id"]].set_index(["repeat", "fold"])[metric].sort_index()


def paired(f, base, other, metric=PRIMARY):
    """Fold-by-fold delta other - base on the same folds."""
    return (fold_scores(f, other, metric) - fold_scores(f, base, metric)).dropna()


def describe_delta(d):
    n = len(d)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(n)) if n > 1 and d.std(ddof=1) > 0 else np.inf * np.sign(d.mean())
    text = (f"mean delta {pp(d.mean())}, std of delta {100 * d.std(ddof=1):.2f} pp, "
            f"better in {(d > 0).sum()} of {n} folds, worse in {(d < 0).sum()}")
    return t, text


def expected_folds(cv):
    m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", str(cv))
    return int(m.group(1)) * int(m.group(2)) if m else None


def is_true(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1"])


# ---------------------------------------------------------------- checks
def check_integrity(e, f, rep):
    rep.section("0. Log integrity")
    need = ["run_id", "name", "cv_tier", "cv", "n_rows"] + [f"{m}_mean" for m in METRICS]
    missing = [c for c in need if c not in e.columns]
    if missing or not {"run_id", "repeat", "fold", PRIMARY} <= set(f.columns):
        rep.add("FAIL", "experiments.csv / folds.csv lack expected columns", ", ".join(missing))
        return False
    rep.add("PASS", "expected columns present")

    bad = 0
    for m in METRICS:
        v = e[f"{m}_mean"].dropna()
        lo, hi = (0, 7) if m.startswith("mae") else (0, 1)
        bad += int(((v < lo) | (v > hi)).sum())
    rep.flag(bad == 0, "all scores inside their valid range", f"{bad} out of range")

    # Rows the report uses: the last run of each (name, tier). Older runs (earlier code) are not checked.
    key = FULL_BLOCK + SUB_BLOCK + ["p1_base"] + ENCODINGS + list(EXPECTED_ABLATIONS)
    cv_runs = (e[e["name"].isin(key) & e["cv_tier"].isin(["explore", "report"])]
               .groupby(["name", "cv_tier"], sort=False).tail(1))
    counts = f.groupby("run_id").size()
    wrong_n, wrong_mean = [], []
    for _, r in cv_runs.iterrows():
        n_exp, n_got = expected_folds(r["cv"]), int(counts.get(r["run_id"], 0))
        if n_exp is not None and n_exp != n_got:
            wrong_n.append(f"{r['name']} ({n_got}/{n_exp})")
        fr = f[f["run_id"] == r["run_id"]]
        if len(fr) and not all(np.isclose(fr[m].mean(), r[f"{m}_mean"], atol=1e-9)
                               for m in METRICS if m in fr.columns and pd.notna(r[f"{m}_mean"])):
            wrong_mean.append(r["name"])
    rep.flag(not wrong_n, "every CV run has its folds in folds.csv", "; ".join(wrong_n))
    rep.flag(not wrong_mean, "fold scores average to the logged means", ", ".join(wrong_mean))

    absent = [n for n in key + [TEST_NAME] if n not in set(e["name"])]
    rep.flag(not absent, "all runs used in the report are in the log", "missing: " + ", ".join(absent), "INFO")

    t = first_test(e)
    used = pd.concat([cv_runs, t.to_frame().T]) if t is not None else cv_runs
    if "git_dirty" in e.columns:
        dirty = sorted(set(used[is_true(used["git_dirty"])]["name"]))
        rep.flag(not dirty, "report runs made from committed code (git_dirty False)",
                 "dirty: " + ", ".join(dirty), "WARN")

    n_dev = cv_runs[~cv_runs["name"].isin(SUB_BLOCK)]["n_rows"].unique()
    rep.add("PASS" if len(n_dev) == 1 else "WARN", "all full-dev runs use the same number of rows",
            f"n_rows values: {sorted(int(x) for x in n_dev)}")
    if len(n_dev) == 1 and t is not None:
        share = t["n_rows"] / (t["n_rows"] + n_dev[0])
        rep.add("PASS" if abs(share - 0.15) < 0.005 else "WARN", "test set is 15% of the labelled rows",
                f"{int(t['n_rows'])} test rows = {pct(share)}")
    return True


def check_ordering(e, rep):
    rep.section("1. Model comparison (explore tier): dummy < logistic / tree < RF <= HGB")
    runs = {n: last_run(e, n, "explore") for n in FULL_BLOCK}
    if any(r is None for r in runs.values()):
        rep.add("SKIP", "model comparison runs missing", ", ".join(n for n, r in runs.items() if r is None))
        return
    s = pd.Series({n: r[f"{PRIMARY}_mean"] for n, r in runs.items()})
    rep.table(pd.DataFrame({n: {"1-notch": pct(r[f"{PRIMARY}_mean"]), "+/- std": pct(r[f"{PRIMARY}_std"]),
                                "exact": pct(r["exact_window_mean"]), "MAE": f"{r['mae_window_mean']:.3f}"}
                            for n, r in runs.items()}).T)
    others = s.drop("dummy_prior")
    rep.flag((others > s["dummy_prior"] + TOL).all(), "every model beats the dummy",
             "not beating it: " + ", ".join(others[others <= s["dummy_prior"] + TOL].index))
    gain = s["hgb_default"] - s["dummy_prior"]
    rep.add("PASS" if gain >= 0.05 else "WARN", "HGB clearly above the dummy (>= 5 pp)", pp(gain))
    worse = [n for n in ["logreg", "tree"] if s[n] > s["hgb_default"] + TOL]
    rep.flag(not worse, "logistic regression and tree below HGB", "above HGB: " + ", ".join(worse), "WARN")
    d = s["rf_default"] - s["hgb_default"]
    rep.add("PASS" if d <= TOL else "WARN", "random forest not above HGB",
            f"RF - HGB = {pp(d)} (not an error: the report must then say why HGB was kept, e.g. native NaN, speed)")

    sub = {n: last_run(e, n, "explore") for n in SUB_BLOCK}
    if all(r is not None for r in sub.values()):
        rows = {int(r["n_rows"]) for r in sub.values()}
        full_rows = int(runs["hgb_default"]["n_rows"])
        ok = len(rows) == 1 and full_rows not in rows
        rep.add("PASS" if ok else "WARN", "KNN / SVM block uses its own subsample (compare only inside it)",
                f"n_rows {sorted(rows)} vs full dev {full_rows}")
        rep.table(pd.DataFrame({n: {"1-notch": pct(r[f"{PRIMARY}_mean"]), "+/- std": pct(r[f"{PRIMARY}_std"]),
                                    "exact": pct(r["exact_window_mean"]), "MAE": f"{r['mae_window_mean']:.3f}"}
                                for n, r in sub.items()}).T)
    else:
        rep.add("SKIP", "subsample block (hgb_sub, knn_sub, svm_rbf_sub) not complete")


def check_rules(e, rep):
    rep.section("2. Window rule vs argmax: window >= argmax on 1-notch, argmax >= window on exact")
    ok = e.dropna(subset=["one_notch_window_mean", "one_notch_argmax_mean", "exact_window_mean", "exact_argmax_mean"])
    lose1 = ok[ok["one_notch_window_mean"] < ok["one_notch_argmax_mean"] - TOL]
    lose2 = ok[ok["exact_argmax_mean"] < ok["exact_window_mean"] - TOL]
    rep.flag(lose1.empty, f"window rule at least as good on 1-notch ({len(ok)} runs)",
             "worse in: " + ", ".join(sorted(set(lose1["name"]))) + " (window maximises 1-notch only if the "
             "probabilities are well calibrated)", "WARN")
    rep.flag(lose2.empty, "argmax at least as good on exact accuracy",
             "worse in: " + ", ".join(sorted(set(lose2["name"]))), "WARN")
    for label, r in [("final model, report CV", last_run(e, FINAL, "report")),
                     ("final model, test", first_test(e))]:
        if r is not None:
            rep.add("INFO", f"window - argmax, {label}",
                    f"1-notch {pp(r['one_notch_window_mean'] - r['one_notch_argmax_mean'])}, "
                    f"exact {pp(r['exact_window_mean'] - r['exact_argmax_mean'])}")


def first_test(e):
    t = e[(e["name"] == TEST_NAME) & (e["cv_tier"] == "test")]
    return None if t.empty else t.iloc[0]


def check_logic(e, rep):
    rep.section("3. 1-notch = exact + '1 notch off'  (so 1-notch >= exact)")
    bad = [n for rule in ["window", "argmax"]
           for n in e[e[f"one_notch_{rule}_mean"] < e[f"exact_{rule}_mean"] - 1e-12]["name"]]
    rep.flag(not bad, "1-notch >= exact in every run and rule", ", ".join(sorted(set(bad))))
    t = first_test(e)
    if t is not None:
        rep.add("INFO", "compare by hand with the shares printed in notebook section 10b",
                f"exact share should be {pct(t['exact_window_mean'])}, '1 notch off' share "
                f"{pct(t['one_notch_window_mean'] - t['exact_window_mean'])}, '2+ off' share "
                f"{pct(1 - t['one_notch_window_mean'])}")


def check_test(e, rep):
    rep.section("4. Test score close to the CV mean (within about one fold-std)")
    tests = e[(e["name"] == TEST_NAME) & (e["cv_tier"] == "test")]
    if tests.empty:
        rep.add("SKIP", f"no {TEST_NAME} row with tier 'test'")
        return
    if len(tests) > 1:
        same = all(np.allclose(tests[f"{m}_mean"].to_numpy(dtype=float), tests[f"{m}_mean"].iloc[0])
                   for m in METRICS)
        rep.add("PASS" if same else "FAIL", f"{len(tests)} test evaluations, all with identical scores",
                "report the FIRST one")
    t = tests.iloc[0]
    cv = last_run(e, FINAL, "report")
    tier = "report"
    if cv is None:
        cv, tier = last_run(e, FINAL, "explore"), "explore"
    if cv is None:
        rep.add("SKIP", f"no CV run of {FINAL}")
        return
    diff, std = t[f"{PRIMARY}_mean"] - cv[f"{PRIMARY}_mean"], cv[f"{PRIMARY}_std"]
    z = diff / std if std > 0 else np.inf * np.sign(diff)
    detail = (f"test {pct(t[f'{PRIMARY}_mean'])} vs CV ({tier}) {pct(cv[f'{PRIMARY}_mean'])} +/- {pct(std)} "
              f"-> {pp(diff)} = {z:+.1f} fold-std")
    if abs(z) <= 2:
        rep.add("PASS", "test within 2 fold-std of CV" + (" (within 1)" if abs(z) <= 1 else ""), detail)
    elif z < -3:
        rep.add("FAIL", "test far BELOW CV: possible overfitting to the CV folds; say so in the report", detail)
    else:
        rep.add("WARN", "test 2-3 fold-std from CV (or far above it): mention it", detail)
    for m in ["exact_window", "mae_window"]:
        rep.add("INFO", f"{m}: test - CV", f"{100 * (t[f'{m}_mean'] - cv[f'{m}_mean']):+.2f}"
                + (" pp" if not m.startswith("mae") else " (x100 notches)"))


def check_identical(e, f, rep):
    rep.section("5. hgb_default (explore) = p1_base (explore): same model, same folds")
    a, b = last_run(e, "hgb_default", "explore"), last_run(e, "p1_base", "explore")
    if a is None or b is None:
        rep.add("SKIP", "hgb_default or p1_base (explore) missing")
        return
    diffs = [paired(f, a, b, m).abs().max() for m in METRICS if m in f.columns]
    n = len(paired(f, a, b))
    same = n == expected_folds(a["cv"]) and max(diffs) < 1e-9
    detail = (f"max fold difference {max(diffs):.2e}, commits {a.get('git_commit')} / {b.get('git_commit')}, "
              f"same settings: {a.get('settings_json') == b.get('settings_json')}")
    rep.add("PASS" if same else "FAIL", "identical fold scores", detail)


def check_dummy(e, outputs, rep):
    rep.section("6. Dummy (window rule) ~ 'best constant prediction' from Data Understanding")
    d = last_run(e, "dummy_prior", "explore")
    path = outputs / "data_understanding" / "00_summary.csv"
    if d is None or not path.is_file():
        rep.add("SKIP", "dummy_prior (explore) or 00_summary.csv missing")
        return
    s = pd.read_csv(path, index_col=0)
    row = [i for i in s.index if "best constant prediction" in str(i)]
    m = re.search(r"([\d.]+)\s*%", str(s.loc[row[0]].iloc[0])) if row else None
    if not m:
        rep.add("SKIP", "best constant prediction not found in 00_summary.csv")
        return
    best = float(m.group(1)) / 100
    diff = d[f"{PRIMARY}_mean"] - best
    status = "PASS" if abs(diff) <= 0.01 else ("WARN" if abs(diff) <= 0.02 else "FAIL")
    rep.add(status, "within 1 pp (DU uses all labelled rows, CV the dev folds: a small gap is normal)",
            f"dummy {pct(d[f'{PRIMARY}_mean'])} vs best constant {pct(best)} -> {pp(diff)}")


def check_encodings(e, f, rep):
    rep.section("7. Encodings (report tier, 15 paired folds): better than p1_base, within noise of each other")
    base = last_run(e, "p1_base", "report")
    runs = {n: last_run(e, n, "report") for n in ENCODINGS}
    if base is None or any(r is None for r in runs.values()):
        rep.add("SKIP", "p1_base or an encoding run (report tier) missing")
        return
    for n, r in runs.items():
        d = paired(f, base, r)
        _, text = describe_delta(d)
        rep.add("PASS" if d.mean() > 0 else "WARN", f"{n} better than p1_base on average", text)
    names = list(runs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = paired(f, runs[names[i]], runs[names[j]])
            t, text = describe_delta(d)
            rep.add("PASS" if abs(t) < 2 else "WARN",
                    f"{names[j]} vs {names[i]} within noise (|mean| < 2 standard errors)"
                    if abs(t) < 2 else f"{names[j]} vs {names[i]}: clear difference, recorded as within noise",
                    text + f", t = {t:+.1f} (folds overlap: indicative only)")


def check_readme_ablations(e, f, rep):
    rep.section("8. One-factor ablations (explore) agree with the recorded outcome")
    base = last_run(e, "p1_base", "explore")
    if base is None:
        rep.add("SKIP", "p1_base (explore) missing")
        return
    for n, expect in EXPECTED_ABLATIONS.items():
        r = last_run(e, n, "explore")
        if r is None:
            rep.add("SKIP", f"{n} missing")
            continue
        d = paired(f, base, r)
        _, text = describe_delta(d)
        if expect == "neutral":
            rep.add("INFO", f"{n}: recorded as neutral", text)
            continue
        ok = (d > 0).all() if expect == "better" else (d < 0).all()
        rep.add("PASS" if ok else "WARN", f"{n}: recorded as {expect} in every fold", text)


def check_spread(e, rep):
    rep.section("9. Fold-to-fold spread small (report <= 1 pp, explore <= 1.5 pp)")
    for tier, lim in [("report", 0.01), ("explore", 0.015)]:
        r = e[e["cv_tier"] == tier].dropna(subset=[f"{PRIMARY}_std"])
        wide = r[r[f"{PRIMARY}_std"] > lim]
        rep.flag(wide.empty, f"{tier}: every run's std <= {pct(lim)}",
                 "wider: " + ", ".join(f"{n} ({pct(s)})" for n, s in zip(wide["name"], wide[f"{PRIMARY}_std"])), "WARN")


def check_leakage(e, rep):
    rep.section("10. Leakage alarms")
    r = e[e["name"] != "dummy_prior"]
    high = r[r[f"{PRIMARY}_mean"] > 0.97]
    rep.flag(high.empty, "no 1-notch accuracy above 97%",
             "above: " + ", ".join(sorted(set(high["name"]))) + " (check for a variable that is the label in disguise)",
             "WARN")
    ratio = r["exact_window_mean"] / r[f"{PRIMARY}_mean"]
    close = r[ratio > 0.95]
    rep.flag(close.empty, "exact accuracy clearly below 1-notch (ratio <= 0.95)",
             "close: " + ", ".join(sorted(set(close["name"]))), "WARN")


def check_ranges(e, rep):
    rep.section("11. Typical ranges (INFO only: outside a range is not an error)")
    d, cv, t = last_run(e, "dummy_prior", "explore"), last_run(e, FINAL, "report"), first_test(e)
    items = []
    if d is not None:
        items.append(("dummy 1-notch", d[f"{PRIMARY}_mean"]))
    for lab, r in [("CV", cv), ("test", t)]:
        if r is not None:
            items += [(f"model 1-notch|{lab}", r[f"{PRIMARY}_mean"]), (f"model exact|{lab}", r["exact_window_mean"]),
                      (f"model MAE|{lab}", r["mae_window_mean"])]
    for key, v in items:
        lo, hi = TYPICAL[key.split("|")[0]]
        inside = lo <= v <= hi
        fmt = (lambda x: f"{x:.3f}") if "MAE" in key else pct
        rep.add("INFO", f"{key.replace('|', ', ')} {'inside' if inside else 'outside'} {fmt(lo)}-{fmt(hi)}", fmt(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parent.parent / "outputs",
                    help="folder with experiments.csv and folds.csv (default: <project>/outputs)")
    ap.add_argument("--status-only", action="store_true", help="print statuses only, no numbers")
    args = ap.parse_args()
    exp, folds = args.outputs / "experiments.csv", args.outputs / "folds.csv"
    if not (exp.is_file() and folds.is_file()):
        sys.exit(f"experiments.csv / folds.csv not found in {args.outputs}")
    e, f = pd.read_csv(exp), pd.read_csv(folds)
    rep = Report(args.status_only)
    if not args.status_only:
        print("CONFIDENTIAL: results on the Crelan data. Do not paste this output into an AI tool.")
    if check_integrity(e, f, rep):
        check_ordering(e, rep)
        check_rules(e, rep)
        check_logic(e, rep)
        check_test(e, rep)
        check_identical(e, f, rep)
        check_dummy(e, args.outputs, rep)
        check_encodings(e, f, rep)
        check_readme_ablations(e, f, rep)
        check_spread(e, rep)
        check_leakage(e, rep)
        check_ranges(e, rep)
    print("\nSummary: " + ", ".join(f"{k} {v}" for k, v in sorted(rep.counts.items())))
    sys.exit(1 if rep.counts.get("FAIL") else 0)


if __name__ == "__main__":
    main()
