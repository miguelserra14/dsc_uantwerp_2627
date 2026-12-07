"""Column-type checks (run once after loading) and the setup helpers used to fill in col_config.py.

Decided 2026-11-19 (README "Column-type checks"):
  - every column of the training file must be in a col_config.py list         -> error
  - a 'numeric' column that looks like a code                                  -> error, unless in numeric_confirmed
  - probable missing codes (99, -1, ...)                                       -> reported
  - ordinal values that are not in the configured order                        -> warning (they become -1)
Output in two parts: DETAILS with column names (confidential, printed) and a SHAREABLE summary
(anonymous labels C1, C2, ... and reasons only) used as the warning / error message.
"""
import json
import re
import warnings

import numpy as np
import pandas as pd

from dsc_utils import level_text

_POS_CODES = (9, 99, 999, 9999)
_NEG_CODES = (-1, -9, -99, -999)


def probable_missing_codes(values):
    """values: sorted unique numbers. Returns the extreme values that look like an 'unknown' code."""
    found = []
    if len(values) < 3:
        return found
    if values[0] in _NEG_CODES and values[1] >= 0:            # e.g. -1 in {-1, 0, 1, 2}
        found.append(values[0])
    gaps = np.diff(values)
    if values[-1] in _POS_CODES and gaps[-1] > 2 * np.median(gaps[:-1]):   # e.g. 99 in {1, 2, 3, 99}
        found.append(values[-1])
    return found


def _name_suggests_code(col, hints):
    # short hints ("id", "nr") must be a whole word of the name, longer ones may be part of a word
    name = str(col).lower()
    tokens = set(re.split(r"[^a-z0-9]+", name))
    return any((h in tokens) if len(h) < 4 else (h in name) for h in hints)


def _numeric_issues(s, col, cfg):
    """(reasons why the column may be a code, probable missing codes, share of values that are not numbers)"""
    raw = s.dropna()
    x = pd.to_numeric(raw, errors="coerce")
    lost = float(x.isna().mean()) if len(raw) else 0.0
    x = x.dropna().astype(float)
    if x.empty:
        return [], [], lost
    values = np.sort(x.unique())
    whole = bool((values % 1 == 0).all())
    reasons = []
    if whole and 3 <= len(values) <= cfg["code_max_levels"]:
        consecutive = np.array_equal(values, np.arange(values[0], values[0] + len(values)))
        reasons.append(f"only {len(values)} whole-number values" + (" (consecutive, like codes)" if consecutive else ""))
    if whole and _name_suggests_code(col, cfg["code_name_hints"]):
        reasons.append("whole numbers and the name suggests a code")
    return reasons, probable_missing_codes(values), lost


def check_column_types(train, score, cfg):
    issues = []          # (level, column or None, shareable text, confidential extra detail)
    add = lambda level, col, safe, detail="": issues.append((level, col, safe, detail))
    fmt = lambda vals: ", ".join(f"{v:g}" for v in vals)

    # 1. every column of the training file is assigned to a list
    assigned = (set(cfg["id_cols"]) | set(cfg["numeric"]) | set(cfg["nominal"]) | set(cfg["high_card"])
                | set(cfg["ordinal"]) | set(cfg["datetime"]) | set(cfg["drop"]) | {cfg["target"]})
    for c in train.columns:
        if c not in assigned:
            add("error", c, "in no col_config.py list (add it to numeric / nominal / ordinal / datetime / id_cols / drop)")

    # 2. numeric columns that look like codes
    confirmed = set(cfg["numeric_confirmed"])
    for c in sorted(confirmed - set(cfg["numeric"]), key=str):
        add("error", c, "listed in numeric_confirmed but not in numeric")
    for c in cfg["numeric"]:
        if c in cfg["drop"]:
            continue
        reasons, codes, lost = _numeric_issues(train[c], c, cfg)
        if lost > 0:
            add("warning", c, f"numeric: {lost:.1%} of the non-missing values are not numbers and will become "
                              "missing (text? decimal comma?)")
        if c in confirmed:
            if codes:
                add("warning", c, f"numeric, confirmed: {len(codes)} probable missing code(s) used as real numbers "
                                  "(conversion planned in Phase 2)", f"codes: {fmt(codes)}")
            continue
        if codes:
            reasons.append(f"{len(codes)} probable missing code(s) (" +
                           ", ".join("negative" if v < 0 else "9/99/999-style" for v in codes) + ")")
        if reasons:
            add("error", c, "numeric, may be a code: " + "; ".join(reasons) + ". Move it to nominal / ordinal / "
                            "id_cols / drop, or add it to numeric_confirmed if it really is a number",
                f"codes: {fmt(codes)}" if codes else "")

    # 3. ordinal: values outside the configured order (they become -1), suspicious orders
    for c, order in cfg["ordinal"].items():
        keys = level_text(pd.Series(list(order)))
        if keys.duplicated().any():
            add("warning", c, f"ordinal: {int(keys.duplicated().sum())} level(s) listed twice in the order",
                f"levels: {sorted(set(keys[keys.duplicated()]))}")
        as_num = pd.to_numeric(pd.Series(list(order)), errors="coerce")
        if len(order) and as_num.notna().all():
            codes = probable_missing_codes(np.sort(as_num.astype(float).unique()))
            if codes:
                add("warning", c, f"ordinal: the order contains {len(codes)} probable missing code(s), ranked as a "
                                  "real level (conversion planned in Phase 2)", f"codes: {fmt(codes)}")
        for name, df in [("train", train), ("scoring", score)]:
            if c not in df.columns:
                continue
            vals = level_text(df[c]).dropna()
            outside = vals[~vals.isin(set(keys))]
            if len(outside):
                add("warning", c, f"ordinal ({name}): {len(outside) / len(df):.2%} of rows, {outside.nunique()} "
                                  "distinct value(s) not in the configured order -> -1",
                    "e.g. " + ", ".join(sorted(map(str, outside.unique()))[:5]))

    if not issues:
        print("column-type checks passed")
        return
    labels = {c: f"C{i}" for i, c in enumerate(dict.fromkeys(col for _, col, _, _ in issues), 1)}
    print("===== DETAILS - CONFIDENTIAL (column names / values): do NOT share with AI tools =====")
    for c, lab in labels.items():
        print(f"  {lab} = {c!r}")
    for level, c, safe, detail in issues:
        if detail:
            print(f"  {labels[c]} {level}: {detail}")
    shareable = lambda lv: [f"{labels[c]} {safe}" for level, c, safe, _ in issues if level == lv]
    warns, errors = shareable("warning"), shareable("error")
    head = "(shareable: anonymous labels C1, C2, ...; the names are in the DETAILS block above)"
    if warns:
        warnings.warn(f"Column-type check: {len(warns)} warning(s) {head}\n  - " + "\n  - ".join(warns))
    if errors:
        raise ValueError(f"Column-type check failed: {len(errors)} error(s) {head} - fix col_config.py:\n  - "
                         + "\n  - ".join(errors))
    print(f"column-type checks passed ({len(warns)} warning(s))")


# --- setup helpers: heuristic guesses to fill in col_config.py (always confirm against the variable's meaning) ---
def profile_types(df, cat_threshold=15):
    rows, n = [], len(df)
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun <= 1:
            guess = "constant (drop?)"
        elif nun == 2:
            guess = "binary"
        elif pd.api.types.is_datetime64_any_dtype(s):
            guess = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            if nun >= 0.95 * n:
                guess = "ID or continuous - check"
            elif nun <= cat_threshold:
                guess = "categorical/ordinal coded as number? - check"
            else:
                guess = "numeric"
        else:
            if nun >= 0.95 * n:
                guess = "ID or free text"
            elif nun <= cat_threshold:
                guess = "nominal/ordinal categorical"
            else:
                guess = "high-cardinality categorical or text"
        rows.append((c, s.dtype, nun, round(s.isna().mean(), 3), guess))
    return pd.DataFrame(rows, columns=["col", "dtype", "n_unique", "frac_missing", "guess"])


def suggest_config(df, target, cat_threshold=15, show_levels=8, high_card_threshold=40):
    """Prints a ready-to-paste block for col_config.py (the lines from "target" to "drop")."""
    n = len(df)
    groups = {k: [] for k in ["id_cols", "numeric", "nominal", "ordinal", "datetime", "drop"]}

    def add(group, col, note=""):
        groups[group].append((col, note))

    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        miss = s.isna().mean()
        miss_note = f"{miss:.0%} missing" if miss > 0 else ""

        if nun <= 1:
            add("drop", c, "constant")
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            add("datetime", c, miss_note)
            continue
        if pd.api.types.is_bool_dtype(s):
            add("numeric", c, "binary (bool)")
            continue
        if pd.api.types.is_numeric_dtype(s):
            if nun == n and pd.api.types.is_integer_dtype(s):
                add("id_cols", c, "CHECK: unique integer per row -> ID?")
            elif nun == 2:
                add("numeric", c, "binary 0/1")
            elif nun <= cat_threshold:
                add("numeric", c, f"CHECK: only {nun} values -> count, or code (nominal/ordinal)?")
            else:
                add("numeric", c, miss_note)
            continue

        # text / object columns: maybe numbers or dates stored as text?
        sample = s.dropna().astype(str).head(2000)
        if len(sample) and pd.to_numeric(sample.str.replace(",", ".", regex=False),
                                         errors="coerce").notna().mean() > 0.95:
            add("numeric", c, "CHECK: numbers stored as text (convert before use)")
            continue
        if len(sample) and sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", regex=True).mean() > 0.95:
            parsed = pd.to_datetime(sample, errors="coerce", dayfirst=True)
            if parsed.notna().mean() > 0.95:
                add("datetime", c, "CHECK: dates stored as text")
                continue
        if nun >= 0.95 * n:
            add("id_cols", c, "CHECK: almost unique text -> ID or free text?")
        elif nun == 2:
            add("nominal", c, "binary text")
        elif nun <= cat_threshold:
            levels = ", ".join(map(str, s.dropna().unique()[:show_levels]))
            add("nominal", c, f"CHECK: ordinal? levels: {levels}")
        else:
            add("nominal", c, f"{nun} levels" + (" -> high-card encoding" if nun > high_card_threshold else ""))

    q = lambda x: json.dumps(x, ensure_ascii=False)
    out = [f'    "target": {q(target)},']
    for g in ["id_cols", "numeric", "nominal", "high_card", "ordinal", "datetime", "drop"]:
        if g == "ordinal":
            out.append('    "ordinal": {},')
            continue
        cols = [c for c, _ in groups.get(g, [])]
        if not cols:
            out.append(f'    "{g}": [],')
            continue
        out.append(f'    "{g}": [')
        out += [f"        {q(c)}," for c in cols]
        out.append("    ],")
    print("\n".join(out))
