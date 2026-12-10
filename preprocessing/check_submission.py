"""Checks on the submission zip before it goes to Blackboard. Statuses only: no labels, no counts of labels,
no scores, no file names that contain the group members' names, so the output can be shared.

    python preprocessing/check_submission.py
    python preprocessing/check_submission.py --report-docx path/to/report.docx   # + the scores written in it

Checks: the zip (name, integrity, the 12 expected files, each identical to the file on disk), the predictions xlsx
inside it (76,906 rows, template columns and order, labels A+..G only, none missing, the same labels the notebook
fingerprinted), the notebooks inside it (one run top to bottom, no errors, export checks passed, code = git HEAD),
the code files (= git HEAD), the experiment log (check_results.py --status-only) and the report PDF.
Status per check: FAIL = must be fixed before submitting; WARN = look at it; PASS = as expected; INFO = context;
SKIP = could not be checked here. Exit code 1 if any check FAILs.
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

from dsc_utils import RANK_LABELS, load_columns, _is_encrypted, read_table

HERE = Path(__file__).resolve().parent          # preprocessing/ (code/ in the zip)
ROOT = HERE.parent
N_SCORING_ROWS = 76906                          # submission instructions
DEFAULT_TEMPLATE = "[Submission]GroupXX_name1_name2_name3.xlsx"
EXPORT_MODEL, EXPORT_RULE = "p1c_meanrank", "window"
FINGERPRINT = re.compile(r"predictions fingerprint \(sha256 of the labels in row order\): ([0-9a-f]{16})")
SHARE = re.compile(r"'([A-G]\+?)': (?:np\.float64\()?([0-9.eE\-]+)")


class Report:
    def __init__(self):
        self.counts = {}

    def section(self, title):
        print(f"\n== {title}")

    def add(self, status, msg):
        self.counts[status] = self.counts.get(status, 0) + 1
        print(f"  [{status}] {msg}")

    def check(self, ok, msg, bad="FAIL"):
        self.add("PASS" if ok else bad, msg)
        return ok


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_show(rel):
    """Committed version of a file (bytes), or None outside a git repository."""
    r = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def lf(data):
    return data.replace(b"\r\n", b"\n")


def cell_sources(nb):
    return ["".join(c["source"]) for c in nb["cells"]]


def output_text(nb):
    parts = []
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                parts.append("".join(o.get("text", "")))
            elif "text/plain" in o.get("data", {}):
                parts.append("".join(o["data"]["text/plain"]))
    return "\n".join(parts)


def run_state(nb):
    """(code cells, executed, numbered consecutively, starts at 1, cells with an error output)"""
    code = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    counts = [c.get("execution_count") for c in code]
    ran = [n for n in counts if n is not None]
    consecutive = len(ran) == len(code) and all(b == a + 1 for a, b in zip(ran, ran[1:]))
    errors = sum(any(o.get("output_type") == "error" for o in c.get("outputs", [])) for c in code)
    return len(code), len(ran), consecutive, bool(ran) and ran[0] == 1, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--submission-dir", type=Path, default=ROOT / "outputs" / "submission")
    ap.add_argument("--report-docx", type=Path, default=None,
                    help="the report .docx: checks that the CV and test scores of the log are written in it")
    args = ap.parse_args()
    rep = Report()
    cfg = load_columns(HERE / "col_config.py")
    tag = cfg.get("group_tag", "")

    # ---------------------------------------------------------------------------------------------------- zip
    rep.section("1. Zip")
    zips = sorted(args.submission_dir.glob("DSC_ML4B_*.zip"), key=lambda p: p.stat().st_mtime)
    if not zips:
        rep.add("FAIL", "no DSC_ML4B_*.zip in the submission folder: run the zip cell")
        return rep
    if len(zips) > 1:
        rep.add("WARN", f"{len(zips)} zips in the submission folder: checking the newest (upload that one)")
    zpath = zips[-1]
    rep.check(re.fullmatch(r"DSC_ML4B_Group\d{2}(_[A-Za-z][A-Za-z\-]*)+\.zip", zpath.name) is not None,
              "zip name has the form DSC_ML4B_GroupNN_Name1_Name2_Name3.zip")
    rep.check("XX" not in zpath.name and not re.search(r"(?i)name\d", zpath.name), "no placeholder in the zip name")
    rep.check(zpath.name == f"DSC_ML4B_{tag}.zip", "zip name = DSC_ML4B_ + group_tag of col_config.py")
    z = zipfile.ZipFile(zpath)
    rep.check(z.testzip() is None, "zip opens and every file passes its CRC check")
    xlsx_arc = f"predictions/{tag}.xlsx"
    expected = {
        "code/preprocessing.ipynb": HERE / "preprocessing.ipynb",
        "code/data_understanding.ipynb": HERE / "data_understanding.ipynb",
        "code/col_config.py": HERE / "col_config.py",
        "code/dsc_utils.py": HERE / "dsc_utils.py",
        "code/dsc_checks.py": HERE / "dsc_checks.py",
        "code/dsc_model.py": HERE / "dsc_model.py",
        "requirements.txt": ROOT / "requirements.txt",
        "README.md": ROOT / "README.md",
        xlsx_arc: args.submission_dir / f"{tag}.xlsx",
        "report/main.pdf": ROOT / "report" / "main.pdf",
        "logs/experiments.csv": ROOT / "outputs" / "experiments.csv",
        "logs/folds.csv": ROOT / "outputs" / "folds.csv",
    }
    names = set(z.namelist())
    shown = lambda arcs: ", ".join(sorted("predictions/<group_tag>.xlsx" if a.startswith("predictions/") else a
                                          for a in arcs))
    rep.check(names == set(expected), f"the {len(expected)} expected files, nothing else"
              + ("" if names == set(expected) else f" (missing: {shown(set(expected) - names) or '-'}; "
                                                   f"extra: {shown(names - set(expected)) or '-'})"))
    stale = [a for a, p in expected.items() if a in names and (not p.is_file() or sha(z.read(a)) != sha(p.read_bytes()))]
    rep.check(not stale, "every file in the zip is identical to the file on disk now"
              + ("" if not stale else f" (differ: {shown(stale)}: rebuild the zip)"))
    rep.add("INFO", f"zip size {zpath.stat().st_size / 2**20:.1f} MB")

    # ------------------------------------------------------------------------------------------ predictions
    rep.section("2. Predictions xlsx (inside the zip)")
    if xlsx_arc not in names:
        rep.add("FAIL", "predictions xlsx missing from the zip")
        return rep
    raw = z.read(xlsx_arc)
    try:
        book = pd.ExcelFile(io.BytesIO(raw))
        sub = book.parse(book.sheet_names[0])
    except Exception as e:                       # message not printed: it may contain values
        rep.add("FAIL", f"xlsx cannot be read ({type(e).__name__})")
        return rep
    rep.check(re.fullmatch(r"Group\d{2}(_[A-Za-z][A-Za-z\-]*)+\.xlsx", Path(xlsx_arc).name) is not None,
              "xlsx name has the template form GroupNN_Name1_Name2_Name3.xlsx")
    rep.check(len(sub) == N_SCORING_ROWS, f"{N_SCORING_ROWS:,} rows (one per DSC_scoring row)")
    label_col = cfg.get("template_label_col") or (sub.columns[0] if sub.shape[1] == 1 else None)
    if label_col is None or label_col not in sub.columns:
        rep.add("FAIL", "label column not found (template_label_col)")
        return rep
    labels = sub[label_col]
    rep.check(labels.notna().all(), "no missing labels")
    as_text = labels.dropna().map(lambda v: isinstance(v, str)).all()
    rep.check(as_text, "labels stored as text")
    rep.check(labels.dropna().astype(str).isin(RANK_LABELS).all(),
              "every label is exactly one of A+, A, B, C, D, E, F, G (no spaces, no other values)")
    rep.check(labels.nunique() > 1, "more than one distinct label (not a constant prediction)")

    template_file = ROOT / "data" / Path(cfg.get("template_path") or DEFAULT_TEMPLATE).name
    template = None
    if not template_file.is_file():
        rep.add("SKIP", "template not found in data/: template comparisons skipped")
    elif _is_encrypted(template_file) and not sys.stdin.isatty():
        rep.add("SKIP", "template is password-protected: run this script in a terminal to compare with it")
    else:
        try:
            template = read_table(template_file, 0, use_cache=False)
            tbook = pd.ExcelFile(template_file) if not _is_encrypted(template_file) else None
        except Exception as e:
            rep.add("SKIP", f"template cannot be read ({type(e).__name__})")
    if template is not None:
        rep.check(list(sub.columns) == list(template.columns), "same columns, in the same order, as the template")
        rep.check(len(sub) == len(template), "same number of rows as the template")
        others = [c for c in template.columns if c != label_col and c in sub.columns]
        same = all(sub[c].reset_index(drop=True).equals(template[c].reset_index(drop=True)) for c in others)
        rep.check(same, "template columns other than the label are unchanged (IDs, order)"
                  if others else "the template has only the label column")
        if tbook is not None:
            rep.check(len(book.sheet_names) == len(tbook.sheet_names), "same number of sheets as the template")

    nb = json.loads(z.read("code/preprocessing.ipynb").decode("utf-8-sig"))
    # label shares printed by the export cell: independent of the row order (rows may be aligned by ID)
    line = next((ln for ln in output_text(nb).splitlines() if ln.startswith("predicted label shares:")), None)
    if line is None:
        rep.add("FAIL", "the notebook in the zip shows no predicted label shares (export cell not run?)")
    else:
        printed = {k: float(v) for k, v in SHARE.findall(line)}
        mine = labels.astype(str).value_counts(normalize=True).reindex(RANK_LABELS, fill_value=0).round(3)
        rep.check(set(printed) == set(RANK_LABELS) and all(abs(printed[k] - mine[k]) < 1e-9 for k in RANK_LABELS),
                  "label shares in the xlsx = the shares the notebook in the zip printed at export")
    m = FINGERPRINT.search(output_text(nb))
    if cfg.get("template_id_col"):
        rep.add("SKIP", "rows aligned by ID: the fingerprint is in scoring order (shares checked above instead)")
    elif m is None:
        rep.add("FAIL", "the notebook in the zip shows no predictions fingerprint (export cell not run?)")
    else:
        fp = sha("\n".join(labels.astype(str)).encode())[:16]
        rep.check(fp == m.group(1), "labels in the xlsx = the labels the notebook in the zip predicted (fingerprint)")

    # ------------------------------------------------------------------------------------------- notebooks
    rep.section("3. Notebooks (inside the zip)")
    out = output_text(nb)
    n_code, n_ran, consecutive, from_one, errors = run_state(nb)
    rep.check(n_ran == n_code, "preprocessing.ipynb: every code cell has run")
    rep.check(consecutive, "preprocessing.ipynb: cells ran top to bottom in one go", bad="WARN")
    if not from_one:
        rep.add("INFO", "preprocessing.ipynb: run did not start from a fresh kernel")
    rep.check(errors == 0, "preprocessing.ipynb: no error outputs")
    rep.check("- all checks passed" in out, "export cell: all submission checks passed")
    rep.check("same labels as the previous xlsx: False" not in out, "export cell: labels not different from the previous xlsx")
    if "same labels as the previous xlsx: True" in out:
        rep.add("PASS", "export cell: same labels as the previous run (reproducible)")
    rep.check("group_tag is still the placeholder" not in out, "export cell: group_tag set")
    rep.check("Versions differ from requirements.txt" not in out, "environment: package versions = requirements.txt",
              bad="WARN")
    if "same scores as the first test evaluation: False" in out:
        rep.add("FAIL", "test set: repeated evaluation gave different scores")
    src = "\n".join(cell_sources(nb))
    rep.check(f'"export_model": "{EXPORT_MODEL}"' in src and f'"export_rule": "{EXPORT_RULE}"' in src,
              f"export model {EXPORT_MODEL}, rule {EXPORT_RULE} (as in the report)")

    du = json.loads(z.read("code/data_understanding.ipynb").decode("utf-8-sig"))
    n_code, n_ran, consecutive, from_one, errors = run_state(du)
    rep.check(n_ran == n_code, "data_understanding.ipynb: every code cell has run (outputs saved)")
    rep.check(consecutive, "data_understanding.ipynb: cells ran top to bottom in one go", bad="WARN")
    rep.check(errors == 0, "data_understanding.ipynb: no error outputs")

    for arc, rel in [("code/preprocessing.ipynb", "preprocessing/preprocessing.ipynb"),
                     ("code/data_understanding.ipynb", "preprocessing/data_understanding.ipynb")]:
        head = git_show(rel)
        if head is None:
            rep.add("SKIP", f"{rel}: not in a git repository, code not compared")
            continue
        ok = cell_sources(json.loads(z.read(arc).decode("utf-8-sig"))) == cell_sources(json.loads(head.decode("utf-8-sig")))
        rep.check(ok, f"{Path(rel).name}: code identical to the last commit")

    # ------------------------------------------------------------------------------------------ code files
    rep.section("4. Code and environment files (inside the zip) vs the last commit")
    for arc, rel in [("code/dsc_utils.py", "preprocessing/dsc_utils.py"), ("code/dsc_checks.py", "preprocessing/dsc_checks.py"),
                     ("code/dsc_model.py", "preprocessing/dsc_model.py"), ("requirements.txt", "requirements.txt"),
                     ("README.md", "README.md")]:
        head = git_show(rel)
        if head is None:
            rep.add("SKIP", f"{arc}: not in a git repository")
        else:
            rep.check(lf(z.read(arc)) == lf(head), f"{arc} = last commit",
                      bad="WARN" if arc == "README.md" else "FAIL")
    rep.check(re.search(r"(?m)^COLUMNS\s*=", z.read("code/col_config.py").decode("utf-8", "replace")) is not None,
              "code/col_config.py defines COLUMNS (needed to rerun the notebook)")

    # ----------------------------------------------------------------------------------------------- logs
    rep.section("5. Experiment log (check_results.py --status-only)")
    r = subprocess.run([sys.executable, str(HERE / "check_results.py"), "--status-only"], capture_output=True, text=True)
    summary = next((ln.strip() for ln in r.stdout.splitlines() if ln.startswith("Summary:")), None)
    if summary is None:
        rep.add("FAIL", f"check_results.py did not finish (exit code {r.returncode})")
    else:
        fails = re.search(r"FAIL (\d+)", summary)
        rep.check(r.returncode == 0 and not fails, f"check_results.py: no FAIL ({summary})")
    rep.check("logs/experiments.csv" in names and "logs/folds.csv" in names and not
              {"logs/experiments.csv", "logs/folds.csv"} & set(stale), "the zip holds the same log check_results read")

    # --------------------------------------------------------------------------------------------- report
    rep.section("6. Report PDF (inside the zip)")
    pdf = z.read("report/main.pdf") if "report/main.pdf" in names else b""
    rep.check(pdf.startswith(b"%PDF"), "report/main.pdf is a PDF")
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf))
    rep.add("INFO", f"report/main.pdf: {pages} pages (limit: 5 pages from Business Understanding to Conclusion)")
    if args.report_docx is None:
        rep.section("7. Report numbers vs the experiment log")
        rep.add("SKIP", "give --report-docx <the report .docx> to check the numbers written in the report")
    else:
        check_report_numbers(args.report_docx, ROOT / "report" / "main.pdf", rep)
    return rep


def docx_text(path):
    """Plain text of a .docx, one line per paragraph (runs joined, so numbers split over runs are found)."""
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    paras = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
    return "\n".join("".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", p)) for p in paras)


def written_numbers(text):
    """(value as a fraction, half of the last shown decimal) for every percentage and every 0.xxx number."""
    found = []
    for m in re.finditer(r"(\d{1,3})(?:[.,](\d{1,3}))?\s?%", text):
        dec = m.group(2) or ""
        found.append((float(f"{m.group(1)}.{dec or 0}") / 100, 0.5 * 10 ** -len(dec) / 100))
    for m in re.finditer(r"\b0[.,](\d{2,4})\b", text):
        found.append((float(f"0.{m.group(1)}"), 0.5 * 10 ** -len(m.group(1))))
    return found


def check_report_numbers(docx, pdf, rep):
    rep.section("7. Report numbers vs the experiment log")
    if not docx.is_file():
        rep.add("SKIP", "report .docx not found")
        return
    if pdf.is_file() and docx.stat().st_mtime > pdf.stat().st_mtime:
        rep.add("WARN", "the .docx was saved after report/main.pdf was exported: export the PDF again, rebuild the zip")
    e = pd.read_csv(ROOT / "outputs" / "experiments.csv")
    test = e[(e["name"] == f"{EXPORT_MODEL}_test") & (e["cv_tier"] == "test")]
    cv = e[(e["name"] == EXPORT_MODEL) & (e["cv_tier"] == "report")]
    targets = [("test set 1-notch accuracy (first test evaluation)", None if test.empty else test.iloc[0]["one_notch_window_mean"]),
               ("cross-validation 1-notch accuracy (report tier, last run)", None if cv.empty else cv.iloc[-1]["one_notch_window_mean"]),
               ("test set exact accuracy", None if test.empty else test.iloc[0]["exact_window_mean"])]
    nums = written_numbers(docx_text(docx))
    for what, v in targets:
        if v is None or pd.isna(v):
            rep.add("SKIP", f"{what}: not in the log")
            continue
        exact = any(abs(x - v) <= h + 1e-12 for x, h in nums)
        near = any(abs(x - v) <= 0.02 for x, h in nums)
        if exact:
            rep.add("PASS", f"{what}: written in the report, correctly rounded")
        elif near:
            rep.add("WARN", f"{what}: a number within 2 pp is in the report, but it is not this value rounded "
                            "(older run? typo? rounding down?)")
        else:
            rep.add("INFO" if "exact" in what else "WARN", f"{what}: not found in the report")


if __name__ == "__main__":
    rep = main()
    print("\nSummary: " + ", ".join(f"{k} {v}" for k, v in sorted(rep.counts.items())))
    sys.exit(1 if rep.counts.get("FAIL") else 0)
