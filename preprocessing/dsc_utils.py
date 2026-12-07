"""Shared helpers for preprocessing.ipynb and data_understanding.ipynb.

Generic code only: no column names, no data (those are in col_config.py, git-ignored).
  - EPC label scale (A+ = rank 0 ... G = rank 7)
  - environment check (package versions, nbstripout git filter)
  - shareable error summaries (names / values removed)
  - column lists (col_config.py) and data files (also password-protected Excel, decrypted in memory only)
  - figures
After changing this file, restart the notebook kernel so the new version is imported.
"""
import getpass
import io
import re
import runpy
import subprocess
import sys
import traceback
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

# --- EPC label scale --------------------------------------------------------------------------------------
# The models work on ranks; the labels are only used for the export and the figures.
RANK_LABELS = ["A+", "A", "B", "C", "D", "E", "F", "G"]
LABEL_TO_RANK = {lab: i for i, lab in enumerate(RANK_LABELS)}
N_CLASSES = len(RANK_LABELS)


def to_rank(labels):
    """EPC labels -> ranks 0..7 (error on any value that is not a label)."""
    s = pd.Series(labels).astype(str).str.strip()
    r = s.map(LABEL_TO_RANK)
    bad = sorted(s[r.isna()].unique())
    if bad:
        raise ValueError(f"target values that are not in RANK_LABELS {RANK_LABELS}: {bad}")
    return r.astype(int)


def to_label(ranks):
    return np.asarray(RANK_LABELS, dtype=object)[np.asarray(ranks, dtype=int)]


def level_text(s):
    """Category levels as text; missing stays NaN. Whole-number floats are written as integers
    (2.0 -> "2"), so a code column gets the same levels whether or not a file has missing values
    (one NaN turns an int column into floats). Used by the column-type checks and the Preprocessor."""
    if pd.api.types.is_float_dtype(s) and (s.dropna() % 1 == 0).all():
        s = s.astype("Int64")
    return s.astype(str).where(s.notna())


# --- environment ------------------------------------------------------------------------------------------
def git(*args):
    """Output of a git command run in the current folder ("" if git fails or is not installed)."""
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    except FileNotFoundError:   # git not on PATH
        return ""


def check_environment(notebook, requirements="../requirements.txt", python="3.12.1"):
    """Installed versions vs the pinned ones in requirements.txt (missing package -> error, other version ->
    warning) and the nbstripout git filter for `notebook` (strips outputs on commit; inactive -> error).
    requirements.txt is looked up at `requirements` (repository layout), then next to the notebook (layout of the
    submission zip). Outside a git repository (e.g. the unzipped submission) the git filter check is skipped."""
    print("Python:", sys.executable, sys.version.split()[0])
    req = next((p for p in [Path(requirements), Path("requirements.txt")] if p.is_file()), None)
    if req is None:
        raise FileNotFoundError(f"requirements.txt not found (looked in {Path(requirements).resolve().parent} "
                                f"and {Path.cwd()})")
    print("  versions pinned in:", req.resolve())
    pinned = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+)", req.read_text(encoding="utf-8"), re.M))
    missing, different = [], []
    for pkg, want in pinned.items():
        try:
            have = version(pkg)
        except PackageNotFoundError:
            missing.append(pkg)
            continue
        print(f"  {pkg:17s} {have}" + ("" if have == want else f"   (pinned {want})"))
        if have != want:
            different.append(f"{pkg} {have} (pinned {want})")
    if missing:
        raise ImportError(f"Missing packages: {missing}. Run in a terminal, from the project folder:\n"
                          f'  "{sys.executable}" -m pip install -r requirements.txt')
    if sys.version.split()[0] != python:
        different.append(f"Python {sys.version.split()[0]} (pinned {python})")
    if different:
        warnings.warn("Versions differ from requirements.txt - results may not be reproducible: "
                      + "; ".join(different) + ". Fix: use the 'dsc' conda env (README, Environment).")

    if git("rev-parse", "--is-inside-work-tree") != "true":
        print("  not a git repository (e.g. the unzipped submission): nbstripout check skipped")
    elif git("config", "--get", "filter.nbstripout.clean") and \
            git("check-attr", "filter", "--", notebook).endswith("nbstripout"):
        print("  nbstripout git filter: active")
    else:
        raise RuntimeError("nbstripout git filter NOT active in this repository: notebook outputs "
                           "(column names, counts) would be committed. Run once in a terminal, "
                           "from the repository folder:\n"
                           f'  "{sys.executable}" -m nbstripout --install --attributes .gitattributes')


# --- shareable error summaries (confidentiality) ------------------------------------------------------------
# Every error prints the normal traceback (may contain column names / values: local only) followed by a
# SHAREABLE block with quoted text, identifiers and decimal numbers removed.
# Best effort: always read the block before sharing it with anyone or any AI tool.
_QUOTED = re.compile(r"'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"")
_IDENT = re.compile(r"\b(?:\w*_\w*|[a-z]+[A-Z]\w*|[A-Z]{2,}\w*)\b")   # snake_case, camelCase, CAPS
_DECIMAL = re.compile(r"-?\b\d+[.,]\d+\b")
_SAFE_MESSAGES = ("Column-type check",)   # our own messages that are already anonymous


def redact(text, identifiers=True):
    text = _QUOTED.sub("'…'", str(text))
    if identifiers:
        text = _IDENT.sub("<name>", text)
    return _DECIMAL.sub("#.#", text)


def shareable_error(etype, value, tb, n_frames=6):
    msg = str(value)
    msg = msg if msg.startswith(_SAFE_MESSAGES) else redact(msg)
    lines = ["===== SHAREABLE ERROR SUMMARY (names / values removed - read before sharing) =====",
             f"{etype.__name__}: {msg}"]
    for f in traceback.extract_tb(tb)[-n_frames:]:
        where = "notebook cell" if ("ipykernel" in f.filename or f.filename.startswith("<")) else Path(f.filename).name
        lines.append(f"  at {where}, {f.name}(), line {f.lineno}: {redact((f.line or '').strip(), identifiers=False)}")
    lines.append("=" * 82)
    return "\n".join(lines)


def install_error_handler():
    """From now on every error in the notebook also prints the SHAREABLE block (no effect outside IPython)."""
    try:
        from IPython import get_ipython
    except ImportError:
        return
    shell = get_ipython()
    if shell is None:      # not running in IPython / Jupyter
        return

    def handler(shell, etype, value, tb, tb_offset=None):
        shell.showtraceback((etype, value, tb), tb_offset=tb_offset)
        print(shareable_error(etype, value, tb), file=sys.stderr)

    shell.set_custom_exc((Exception,), handler)


# --- column lists -------------------------------------------------------------------------------------------
def load_columns(path="col_config.py"):
    """COLUMNS from col_config.py (git-ignored; template: col_config.example.py), missing lists filled in."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError("col_config.py not found: copy col_config.example.py "
                                "to col_config.py and fill in the column lists.")
    cols = runpy.run_path(str(p))["COLUMNS"]
    for k in ["id_cols", "numeric", "nominal", "high_card", "datetime", "drop", "numeric_confirmed"]:
        cols.setdefault(k, [])
    cols.setdefault("ordinal", {})
    return cols


# --- data files ---------------------------------------------------------------------------------------------
def find_file(name_or_path, data_dir, project_dir=None):
    """A full path is used as-is; a file name is looked up in data_dir, then in project_dir (default: cwd)."""
    p = Path(name_or_path)
    project_dir = Path.cwd() if project_dir is None else Path(project_dir)
    candidates = [p] if p.is_absolute() else [Path(data_dir) / p, project_dir / p]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(
        f"'{name_or_path}' not found. Looked in:\n"
        + "\n".join(f"  {c}" for c in candidates)
        + f"\nPut the data files in {data_dir}, or give a full path in CONFIG.")


# In-memory store for this kernel session (cleared on kernel restart): decrypted tables and passwords.
_MEM = {}
_PWD = {}


def _is_encrypted(path):
    if path.suffix.lower() == ".csv":
        return False
    import msoffcrypto
    with open(path, "rb") as f:
        try:
            return msoffcrypto.OfficeFile(f).is_encrypted()
        except Exception:
            return False   # not an OLE2 file (e.g. a normal .xlsx zip)


def _read_encrypted(path, sheet_name):
    # Decrypts into memory only - no decrypted copy is written to disk.
    import msoffcrypto
    key = str(path.parent)
    for attempt in range(3):
        if key not in _PWD:
            _PWD[key] = getpass.getpass(f"Password for {path.name}: ")
        buf = io.BytesIO()
        try:
            with open(path, "rb") as f:
                office = msoffcrypto.OfficeFile(f)
                office.load_key(password=_PWD[key])
                office.decrypt(buf)
            break
        except Exception:
            del _PWD[key]
            print("  wrong password (or unsupported protection), try again")
    else:
        raise PermissionError(f"Could not decrypt {path.name}. If it uses a sensitivity "
                              "label / IRM instead of a password, msoffcrypto cannot open it.")
    buf.seek(0)
    df = pd.read_excel(buf, sheet_name=sheet_name)
    buf.close()
    return df


def _read_source(path, sheet_name=0):
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    try:
        if _is_encrypted(path):
            print(f"  {path.name} is password-protected: decrypting in memory")
            return _read_encrypted(path, sheet_name)
        return pd.read_excel(path, sheet_name=sheet_name)
    except PermissionError as e:
        if "decrypt" in str(e):
            raise
        raise PermissionError(
            f"Cannot open {path.name}: close it in Excel (Excel locks open files) and retry.") from e


def read_table(path, sheet_name=0, use_cache=True):
    """Reads csv / xlsx / xls, also password-protected Excel.
    Normal files with use_cache: the first read saves '<file>.<sheet>.cache.pkl' next to the source; later
    runs load it in seconds; rebuilt when the source is newer.
    Protected files: NEVER cached on disk; kept in memory for this kernel session only."""
    mem_key = (str(path), sheet_name, path.stat().st_mtime)
    if mem_key in _MEM:
        print(f"  {path.name}: already in memory")
        return _MEM[mem_key].copy()
    if _is_encrypted(path):
        df = _read_source(path, sheet_name)
        _MEM[mem_key] = df
        return df.copy()
    if not use_cache:
        return _read_source(path, sheet_name)
    cache = path.with_name(f"{path.name}.{sheet_name}.cache.pkl")
    if cache.is_file() and cache.stat().st_mtime >= path.stat().st_mtime:
        print(f"  loading cache {cache.name}")
        return pd.read_pickle(cache)
    print(f"  reading {path.name} (slow for large Excel files, cached afterwards)...")
    df = _read_source(path, sheet_name)
    df.to_pickle(cache)
    return df


# --- figures ------------------------------------------------------------------------------------------------
def save_fig(fig, name, folder, dpi=200):
    """Save `fig` as <folder>/<name>.png (folders git-ignored: figures show variable names), show it, close it."""
    import matplotlib.pyplot as plt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)
