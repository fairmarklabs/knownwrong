"""AUDIT: run small exact checks against the installed libraries and say which known wrong-answer faults are present.

Every check is one small file in knownwrong/checks/ (CHECK metadata + run(emit)); adding a check = adding a file.
Each check runs in its own child process with a time cap and (when psutil is importable) a memory cap, at most
`workers` at a time, so a check that hangs or eats memory by design cannot hang the audit.
Statuses: PRESENT (the library's answer differs from the right answer computed on the spot), ABSENT,
NOT APPLICABLE (a required library is missing), ERROR (the check itself failed; read the message).
A check marked hang_means_present reports PRESENT when it hits its cap.
The child's output goes to a temporary file (a check that prints a great deal cannot block), and a line of it that
is not valid JSON is skipped.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK_DIR = os.path.join(HERE, "checks")
CHILD = os.path.join(HERE, "_audit_child.py")
_DIST = {"sklearn": "sklearn", "numpy": "numpy", "scipy": "scipy", "sympy": "sympy", "shapely": "shapely",
         "mpmath": "mpmath", "pdfminer": "pdfminer"}


def load_checks(ids=None) -> list[dict]:
    """Metadata of every check file, read with ast (no library is imported here)."""
    out = []
    for fn in sorted(os.listdir(CHECK_DIR)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        path = os.path.join(CHECK_DIR, fn)
        tree = ast.parse(open(path, encoding="utf-8").read())
        meta = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CHECK" for t in node.targets):
                meta = ast.literal_eval(node.value)
        if meta is None:
            continue
        meta["path"] = path
        if ids is None or meta["id"] in ids:
            out.append(meta)
    return out


def _versions(reqs):
    import importlib.metadata as md
    names = {"sklearn": "scikit-learn"}
    v = {}
    for r in reqs:
        try:
            v[r] = md.version(names.get(r, r))
        except md.PackageNotFoundError:
            v[r] = None
    return v


def _kill_tree(proc):
    try:
        import psutil
        p = psutil.Process(proc.pid)
        for c in p.children(recursive=True):
            c.kill()
    except Exception:
        pass
    proc.kill()


def run_check(meta: dict) -> dict:
    missing = [r for r in meta.get("requires", []) if importlib.util.find_spec(_DIST.get(r, r)) is None]
    row = {k: meta[k] for k in ("id", "library", "function", "description", "seen_on")}
    if missing:
        row.update(status="NOT APPLICABLE", note="missing: " + ", ".join(missing), seconds=0.0)
        return row
    env = dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    t0 = time.perf_counter()
    outf = tempfile.TemporaryFile()          # a file, not a pipe: a check that prints much cannot block on it
    proc = subprocess.Popen([sys.executable, "-I", CHILD, meta["path"]], stdout=outf,
                            stderr=subprocess.DEVNULL, env=env, cwd=os.path.dirname(CHILD))
    try:
        import psutil
        ps = psutil.Process(proc.pid)
    except Exception:
        ps = None
    cap_s, cap_mb = meta.get("timeout_s", 30), meta.get("memory_mb", 700)
    capped = None
    peak = 0.0
    while proc.poll() is None:
        el = time.perf_counter() - t0
        if ps is not None:
            try:
                peak = max(peak, ps.memory_info().rss / 2**20)
            except Exception:
                pass
        if el > cap_s:
            capped = f"no answer within {cap_s} s"
        elif peak > cap_mb:
            capped = f"memory above {cap_mb} MB after {el:.1f} s"
        if capped:
            _kill_tree(proc)
            break
        time.sleep(0.05)
    proc.wait()
    outf.seek(0)
    out = outf.read().decode("utf-8", "replace")
    outf.close()
    res = {}
    for line in out.splitlines():
        if line.startswith("@@"):
            try:
                part = json.loads(line[2:])
            except ValueError:               # a cut or foreign line: not a result
                continue
            if isinstance(part, dict):
                res.update(part)
    row["seconds"] = round(time.perf_counter() - t0, 2)
    row["peak_mb"] = round(peak, 1)
    if capped:
        row["library_answer"] = capped
        row["right_answer"] = res.get("right_answer")
        row["status"] = "PRESENT" if meta.get("hang_means_present") else "ERROR"
        return row
    if "status" not in res:
        res = {"status": "ERROR", "error": f"child exited with code {proc.returncode} and no result"}
    row.update(res)
    return row


def audit(ids=None, workers: int = 3, print_table: bool = True) -> dict:
    """Run the checks (all, or the ids given), at most 3 at a time. Returns {'rows': [...], 'counts': {...},
    'seconds': float, 'workers': int, 'versions': {...}}; prints a table unless print_table=False."""
    metas = load_checks(ids)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, min(3, workers))) as ex:      # never more than 3 at a time
        rows = list(ex.map(run_check, metas))
    secs = time.perf_counter() - t0
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    result = {"rows": rows, "counts": counts, "seconds": round(secs, 2), "workers": max(1, min(3, workers)),
              "versions": _versions(["numpy", "scipy", "sklearn", "sympy", "shapely", "mpmath"]),
              "python": sys.version.split()[0]}
    if print_table:
        print_audit(result)
    return result


def _short(v, n):
    s = v if isinstance(v, str) else json.dumps(v, default=repr)
    return s if len(s) <= n else s[: n - 3] + "..."


def print_audit(result: dict) -> None:
    print(f"{'status':<15}{'check':<44}{'library answer':<34}right answer")
    for r in result["rows"]:
        print(f"{r['status']:<15}{r['id']:<44}{_short(r.get('library_answer', r.get('error', r.get('note', ''))), 32):<34}"
              f"{_short(r.get('right_answer', ''), 40)}")
    c = result["counts"]
    nw = result.get("workers", 3)
    print(f"\n{len(result['rows'])} checks in {result['seconds']} s (measured now, {nw} worker{'' if nw == 1 else 's'}): "
          + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print("versions: " + ", ".join(f"{k} {'not installed' if v is None else v}" for k, v in result["versions"].items())
          + f", Python {result['python']}")
