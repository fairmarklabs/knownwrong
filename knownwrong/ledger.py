"""THE LEDGER: one record per patch and per audit check - the claim, the kind, what backs it, the limits.
python -m knownwrong ledger [--out FILE]  prints it and writes it to FILE, by default ledger.json in the current
folder (generated, never edited; nothing is written into the package's own folder)."""
from __future__ import annotations

import json
import os

from . import audit as _audit
from . import core


def build() -> dict:
    entries = []
    for pid, p in sorted(core.patches().items()):
        entries.append({
            "id": pid, "type": "patch", "kind": p.kind, "target": f"{p.module}.{p.qualname}",
            "claim": p.claim,
            "backed_by": {"certificate_test": p.cert_test,
                          "proven_versions": {v: sorted(h) for v, h in p.pins.items()},
                          "hostile_check_holds_quote": p.verify_quote,
                          "hostile_check_source": p.verify_source},
            "limits": p.limits, "opt_in": p.opt_in, "notes": p.notes,
        })
    for m in _audit.load_checks():
        entries.append({
            "id": m["id"], "type": "audit check", "kind": "KNOWN_WRONG_ANSWER", "target": m["function"],
            "claim": m["description"],
            "backed_by": {"certificate_test": "knownwrong/checks/" + os.path.basename(m["path"]) +
                          " (run by tests/test_audit.py)", "seen_on": m["seen_on"],
                          "hostile_check_holds_quote": "", "hostile_check_source": m["source"]},
            "limits": ("Seen on one Windows PC with the versions listed; the check computes the right answer itself "
                       "but cannot say on which other versions the fault exists."),
        })
    return {"generated_by": "knownwrong.ledger.build()", "entries": entries}


def write(path: str | None = None) -> str:
    """Write the ledger to path (default: ledger.json in the current folder) and return the absolute path."""
    path = os.path.abspath(path or "ledger.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(build(), f, indent=1, ensure_ascii=False)
    return path


def show(led: dict) -> None:
    for e in led["entries"]:
        print(f"[{e['kind']}] {e['id']}  ({e['target']})")
        print(f"  claim:  {e['claim']}")
        print(f"  backed: {e['backed_by']['certificate_test']}")
        if e["backed_by"]["hostile_check_holds_quote"]:
            print("  hostile check (quoted word for word, not measured by this package):")
            for line in e["backed_by"]["hostile_check_holds_quote"].splitlines():
                print("    > " + line)
        print(f"  limits: {e['limits']}")
        print()
