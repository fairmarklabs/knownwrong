"""python -m knownwrong scan | audit | enable --check | bench | ledger"""
import sys

USAGE = """usage: knownwrong COMMAND      (or: python -m knownwrong COMMAND)
  scan PATH...     read your source files (nothing is run) and list the lines that call a function with a known
                   fault; --audit also says whether each fault is present in the versions installed here; --json
  audit            run every audit check (own capped child process each) and print the table
  enable --check   say, for every patch, whether enable() would accept it here (hashes + certificate)
  bench [ID ...]   time each patch (or the ones named) against stock on its own workloads: a tiny, an ordinary and
                   a large call and one that falls back; cost is measured here, on this machine, not written down
  ledger [--out FILE]  print the ledger and write it to FILE (default: ledger.json in the current folder)
"""


def main(argv=None):
    """argv without the program name; None reads sys.argv[1:] (so a console-script entry point can call main())."""
    if argv is None:
        argv = sys.argv[1:]
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if not argv:
        print(USAGE)
        return 2
    cmd = argv[0]
    if cmd == "audit":
        from .audit import audit
        r = audit()
        return 0 if "ERROR" not in r["counts"] else 1
    if cmd == "enable":
        if "--check" not in argv:
            print("enable only makes sense inside your own program (knownwrong.enable(...)); "
                  "use 'enable --check' to see what would be accepted here.")
            return 2
        from . import core
        bad = skipped = good = 0
        for pid, p in sorted(core.patches().items()):
            ok, msg, facts = core.check(p)
            cr = facts.get("certificate")
            if msg.startswith("refused "):
                msg = msg[len("refused "):]
            if ok:
                label, good = "ACCEPTED ", good + 1
            elif msg.startswith(p.id + ": target not installed ("):     # the library is simply not here
                label, skipped = "SKIPPED  ", skipped + 1
            else:
                label, bad = "REFUSED  ", bad + 1
            print(label + msg + (" [opt-in]" if p.opt_in else ""))
            if cr is not None:
                print(f"         certificate: {cr.detail} ({cr.seconds:.1f} s, measured now)")
        print(f"\n{good} accepted, {bad} refused, {skipped} skipped because the library they fix is not installed here.")
        return 1 if bad else 0
    if cmd == "scan":
        paths = [a for a in argv[1:] if not a.startswith("--")]
        if not paths:
            print("scan needs at least one file or folder: knownwrong scan path/to/your/code [--audit] [--json]")
            return 2
        from .scan import scan, to_json
        r = scan(paths, audit="--audit" in argv, print_report="--json" not in argv)
        if "--json" in argv:
            print(to_json(r))
        return 0
    if cmd == "bench":
        from .bench import bench
        bench([a for a in argv[1:] if not a.startswith("--")] or None)
        return 0
    if cmd == "ledger":
        from . import ledger
        out = None
        if "--out" in argv:
            i = argv.index("--out")
            if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
                print("ledger --out needs a file name: ledger --out my_ledger.json")
                return 2
            out = argv[i + 1]
        path = ledger.write(out)
        import json
        ledger.show(json.load(open(path, encoding="utf-8")))
        print(f"written: {path}")
        return 0
    print(USAGE)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
