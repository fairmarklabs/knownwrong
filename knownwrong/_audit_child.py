"""Child process for one audit check:  python -I _audit_child.py <check file>
Loads the check file, calls run(emit), prints one line '@@' + JSON per emitted item and a final '@@' + JSON result.
Standard library only (the check itself imports what it needs)."""
import importlib.util
import json
import sys
import traceback
import warnings


def _out(d):
    # on a line of its own: the check may have printed text without a final newline just before
    sys.stdout.write("\n@@" + json.dumps(d, default=repr) + "\n")
    sys.stdout.flush()


def main(path):
    warnings.simplefilter("ignore")
    spec = importlib.util.spec_from_file_location("forge_check", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        _out({"status": "ERROR", "error": f"load: {type(e).__name__}: {e}"})
        return
    try:
        res = mod.run(lambda k, v: _out({k: v}))
    except ImportError as e:
        _out({"status": "NOT APPLICABLE", "error": f"{type(e).__name__}: {e}"})
        return
    except Exception as e:
        _out({"status": "ERROR", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]})
        return
    res = dict(res)
    res["status"] = "PRESENT" if res.pop("present") else "ABSENT"
    _out(res)


if __name__ == "__main__":
    main(sys.argv[1])
