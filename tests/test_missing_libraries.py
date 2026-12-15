"""What a first-time user sees when the libraries the package inspects are not installed: plain words, no traceback,
and a missing library is not reported as a refusal."""
import contextlib
import io
import os
import tempfile
import unittest

import _path  # noqa: F401
from knownwrong import audit, core, scan
from knownwrong.__main__ import main


class MissingLibraries(unittest.TestCase):
    def test_enable_check_skips_a_library_that_is_not_installed(self):
        keep_v, keep_c = core.distribution_version, core.check

        def fake_check(p, run_certificate=True):          # every target reported as not installed, no certificate run
            return False, f"refused {p.id}: target not installed ({p.distribution} is not installed)", {}
        core.check = fake_check
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                code = main(["enable", "--check"])
        finally:
            core.distribution_version, core.check = keep_v, keep_c
        out = buf.getvalue()
        self.assertEqual(code, 0, out)
        self.assertNotIn("REFUSED", out)
        self.assertNotIn("refused scipy", out)
        self.assertIn("SKIPPED  scipy-olo: target not installed (scipy is not installed)", out)
        self.assertIn(f"0 accepted, 0 refused, {len(core.patches())} skipped because the library", out)

    def test_enable_check_still_fails_on_a_real_refusal(self):
        keep = core.check
        core.check = lambda p, run_certificate=True: (False, f"refused {p.id}: scipy 0.1 is not a version this patch "
                                                             "was proven on (proven: 1.18.1)", {})
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                code = main(["enable", "--check"])
        finally:
            core.check = keep
        self.assertEqual(code, 1)
        self.assertIn("REFUSED  scipy-olo: scipy 0.1 is not a version", buf.getvalue())

    def test_audit_footer_says_not_installed(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            audit.print_audit({"rows": [], "counts": {}, "seconds": 0.0, "workers": 3,
                               "versions": {"numpy": None, "scipy": "1.18.1"}, "python": "3"})
        self.assertIn("versions: numpy not installed, scipy 1.18.1, Python 3", buf.getvalue())

    def test_scan_audit_says_why_not_applicable(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "a.py"), "w", encoding="utf-8") as fh:
            fh.write("import numpy as np\n\n\ndef f(a, b):\n    return np.isclose(a, b)\n")
        keep = audit.audit
        audit.audit = lambda ids=None, print_table=False, **k: {"rows": [
            {"id": i, "status": "NOT APPLICABLE", "note": "missing: numpy"} for i in ids]}
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                r = scan.scan([d], audit=True, print_report=True)
        finally:
            audit.audit = keep
        self.assertIn("r2_25_isclose_int64", r["audit_notes"])
        self.assertIn("in the versions installed here: NOT APPLICABLE (missing: numpy)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
