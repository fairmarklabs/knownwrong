"""The audit on this PC: every fault the earlier runs reproduced here must be PRESENT, and the audit must not hang."""
import os
import shutil
import tempfile
import unittest

import _path  # noqa: F401
from knownwrong import audit as A

# versions the earlier runs used; on other versions a check may honestly say ABSENT
REPRODUCED_ON = {"scipy": "1.18.1", "numpy": "2.5.3", "scikit-learn": "1.9.1", "sympy": "1.14.0", "shapely": "2.1.2"}


def _same_versions():
    import importlib.metadata as md
    try:
        return all(md.version(k) == v for k, v in REPRODUCED_ON.items())
    except md.PackageNotFoundError:
        return False


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = A.audit(print_table=False)

    def test_every_check_has_metadata(self):
        for m in A.load_checks():
            for k in ("id", "library", "function", "seen_on", "description", "requires", "source"):
                self.assertIn(k, m, m.get("id"))

    def test_no_errors_and_counts(self):
        rows = self.result["rows"]
        self.assertGreaterEqual(len(rows), 50)
        errs = [(r["id"], r.get("error")) for r in rows if r["status"] == "ERROR"]
        self.assertEqual(errs, [])

    @unittest.skipUnless(_same_versions(), "needs the library versions the faults were reproduced on")
    def test_reproduced_faults_present(self):
        present = [r["id"] for r in self.result["rows"] if r["status"] == "PRESENT"]
        missing = [r["id"] for r in self.result["rows"] if r["status"] != "PRESENT"]
        self.assertGreaterEqual(len(present), 40)
        self.assertEqual(missing, [])          # all of them were reproduced on this PC
        for r in self.result["rows"]:
            self.assertIn("right_answer", r, r["id"])

    def test_hanging_check_is_capped(self):
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "hang.py")
            with open(p, "w") as f:
                f.write("CHECK = {'id': 'hang', 'library': 'python', 'function': 'f', 'seen_on': [], "
                        "'description': 'd', 'requires': [], 'timeout_s': 2, 'memory_mb': 300, "
                        "'hang_means_present': True, 'source': 'test'}\n"
                        "def run(emit):\n    emit('right_answer', 42)\n    while True: pass\n")
            meta = {"id": "hang", "library": "python", "function": "f", "seen_on": [], "description": "d",
                    "requires": [], "timeout_s": 2, "memory_mb": 300, "hang_means_present": True, "path": p}
            r = A.run_check(meta)
            self.assertEqual(r["status"], "PRESENT")
            self.assertEqual(r["right_answer"], 42)
            self.assertLess(r["seconds"], 10)
        finally:
            shutil.rmtree(d)

    def test_absent_is_possible(self):
        """A check whose library answer equals the right answer reports ABSENT (the runner does not force PRESENT)."""
        d = tempfile.mkdtemp()
        try:
            p = os.path.join(d, "fine.py")
            with open(p, "w") as f:
                f.write("CHECK = {}\ndef run(emit):\n    got = sorted([3, 1, 2]); right = [1, 2, 3]\n"
                        "    return dict(present=got != right, library_answer=got, right_answer=right)\n")
            meta = {"id": "fine", "library": "python", "function": "sorted", "seen_on": [], "description": "d",
                    "requires": [], "path": p}
            self.assertEqual(A.run_check(meta)["status"], "ABSENT")
            meta["requires"] = ["no_such_library_xyz"]
            self.assertEqual(A.run_check(meta)["status"], "NOT APPLICABLE")
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
