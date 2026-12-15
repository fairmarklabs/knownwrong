"""The ledger is written to the current folder (or the file named with --out), never into the package's own folder."""
import contextlib
import io
import json
import os
import tempfile
import unittest

import _path  # noqa: F401
import knownwrong
from knownwrong import ledger
from knownwrong.__main__ import main

PKG_DIR = os.path.dirname(os.path.abspath(knownwrong.__file__))


class LedgerLocation(unittest.TestCase):
    def setUp(self):
        self.old = os.getcwd()
        self.tmp = os.path.realpath(tempfile.mkdtemp())     # macOS: /var links to /private/var
        os.chdir(self.tmp)
        self.before = sorted(os.listdir(PKG_DIR))

    def tearDown(self):
        os.chdir(self.old)
        self.assertEqual(sorted(os.listdir(PKG_DIR)), self.before)       # nothing new in the package folder

    def test_default_is_the_current_folder(self):
        path = ledger.write()
        self.assertEqual(os.path.normcase(path), os.path.normcase(os.path.join(self.tmp, "ledger.json")))
        with open(path, encoding="utf-8") as fh:
            self.assertTrue(json.load(fh)["entries"])

    def test_command_writes_to_cwd_and_to_out(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(["ledger"]), 0)
            self.assertEqual(main(["ledger", "--out", "sub_ledger.json"]), 0)
            self.assertEqual(main(["ledger", "--out"]), 2)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "ledger.json")))
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "sub_ledger.json")))
        self.assertIn("written: " + os.path.join(self.tmp, "sub_ledger.json"), buf.getvalue())
        self.assertIn("ledger --out needs a file name", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
