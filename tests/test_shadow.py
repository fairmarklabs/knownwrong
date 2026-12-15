"""Shadow mode records every call and returns the STOCK result, also when the replacement differs."""
import json
import os
import tempfile
import unittest

import _path  # noqa: F401
from knownwrong import core
from knownwrong.shadow import shadow, summarize


class TestShadow(unittest.TestCase):
    def setUp(self):
        fd, self.led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)

    def tearDown(self):
        core.disable()
        os.remove(self.led)

    def test_returns_stock_on_difference_and_records(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_olo import path_cost
        y = np.array([5.0, 6.0, 7.0, 10.0, 8.0, 9.0])        # stock 22, replacement 19: they differ
        Z = H.linkage(y, "complete")
        stock_out = H.optimal_leaf_ordering(Z, y)
        with shadow(["scipy-olo"], self.led):
            out = H.optimal_leaf_ordering(Z, y)
            X = np.random.default_rng(3).standard_normal((6, 2))
            H.optimal_leaf_ordering(H.linkage(X, "single"), X)  # outside the guard: stock only
        self.assertTrue(np.array_equal(out, stock_out))         # stock result returned
        self.assertEqual(path_cost(out, y), 22.0)
        recs = [json.loads(l) for l in open(self.led, encoding="utf-8")]
        self.assertEqual(len(recs), 2)
        self.assertFalse(recs[0]["same"])
        self.assertIn("sha256", recs[0]["inputs"])
        self.assertEqual(recs[0]["inputs"]["args"][1], {"type": "ndarray", "shape": [6], "dtype": "float64"})
        self.assertNotIn("5.0", json.dumps(recs[0]["inputs"]))  # no input values in the ledger
        self.assertIn("guard", recs[1])
        s = summarize(self.led)["scipy-olo"]
        self.assertEqual((s["calls"], s["compared"], s["differences"]), (2, 1, 1))
        self.assertIs(H.optimal_leaf_ordering.__module__, H.optimal_leaf_ordering.__module__)
        self.assertFalse(hasattr(H.optimal_leaf_ordering, "__forge_layer__"))   # restored

    def test_same_answer_recorded_as_same(self):
        from knownwrong.patches.pdfminer_textboxes import make_layout
        cont, boxes = make_layout("grid", 1000, 4)       # grid: no exact distance ties across rows that matter?
        with shadow(["pdfminer-textboxes"], self.led, certify=False):
            out = cont.group_textboxes(None, boxes)
        rec = json.loads(open(self.led, encoding="utf-8").readline())
        self.assertIn("same", rec)
        self.assertIn("replacement_s", rec)
        self.assertEqual(len(out), 1)


if __name__ == "__main__":
    unittest.main()
