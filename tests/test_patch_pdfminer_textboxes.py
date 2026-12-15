"""Certificate of the pdfminer-textboxes patch, plus the guard's fall-backs and one in-domain page."""
import math
import unittest

import _path  # noqa: F401
import knownwrong
from knownwrong import core


class TestPdfminer(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get("pdfminer-textboxes").certificate(n_layouts=120)
        self.assertTrue(cr.ok, cr.detail)

    def test_opt_in(self):
        self.assertTrue(core.get("pdfminer-textboxes").opt_in)
        with knownwrong.enabled(certify=False) as done:      # enable all = non-opt-in only
            self.assertNotIn("pdfminer-textboxes", done)

    def test_guard_domain(self):
        from knownwrong.patches.pdfminer_textboxes import guard, make_layout
        cont, boxes = make_layout("grid", 1000, 1)
        self.assertTrue(guard(cont, None, boxes)[0])
        self.assertFalse(guard(cont, None, boxes[:999])[0])               # fewer than 1,000 boxes
        # 1e10 and 3e9 lie above pdfminer's own INF (2**31-1), where stock clamps group boxes and the trees differ
        for bad in (math.inf, math.nan, 2e12, 1e10, 3e9):
            b = boxes[5]
            old = b.bbox
            b.set_bbox((old[0], old[1], bad, old[3]))
            self.assertFalse(guard(cont, None, boxes)[0], bad)
            b.set_bbox(old)

    def test_in_domain_page_identical_to_stock_seq_ties(self):
        """One 1,000-box grid page through the enabled method vs stock with the PR 1309 tie rule."""
        import pdfminer.layout as PL
        from knownwrong.patches.pdfminer_textboxes import make_layout, stock_with_seq_ties, tree_signature
        cont, boxes = make_layout("grid", 1000, 2)
        stock = PL.LTLayoutContainer.__dict__["group_textboxes"]
        want = tree_signature(stock_with_seq_ties(stock, cont, None, boxes), boxes)
        with knownwrong.enabled("pdfminer-textboxes"):
            got = tree_signature(cont.group_textboxes(None, boxes), boxes)
            self.assertEqual(core.active()["pdfminer-textboxes"]["replaced"], 1)
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
