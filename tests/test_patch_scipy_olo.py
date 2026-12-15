"""Certificate of the scipy-olo patch, plus its guard fall-backs."""
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core


class TestScipyOLO(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        p = core.get("scipy-olo")
        cr = p.certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_enabled_call_is_optimal_and_linkage_uses_it(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_olo import path_cost
        y = np.array([5.0, 6.0, 7.0, 10.0, 8.0, 9.0])
        Z = H.linkage(y, "complete")
        self.assertEqual(path_cost(H.optimal_leaf_ordering(Z, y), y), 22.0)      # stock
        with knownwrong.enabled("scipy-olo"):
            self.assertEqual(path_cost(H.optimal_leaf_ordering(Z, y), y), 19.0)
            self.assertEqual(path_cost(H.linkage(y, "complete", optimal_ordering=True), y), 19.0)

    def test_guard_falls_back_with_warning(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_olo import StockKnownNonOptimal
        X = np.random.default_rng(1).standard_normal((8, 3))
        Z = H.linkage(X, "average")
        from scipy.spatial.distance import pdist
        y_big = pdist(X) * 1e9
        stock_obs = H.optimal_leaf_ordering(Z, X)
        stock_big = H.optimal_leaf_ordering(Z, y_big)
        with knownwrong.enabled("scipy-olo"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                a = H.optimal_leaf_ordering(Z, X)          # 2-D observations: stock
                b = H.optimal_leaf_ordering(Z, y_big)      # distances >= 1e8: stock
            st = core.active()["scipy-olo"]
        self.assertTrue(np.array_equal(a, stock_obs))
        self.assertTrue(np.array_equal(b, stock_big))
        self.assertEqual(st, {"replaced": 0, "fallback": 2})
        self.assertEqual(sum(issubclass(x.category, StockKnownNonOptimal) for x in w), 2)


if __name__ == "__main__":
    unittest.main()
