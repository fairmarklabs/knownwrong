"""Certificate of the scipy-fcluster-monocrit patch, the fixed call, identity with stock where stock is right,
the guard fall-backs and exact restore."""
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "scipy-fcluster-monocrit"


def _minimal():
    import numpy as np
    from scipy.cluster import hierarchy as H
    X = np.array([[-2.0], [-3.0], [1.0], [-3.0], [0.0], [6.0]])
    Z = H.linkage(X, "average")
    return Z, H.maxinconsts(Z, H.inconsistent(Z, 2))


class TestScipyFclusterMonocrit(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_fcluster_monocrit import oracle, _canon
        Z, MI = _minimal()
        stock = H.fcluster(Z, 3, "maxclust_monocrit", monocrit=MI)
        self.assertEqual(len(set(stock.tolist())), 1)                       # the fault: 1 cluster
        r, part = oracle(Z, MI, 3)
        self.assertEqual(len(set(part)), 3)
        with knownwrong.enabled(PID):
            for call in (lambda: H.fcluster(Z, 3, "maxclust_monocrit", monocrit=MI),
                         lambda: H.fcluster(Z, t=3, criterion="maxclust_monocrit", monocrit=MI),
                         lambda: H.fcluster(Z, np.int64(3), "maxclust_monocrit", 2, None, MI)):
                got = call()
                self.assertIs(type(got), np.ndarray)
                self.assertEqual(got.dtype, stock.dtype)
                self.assertEqual(got.shape, stock.shape)
                self.assertEqual(tuple(_canon(got).tolist()), part)
                self.assertTrue(np.array_equal(got, H.fcluster(Z, r, "monocrit", monocrit=MI)))
            # the three reference calls with criterion 'monocrit' are not patched: they go to stock
            self.assertEqual(core.active()[PID], {"replaced": 3, "fallback": 3})

    def test_identical_to_stock_where_stock_is_right(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_fcluster_monocrit import oracle, _canon
        rng = np.random.default_rng(7)
        cases, right = [], 0
        for k in range(300):
            n = 3 + k % 25
            X = rng.standard_normal((n, 2))
            Z = H.linkage(X, ("single", "complete", "average", "ward")[k % 4])
            MC = H.maxdists(Z) if k % 2 else H.maxinconsts(Z, H.inconsistent(Z, 2))
            for t in range(1, n):
                cases.append((Z, t, MC))
        stock_out = [H.fcluster(Z, t, "maxclust_monocrit", monocrit=MC) for Z, t, MC in cases]
        with knownwrong.enabled(PID):
            new_out = [H.fcluster(Z, t, "maxclust_monocrit", monocrit=MC) for Z, t, MC in cases]
        for (Z, t, MC), s, nw in zip(cases, stock_out, new_out):
            _, part = oracle(Z, MC, t)
            self.assertEqual(tuple(_canon(nw).tolist()), part)
            if tuple(_canon(s).tolist()) == part:
                right += 1
                self.assertEqual(s.dtype, nw.dtype)
                self.assertTrue(np.array_equal(s, nw))
        self.assertGreater(right, len(cases) // 2)
        self.assertLess(right, len(cases))                                  # stock is wrong on some of them

    def test_guard_fallbacks_go_to_stock_unchanged(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        Z, MI = _minimal()
        n = Z.shape[0] + 1
        nonmono = MI.copy()
        nonmono[-1] = -1.0                                                  # root below its children
        # A monocrit that is too short: stock reads past its end (seen 12 Dec 2026: its output changes with
        # the memory behind the array), so its answer repeats only when that memory is fixed. The short array
        # is therefore a view of a five-value buffer; the guard refuses it and stock gets the same view.
        short = np.concatenate([MI[:3], [0.0, 0.0]])[:3]
        calls = [
            ((Z, 3), {}),                                                   # default criterion 'inconsistent'
            ((Z, 1.0, "distance"), {}),
            ((Z, 3, "maxclust"), {}),
            ((Z, 0.5, "monocrit"), {"monocrit": MI}),
            ((Z, 3, "maxclust_monocrit"), {"monocrit": MI.tolist()}),       # list
            ((Z, 3, "maxclust_monocrit"), {"monocrit": MI.astype(np.float32)}),
            ((Z, 3.0, "maxclust_monocrit"), {"monocrit": MI}),              # float t
            ((Z, True, "maxclust_monocrit"), {"monocrit": MI}),             # bool t
            ((Z, 0, "maxclust_monocrit"), {"monocrit": MI}),
            ((Z, n, "maxclust_monocrit"), {"monocrit": MI}),
            ((Z, n + 5, "maxclust_monocrit"), {"monocrit": MI}),
            ((Z, 3, "maxclust_monocrit"), {"monocrit": nonmono}),
            ((Z, 3, "maxclust_monocrit"), {"monocrit": short}),             # wrong length
            ((Z, 3, "maxclust_monocrit"), {"monocrit": MI, "depth": 3}),
            ((Z, 3, "maxclust_monocrit"), {"monocrit": MI.view(np.ma.MaskedArray)}),
        ]
        stock = []
        for a, k in calls:
            stock.append(H.fcluster(*a, **k))
        bad_calls = [((Z[:, :3], 3, "maxclust_monocrit"), {"monocrit": MI}),     # invalid Z
                     ((Z, 3, "maxclust_monocrit"), {}),                          # monocrit missing
                     ((Z, 3, "no-such-criterion"), {}),
                     ((Z, 3, "maxclust_monocrit"), {"monocrit": MI, "extra": 1})]
        stock_err = []
        for a, k in bad_calls:
            with self.assertRaises(Exception) as cm:
                H.fcluster(*a, **k)
            stock_err.append((type(cm.exception), str(cm.exception)))
        with knownwrong.enabled(PID):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                got = [H.fcluster(*a, **k) for a, k in calls]
            for (a, k), (et, msg) in zip(bad_calls, stock_err):
                with self.assertRaises(Exception) as cm:
                    H.fcluster(*a, **k)
                self.assertIs(type(cm.exception), et)
                self.assertEqual(str(cm.exception), msg)
            st = core.active()[PID]
        self.assertEqual(w, [])
        for s, g in zip(stock, got):
            self.assertIs(type(s), type(g))
            self.assertEqual(s.dtype, g.dtype)
            self.assertTrue(np.array_equal(s, g))
        # one bad call (unknown keyword) does not bind to stock's signature: the core sends it straight to stock
        self.assertEqual(st, {"replaced": 0, "fallback": len(calls) + len(bad_calls), "unbound": 1})
        p = core.get(PID)
        self.assertEqual(p.guard(Z, 3, "maxclust_monocrit", monocrit=nonmono)[0], False)
        self.assertIn("monotone", p.guard(Z, 3, "maxclust_monocrit", monocrit=nonmono)[1])

    def test_one_row_linkage_guard_never_raises(self):
        """Hostile-check case: scipy validates nothing on a one-row Z; the old guard raised IndexError."""
        import numpy as np
        from scipy.cluster import hierarchy as H
        p = core.get(PID)
        for z in ([[3.0, 0.0, 1.0, 2.0]], [[5.0, 7.0, 1.0, 2.0]], [[1e300, 0.0, 1.0, 2.0]], [[2.0, 0.0, 1.0, 2.0]],
                  [[0.0, 1.0, 1.0, 2.0]]):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                ok, why = p.guard(np.array(z), 1, "maxclust_monocrit", monocrit=np.array([0.0]))
            self.assertIs(ok, False, z)
            self.assertNotIn("guard error", why)
            self.assertEqual(w, [], z)
        # through the wrapper: these two do not make stock read out of bounds, so stock's answer is stable
        for z in ([[2.0, 0.0, 1.0, 2.0]], [[0.0, 1.0, 1.0, 2.0]]):
            Z1, m1 = np.array(z), np.array([0.0])
            s = H.fcluster(Z1, 1, "maxclust_monocrit", monocrit=m1)
            with knownwrong.enabled(PID):
                g = H.fcluster(Z1, 1, "maxclust_monocrit", monocrit=m1)
                self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": 1})
            self.assertEqual(s.dtype, g.dtype)
            self.assertTrue(np.array_equal(s, g))

    def test_fractional_child_index_goes_to_stock(self):
        """Hostile-check case: child 4.5 passes is_valid_linkage, the compiled code truncates it (not a tree)."""
        import numpy as np
        from scipy.cluster import hierarchy as H
        Z = np.array([[1, 2, .23, 2], [0, 4.5, 1.51, 3], [3, 6, 2.06, 4], [4, 7, 2.23, 5]], dtype=np.float64)
        mc = np.array([-.828, .889, .889, .889])
        self.assertTrue(H.is_valid_linkage(Z))
        s = H.fcluster(Z, 3, "maxclust_monocrit", monocrit=mc)
        self.assertEqual(s.tolist(), [1, 0, 0, 3, 4])
        ok, why = core.get(PID).guard(Z, 3, "maxclust_monocrit", monocrit=mc)
        self.assertIs(ok, False)
        self.assertIn("whole number", why)
        with knownwrong.enabled(PID):
            g = H.fcluster(Z, 3, "maxclust_monocrit", monocrit=mc)
        self.assertEqual(g.tolist(), s.tolist())
        # a real tree with one child moved by 1e-9 is refused too
        Zr, MI = _minimal()
        Zr = Zr.copy()
        Zr[2, 0] += 1e-9
        self.assertIs(core.get(PID).guard(Zr, 3, "maxclust_monocrit", monocrit=MI)[0], False)

    def test_guard_error_returns_false(self):
        import numpy as np
        from knownwrong.patches import scipy_fcluster_monocrit as mod
        Z, MI = _minimal()

        def boom(*a, **k):
            raise RuntimeError("probe")
        saved = mod._guard_checks
        mod._guard_checks = boom
        try:
            ok, why = core.get(PID).guard(Z, 3, "maxclust_monocrit", monocrit=MI)
        finally:
            mod._guard_checks = saved
        self.assertIs(ok, False)
        self.assertTrue(why.startswith("guard error: RuntimeError"), why)
        self.assertIs(core.get(PID).guard(Z, np.int64(3), "maxclust_monocrit", monocrit=MI)[0], True)

    def test_invalid_tree_shaped_linkage_raises_stock_error(self):
        """Distances and counts are validated by the stock call the replacement makes first: same error as stock."""
        import numpy as np
        from scipy.cluster import hierarchy as H
        Z, MI = _minimal()
        for col, val in ((2, -1.0), (3, 99.0)):
            Zb = Z.copy()
            Zb[1, col] = val
            with self.assertRaises(Exception) as c0:
                H.fcluster(Zb, 3, "maxclust_monocrit", monocrit=MI)
            ev0 = core.events(PID)
            with knownwrong.enabled(PID):
                with self.assertRaises(Exception) as c1:
                    H.fcluster(Zb, 3, "maxclust_monocrit", monocrit=MI)
                # the replacement's own stock call raised; the core ran stock again: same type, so it propagates
                self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": 0, "replacement_raised_like_stock": 1})
            self.assertEqual(core.events(PID), ev0)                         # nothing recorded
            self.assertIs(type(c1.exception), type(c0.exception))
            self.assertEqual(str(c1.exception), str(c0.exception))

    def test_stock_helper_uses_the_captured_stock(self):
        """Rule (c): while active, _stock() is core.stock_callable(PID), not the live name; inactive, the live name."""
        import scipy.cluster.hierarchy._hierarchy_impl as impl
        from knownwrong.patches import scipy_fcluster_monocrit as mod
        stock = impl.fcluster
        self.assertIs(mod._stock(), stock)
        with knownwrong.enabled(PID):
            self.assertIsNot(impl.fcluster, stock)
            self.assertIs(core.stock_callable(PID), stock)
            self.assertIs(mod._stock(), stock)
        self.assertIs(mod._stock(), stock)

    def test_spy_on_enabled_target_calls_stock_once(self):
        """Hostile-check case: a mock spy put on top of the enabled target was called back by the replacement
        (recursion, 196 'replaced' for one call). Now one call is one spy call and one 'replaced'."""
        from unittest import mock
        import scipy.cluster.hierarchy._hierarchy_impl as _hierarchy_impl
        from knownwrong.patches.scipy_fcluster_monocrit import oracle, _canon
        Z, MI = _minimal()
        _, part = oracle(Z, MI, 3)
        ev0 = core.events(PID)
        with knownwrong.enabled(PID):
            with mock.patch.object(_hierarchy_impl, "fcluster", wraps=_hierarchy_impl.fcluster) as spy:
                got = _hierarchy_impl.fcluster(Z, 3, "maxclust_monocrit", monocrit=MI)
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(core.stats(PID)["replaced"], 1)
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
            self.assertEqual(core.events(PID), ev0)                         # no replacement error recorded
            self.assertEqual(tuple(_canon(got).tolist()), part)
            # a plain tracer function on top: called once as well
            inner, seen = _hierarchy_impl.fcluster, []

            def tracer(*a, **k):
                seen.append(1)
                return inner(*a, **k)
            _hierarchy_impl.fcluster = tracer
            try:
                got2 = _hierarchy_impl.fcluster(Z, 3, "maxclust_monocrit", monocrit=MI)
            finally:
                _hierarchy_impl.fcluster = inner
            self.assertEqual(len(seen), 1)
            self.assertEqual(core.active()[PID], {"replaced": 2, "fallback": 0})
            self.assertEqual(got2.tolist(), got.tolist())

    def test_shadow_mode_with_spy(self):
        """Shadow mode returns stock's array; the replacement's stock call does not reach a spy on top."""
        import json
        import os
        import tempfile
        import numpy as np
        from unittest import mock
        import scipy.cluster.hierarchy._hierarchy_impl as _hierarchy_impl
        from scipy.cluster import hierarchy as H
        from knownwrong.shadow import shadow
        Z, MI = _minimal()
        s = H.fcluster(Z, 3, "maxclust_monocrit", monocrit=MI)
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                with mock.patch.object(_hierarchy_impl, "fcluster", wraps=_hierarchy_impl.fcluster) as spy:
                    got = _hierarchy_impl.fcluster(Z, 3, "maxclust_monocrit", monocrit=MI)
                self.assertEqual(spy.call_count, 1)
            with open(led, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f]
        finally:
            os.remove(led)
        self.assertTrue(np.array_equal(got, s))
        self.assertEqual(len(lines), 1)
        self.assertIs(lines[0]["same"], False)                              # stock is wrong on this call
        self.assertNotIn("replacement_error", lines[0])

    def test_bench_workloads(self):
        """Bench covers a tiny, an ordinary and a large call inside the guard and calls that fall back to stock."""
        import numpy as np
        from scipy.cluster import hierarchy as H
        p = core.get(PID)
        wl = p.bench()
        names = [w[0] for w in wl]
        for prefix in ("tiny", "ordinary", "large", "falls back: criterion='maxclust' as keyword"):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        stock_out = [H.fcluster(*a, **k) for _, a, k in wl]
        with knownwrong.enabled(PID):
            got = [H.fcluster(*a, **k) for _, a, k in wl]
            st = core.active()[PID]
        n_fb = sum(n.startswith("falls back") for n in names)
        self.assertEqual(st, {"replaced": len(wl) - n_fb, "fallback": n_fb})
        for (name, a, k), s, g in zip(wl, stock_out, got):
            self.assertEqual(p.guard(*a, **k)[0], not name.startswith("falls back"), name)
            if name.startswith("falls back"):
                self.assertTrue(np.array_equal(s, g), name)
            p.report(s, g, a, k)

    def test_replacement_calls_stock_once(self):
        """One stock call per patched call."""
        from knownwrong.patches import scipy_fcluster_monocrit as mod
        Z, MI = _minimal()
        real = mod._stock()
        n_calls = []

        def counting(*a, **k):
            n_calls.append(1)
            return real(*a, **k)
        saved = mod._stock
        mod._stock = lambda: counting
        try:
            out = mod.replacement(Z, 3, "maxclust_monocrit", monocrit=MI)
        finally:
            mod._stock = saved
        self.assertEqual(len(n_calls), 1)
        self.assertEqual(len(set(out.tolist())), 3)

    def test_t_of_a_subclass_goes_to_stock(self):
        """Rule (d): t whose type is a subclass of int or np.int64 goes to stock. Its __int__ and __getattribute__
        run exactly as often as in stock, enabled and in shadow mode, and the call counts as fallback."""
        import os
        import tempfile
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.shadow import shadow
        Z, MI = _minimal()
        seen = []

        class WarnInt(int):
            def __int__(self):
                seen.append("int")
                warnings.warn("WarnInt.__int__ ran", UserWarning)
                return int.__int__(self)

        class NpWarnInt(np.int64):
            def __int__(self):
                seen.append("int")
                warnings.warn("NpWarnInt.__int__ ran", UserWarning)
                return np.int64.__int__(self)

        class GetattrInt(int):
            def __getattribute__(self, name):
                seen.append("getattr")
                return int.__getattribute__(self, name)

        def run(t):
            del seen[:]
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                out = H.fcluster(Z, t, "maxclust_monocrit", monocrit=MI)
            return out, [str(x.message) for x in w], list(seen)

        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            for t in (WarnInt(3), NpWarnInt(3), GetattrInt(3)):
                s, s_w, s_seen = run(t)
                with knownwrong.enabled(PID):
                    g, g_w, g_seen = run(t)
                    self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": 1}, type(t).__name__)
                with shadow([PID], led):
                    h, h_w, h_seen = run(t)
                    self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": 1}, type(t).__name__)
                for out, w, sn in ((g, g_w, g_seen), (h, h_w, h_seen)):
                    self.assertEqual(w, s_w, type(t).__name__)
                    self.assertEqual(sn, s_seen, type(t).__name__)
                    self.assertIs(type(out), type(s))
                    self.assertEqual(out.dtype, s.dtype)
                    self.assertTrue(np.array_equal(out, s))
                if not isinstance(t, GetattrInt):
                    self.assertEqual(len(s_w), 1, type(t).__name__)            # stock itself warns once here
                ok, why = core.get(PID).guard(Z, t, "maxclust_monocrit", monocrit=MI)
                self.assertIs(ok, False)
        finally:
            os.remove(led)
        # exact numpy integer scalar types are still inside the guard
        for t in (3, np.int64(3), np.int32(3), np.uint8(3), np.intc(3), np.uint64(3)):
            self.assertIs(core.get(PID).guard(Z, t, "maxclust_monocrit", monocrit=MI)[0], True, type(t))

    def test_exact_restore_after_disable(self):
        import scipy.cluster.hierarchy as H
        import scipy.cluster.hierarchy._hierarchy_impl as impl
        s1, s2 = H.fcluster, impl.fcluster
        self.assertIs(s1, s2)
        knownwrong.enable(PID)
        self.assertIs(H.fcluster, impl.fcluster)
        self.assertIsNot(impl.fcluster, s2)
        self.assertEqual(impl.fcluster.__forge_layer__, PID)
        knownwrong.disable(PID)
        self.assertIs(H.fcluster, s1)
        self.assertIs(impl.fcluster, s2)
        self.assertIn("fcluster", impl.__dict__)
        self.assertNotIn(PID, core.active())


if __name__ == "__main__":
    unittest.main()
