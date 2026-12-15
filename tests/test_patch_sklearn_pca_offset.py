"""Certificate of the sklearn-pca-offset patch, the fixed fit, identity with stock where stock is right, the guard
fall-backs, shadow mode and exact restore."""
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "sklearn-pca-offset"


def _minimal():
    from knownwrong.patches.sklearn_pca_offset import minimal_X
    return minimal_X()


def _state(est):
    from knownwrong.patches.sklearn_pca_offset import fitted_state
    return fitted_state(est)


class TestSklearnPcaOffset(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_opt_in_and_which_fits_pay_the_second_computation(self):
        """Core check 14: a fit inside the guard costs many times the stock fit, so the patch is opt-in. The
        limits say when the rounding bound can no longer send a call to stock."""
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches import sklearn_pca_offset as P
        self.assertTrue(core.get(PID).opt_in)
        self.assertNotIn(PID, [k for k, q in core.patches().items() if not q.opt_in])   # enable() leaves it out
        self.assertIn("That cost is why the patch is opt-in", core.get(PID).limits)
        _, npc = P._mods()
        est = PCA()
        est._fit_svd_solver = P.SOLVER
        r = np.random.default_rng(1)
        small = r.standard_normal((2000, 10))          # centred; (n + p + 10) * p = 20,200
        large = r.standard_normal((30000, 10))         # centred; (n + p + 10) * p = 300,200
        self.assertEqual(P.guard(est, small, 10, npc, False)[1][:14], "rounding bound")
        self.assertEqual(P.guard(est, large, 10, npc, False), (True, ""))

    def test_enabled_fit_is_right_where_stock_is_wrong(self):
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import exact_eigenvalues, oracle_says_off, same_state, same_value
        X = _minimal()
        X0 = X.copy()
        ex = exact_eigenvalues(X)
        stock = PCA().fit(X)
        self.assertTrue(oracle_says_off(stock.explained_variance_, ex))           # the fault
        self.assertEqual(stock.explained_variance_[1], 0.0)
        full = PCA(svd_solver="full").fit(X)
        with knownwrong.enabled(PID):
            for kw in ({}, {"svd_solver": "covariance_eigh"}, {"copy": False}, {"whiten": True}):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    got = PCA(**kw).fit(X)
                    ft = PCA(**kw).fit_transform(X)
                self.assertEqual(w, [])
                self.assertFalse(oracle_says_off(got.explained_variance_, ex), kw)
                self.assertEqual(got._fit_svd_solver, "covariance_eigh")
                # (stock 'full' with copy=False centres its input in place: the reference gets a copy)
                ref = PCA(svd_solver="full", **{k: v for k, v in kw.items() if k != "svd_solver"}).fit(X.copy())
                self.assertTrue(same_state(_state(got), _state(ref), skip=("_fit_svd_solver",)), kw)
                self.assertTrue(same_value(ft, ref.transform(X)), kw)
                self.assertTrue(np.array_equal(X, X0))                            # X unchanged, also with copy=False
            # the four 'full' reference fits reach _fit_full too and go to stock (solver is not covariance_eigh)
            self.assertEqual(core.active()[PID], {"replaced": 8, "fallback": 4})
        self.assertTrue(np.allclose(got.explained_variance_, ex, rtol=1e-9))
        self.assertTrue(np.allclose(full.explained_variance_, ex, rtol=1e-9))

    def test_sklearn_internal_pca_fits_are_patched(self):
        """TSNE(init='pca') and NeighborhoodComponentsAnalysis(init='pca') fit a default PCA: they reach the patch."""
        import numpy as np
        from sklearn.manifold import TSNE
        from sklearn.neighbors import NeighborhoodComponentsAnalysis
        rng = np.random.default_rng(5)
        X = rng.standard_normal((60, 3)) * [3, 1, 0.5] + 1e8
        y = np.arange(60) % 3
        with knownwrong.enabled(PID):
            TSNE(n_components=2, init="pca", perplexity=5, max_iter=250, random_state=0).fit_transform(X)
            self.assertEqual(core.stats(PID)["replaced"], 1)
            NeighborhoodComponentsAnalysis(n_components=2, init="pca", max_iter=1, random_state=0).fit(X, y)
            self.assertEqual(core.stats(PID)["replaced"], 2)

    def test_identical_to_stock_where_stock_is_right(self):
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import exact_eigenvalues, oracle_says_off, same_state, same_value
        rng = np.random.default_rng(11)
        cases = []
        for k in range(300):
            p = 1 + k % 4
            X = rng.standard_normal((10 * p + k % 40, p)) * rng.choice([1.0, 10.0], p) + \
                [0.0, 1e2, 1e3, 1e4, 1e5][k % 5] * (1 + rng.random(p))
            kw = [{}, {"n_components": 0.8}, {"n_components": "mle"} if p > 1 else {}, {"whiten": True}][k % 4]
            cases.append((X, kw))
        stock = [(_state(PCA(**kw).fit(X)), PCA(**kw).fit_transform(X)) for X, kw in cases]
        with knownwrong.enabled(PID):
            got = [(_state(PCA(**kw).fit(X)), PCA(**kw).fit_transform(X)) for X, kw in cases]
            st = core.active()[PID]
        right = 0
        for (X, kw), (ss, sf), (gs, gf) in zip(cases, stock, got):
            if not oracle_says_off(PCA().fit(X).explained_variance_, exact_eigenvalues(X)):
                right += 1
                self.assertTrue(same_state(ss, gs), kw)
                self.assertTrue(same_value(sf, gf), kw)
        self.assertGreater(right, 250)
        self.assertGreater(st["replaced"], 0)            # some of them went through the replacement (stock kept)

    def test_guard_fallbacks_go_to_stock_unchanged(self):
        import numpy as np
        import scipy.sparse as sp
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import same_state

        class MyPCA(PCA):
            pass
        X = _minimal()
        centred = X - X.mean(axis=0)
        calls = [
            (lambda: PCA(), X.astype(np.float32)),                      # float32
            (lambda: PCA(svd_solver="full"), X),
            (lambda: PCA(n_components=1, svd_solver="randomized", random_state=0), X),
            (lambda: PCA(n_components=1, svd_solver="arpack", random_state=0), X),
            (lambda: PCA(), X[:15]),                                    # wide-ish: auto picks 'full'
            (lambda: PCA(), centred),                                   # rounding bound: stock is right
            (lambda: MyPCA(), X),                                       # subclass
            (lambda: PCA(n_components=1, svd_solver="arpack", random_state=0), sp.csr_array(X)),
            (lambda: PCA(), np.full((40, 2), 1e8)),                     # every column constant
        ]
        stock = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for make, A in calls:
                stock.append(_state(make().fit(A)))
            with knownwrong.enabled(PID):
                got = [_state(make().fit(A)) for make, A in calls]
                st = core.active()[PID]
        for s, g in zip(stock, got):
            self.assertTrue(same_state(s, g))
        # float32, centred, subclass and constant reach _fit_full with covariance_eigh or full and go to stock;
        # randomized / arpack never reach _fit_full
        self.assertEqual(st["replaced"], 0)
        p = core.get(PID)
        from knownwrong.patches.sklearn_pca_offset import _mods
        _, npc = _mods()
        est = PCA()
        est._fit_svd_solver = "covariance_eigh"
        ok, why = p.guard(est, centred, 2, npc, False)
        self.assertIs(ok, False)
        self.assertTrue(why.startswith("rounding bound"), why)
        self.assertIs(p.guard(est, X, 2, npc, False)[0], True)
        self.assertIs(p.guard(est, X, np.int64(1), npc, False)[0], True)
        self.assertIs(p.guard(est, X, 0.5, npc, False)[0], True)
        self.assertIs(p.guard(est, X, "mle", npc, False)[0], True)
        for nc in (True, 3, -1, 1.0, np.float32(0.5), "auto", None):
            self.assertIs(p.guard(est, X, nc, npc, False)[0], False, nc)
        far = np.random.default_rng(1).standard_normal((40, 2)) * 1e-3 + 3e9      # offset 3e12 times the spread
        self.assertIs(p.guard(est, far, 2, npc, False)[0], False)
        # longdouble compares equal to float64 on Windows; it goes to stock (stock's eigh raises TypeError on it)
        self.assertIs(p.guard(est, X.astype(np.longdouble), 2, npc, False)[0], False)

    def test_longdouble_goes_to_stock_once(self):
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import _record, fitted_state
        X = _minimal().astype(np.longdouble)
        s = _record(lambda: fitted_state(PCA(svd_solver="covariance_eigh").fit(X)))
        with knownwrong.enabled(PID):
            g = _record(lambda: fitted_state(PCA(svd_solver="covariance_eigh").fit(X)))
            st = core.stats(PID)
        self.assertEqual(g[1:], s[1:])
        self.assertEqual((st["replaced"], st["replacement_raised_like_stock"]), (0, 0))

    def test_odd_inputs_guard_never_raises(self):
        from knownwrong.patches.sklearn_pca_offset import _odd_guard_calls
        p = core.get(PID)
        for a in _odd_guard_calls():
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                ok, why = p.guard(*a)
            self.assertIs(ok, False, why)
            self.assertNotIn("guard error", why)
            self.assertEqual(w, [])

    def test_guard_error_returns_false(self):
        from sklearn.decomposition import PCA
        from knownwrong.patches import sklearn_pca_offset as mod
        _, npc = mod._mods()
        est = PCA()
        est._fit_svd_solver = "covariance_eigh"
        X = _minimal()

        def boom(*a, **k):
            raise RuntimeError("probe")
        saved = mod._guard_checks
        mod._guard_checks = boom
        try:
            ok, why = core.get(PID).guard(est, X, 2, npc, False)
        finally:
            mod._guard_checks = saved
        self.assertIs(ok, False)
        self.assertTrue(why.startswith("guard error: RuntimeError"), why)
        self.assertIs(core.get(PID).guard(est, X, 2, npc, False)[0], True)

    def test_stock_helper_uses_the_captured_stock(self):
        import sklearn.decomposition._pca as M
        from knownwrong.patches import sklearn_pca_offset as mod
        stock = M.PCA.__dict__["_fit_full"]
        self.assertIs(mod._stock(), stock)
        with knownwrong.enabled(PID):
            self.assertIsNot(M.PCA.__dict__["_fit_full"], stock)
            self.assertIs(core.stock_callable(PID), stock)
            self.assertIs(mod._stock(), stock)
        self.assertIs(mod._stock(), stock)

    def test_shadow_mode_returns_stock(self):
        import json
        import os
        import tempfile
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import same_state, same_value
        from knownwrong.shadow import shadow
        X = _minimal()
        kept = np.random.default_rng(2).standard_normal((300, 3)) + 1e3      # inside the guard, stock kept
        const = np.full((30, 2), 1e8)                                        # stock warns (0/0), goes to stock
        s1, s2 = _state(PCA().fit(X)), _state(PCA().fit(kept))
        with warnings.catch_warnings(record=True) as w0:
            warnings.simplefilter("always")
            s3 = _state(PCA().fit(const))
        sf = PCA().fit_transform(X)
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                g1, g2 = _state(PCA().fit(X)), _state(PCA().fit(kept))
                with warnings.catch_warnings(record=True) as w1:
                    warnings.simplefilter("always")
                    g3 = _state(PCA().fit(const))
                gf = PCA().fit_transform(X)
                st = core.active()[PID]
            with open(led, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f]
        finally:
            os.remove(led)
        self.assertTrue(same_state(s1, g1) and same_state(s2, g2) and same_state(s3, g3))
        self.assertTrue(same_value(sf, gf))
        self.assertEqual([(x.category, str(x.message)) for x in w1], [(x.category, str(x.message)) for x in w0])
        self.assertEqual(len(lines), 4)
        self.assertIs(lines[0]["same"], False)                              # stock is wrong on the minimal example
        self.assertIs(lines[1]["same"], True)                               # kept: stock's own answer
        self.assertIn("guard", lines[2])
        self.assertIs(lines[3]["same"], False)
        self.assertEqual(st, {"replaced": 3, "fallback": 1})

    def test_bench_workloads(self):
        p = core.get(PID)
        wl = p.bench()
        names = [w[0] for w in wl]
        for prefix in ("tiny", "ordinary", "large", "falls back"):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        for name, a, k in wl:
            self.assertEqual(p.guard(*a, **k)[0], not name.startswith("falls back"), name)
        from knownwrong.patches.sklearn_pca_offset import _stock
        tiny = wl[0]
        s_out = _stock()(*tiny[1], **tiny[2])
        with knownwrong.enabled(PID):
            g_out = core._ACTIVE[PID].inner(*tiny[1], **tiny[2])
        self.assertFalse(p.equal(s_out, g_out, tiny[1], tiny[2]))           # stock wrong there: replaced

    def test_tie_case_full_fails_stock_kept(self):
        """Hostile check 1, case 2964: inside the guard, stock off, 'full' raises in 'mle': stock's own result."""
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import (_record, exact_eigenvalues, fitted_state, oracle_says_off,
                                                            same_state, same_value, tie_case)
        X, kw = tie_case()
        X0 = X.copy()
        Xf = np.array(X, dtype=np.float64)
        self.assertTrue(oracle_says_off(_record(lambda: PCA(svd_solver="covariance_eigh").fit(X))[0]
                                        .explained_variance_, exact_eigenvalues(Xf)))
        self.assertIsNotNone(_record(lambda: PCA(n_components="mle", svd_solver="full").fit(Xf))[1])
        s = _record(lambda: fitted_state(PCA(**kw).fit(X)))
        sf = _record(lambda: PCA(**kw).fit_transform(X))
        with knownwrong.enabled(PID):
            g = _record(lambda: fitted_state(PCA(**kw).fit(X)))
            gf = _record(lambda: PCA(**kw).fit_transform(X))
            st = core.active()[PID]
        self.assertEqual(st["replaced"], 2)                                 # inside the guard
        self.assertEqual(g[1:], s[1:])                                      # same error and warnings
        self.assertEqual(gf[1:], sf[1:])
        self.assertTrue(s[1] is not None or same_state(g[0], s[0]))
        self.assertTrue(sf[1] is not None or same_value(gf[0], sf[0]))
        self.assertTrue(np.array_equal(X, X0))

    def test_converted_inputs_are_fixed(self):
        """Lists, integer, big-endian and ndarray-subclass inputs (np.memmap too) become native float64 in
        scikit-learn's validation and are fixed: the 'full' answer, no warning."""
        import os
        import tempfile
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import (converted_inputs, exact_eigenvalues, oracle_says_off,
                                                            same_state, same_value)
        X = _minimal()
        d = tempfile.mkdtemp()
        path = os.path.join(d, "x.dat")
        mm = np.memmap(path, dtype=np.float64, mode="w+", shape=X.shape)
        mm[:] = X
        mm.flush()
        try:
            for label, A in converted_inputs(X) + [("memmap", mm)]:
                Af = np.array(A, dtype=np.float64)
                self.assertTrue(oracle_says_off(PCA().fit(A).explained_variance_, exact_eigenvalues(Af)), label)
                ref = PCA(svd_solver="full").fit(Af)
                with knownwrong.enabled(PID):
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        got = PCA().fit(A)
                        ft = PCA().fit_transform(A)
                    self.assertEqual(core.active()[PID]["replaced"], 2, label)
                self.assertEqual(w, [], label)
                self.assertTrue(same_state(_state(got), _state(ref), skip=("_fit_svd_solver",)), label)
                self.assertTrue(same_value(ft, ref.transform(Af)), label)
        finally:
            A = Af = None
            del mm
            os.remove(path)
            os.rmdir(d)

    def test_text_after_hostile_check_1(self):
        p = core.get(PID)
        self.assertNotIn("subclasses of PCA or ndarray", p.limits)
        self.assertIn("subclasses of PCA; X is first converted by scikit-learn, so lists, integer, big-endian and "
                      "ndarray-subclass inputs such as np.memmap that become a native float64 ndarray are covered",
                      p.limits)
        self.assertNotIn("Inputs that are not of exact plain types go to stock.", p.limits)
        self.assertIn("Arguments of PCA._fit_full that are not of exact plain types go to stock.", p.limits)
        self.assertIn("the fit sets what svd_solver='full' sets, unless that 'full' computation fails or is not "
                      "finite (then stock's result is kept, still wrong)", p.claim)

    def test_text_after_hostile_check_2(self):
        p = core.get(PID)
        self.assertIn("finite with 1e-100 <= max|X| <= 1e100, a total variance (sum of the column variances) of at "
                      "least 1e-200,", p.claim)
        self.assertIn("Stock also runs, and stays wrong where it is wrong, when every column is constant, when the "
                      "total variance (sum of the column variances) is below 1e-200, and when the squared column "
                      "means sum to more than 1e18 times the total variance divided by n_features", p.limits)
        self.assertIn("raises a math domain error on data it gets wrong and the 'full' fit succeeds, the enabled fit "
                      "returns the 'full' answer instead.", p.limits)
        self.assertNotIn("data it gets wrong, the enabled fit", p.limits)
        self.assertEqual(p.notes, "When the PCA fit that TSNE(init='pca') or NeighborhoodComponentsAnalysis("
                                  "init='pca') makes itself takes the 'covariance_eigh' solver, it reaches "
                                  "PCA._fit_full and gets the fix. No warning is added.")
        from knownwrong.patches import sklearn_pca_offset as mod
        self.assertIn("1e-200", mod.__doc__)

    def test_tiny_total_variance_goes_to_stock(self):
        """Hostile check 2: max|X| inside 1e-100..1e100 but total variance below 1e-200: stock (wrong) is kept."""
        import numpy as np
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import (_mods, _record, exact_eigenvalues, oracle_says_off,
                                                            same_state, same_value, tiny_spread_X)
        X = tiny_spread_X()
        self.assertTrue(1e-100 <= float(np.abs(X).max()) <= 1e100)
        self.assertTrue(oracle_says_off(PCA().fit(X).explained_variance_, exact_eigenvalues(X)))
        _, npc = _mods()
        est = PCA()
        est._fit_svd_solver = "covariance_eigh"
        ok, why = core.get(PID).guard(est, X, 2, npc, False)
        self.assertIs(ok, False)
        self.assertIn("spread too small", why)
        s = _record(lambda: (_state(PCA().fit(X)), PCA().fit_transform(X)))
        with knownwrong.enabled(PID):
            g = _record(lambda: (_state(PCA().fit(X)), PCA().fit_transform(X)))
            st = core.active()[PID]
        self.assertEqual(st, {"replaced": 0, "fallback": 2})
        self.assertEqual(g[1:], s[1:])
        self.assertTrue(same_state(g[0][0], s[0][0]) and same_value(g[0][1], s[0][1]))

    def test_mle_stock_and_full_raise(self):
        """Hostile check 2: inside the guard, stock off, stock's and 'full''s 'mle' both raise: stock's error."""
        from sklearn.decomposition import PCA
        from knownwrong.patches.sklearn_pca_offset import (_mods, _record, exact_eigenvalues, mle_both_raise_X,
                                                            oracle_says_off)
        for reps in (36, 43, 50):
            X = mle_both_raise_X(reps)
            self.assertTrue(oracle_says_off(PCA().fit(X).explained_variance_, exact_eigenvalues(X)))
            self.assertIsNotNone(_record(lambda: PCA(n_components="mle", svd_solver="full").fit(X))[1])
            _, npc = _mods()
            est = PCA()
            est._fit_svd_solver = "covariance_eigh"
            self.assertIs(core.get(PID).guard(est, X, "mle", npc, False)[0], True)
            s = _record(lambda: PCA(n_components="mle").fit(X))
            self.assertIsNotNone(s[1])
            with knownwrong.enabled(PID):
                g = _record(lambda: PCA(n_components="mle").fit(X))
                st = core.stats(PID)
            self.assertEqual(g[1:], s[1:])
            self.assertEqual(st["replacement_raised_like_stock"], 1)

    def test_exact_restore_after_disable(self):
        import sklearn.decomposition._pca as M
        from sklearn.decomposition import PCA
        stock = M.PCA.__dict__["_fit_full"]
        knownwrong.enable(PID)
        self.assertIsNot(M.PCA.__dict__["_fit_full"], stock)
        self.assertEqual(M.PCA.__dict__["_fit_full"].__forge_layer__, PID)
        knownwrong.disable(PID)
        self.assertIs(M.PCA.__dict__["_fit_full"], stock)
        self.assertIs(PCA._fit_full, stock)
        self.assertNotIn(PID, core.active())


if __name__ == "__main__":
    unittest.main()
