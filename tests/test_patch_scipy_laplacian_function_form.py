"""Certificate of the scipy-laplacian-function-form patch, plus enabled behaviour, identity with stock, guard
fall-backs and exact restore."""
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "scipy-laplacian-function-form"


class TestScipyLaplacianFunctionForm(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        from scipy.sparse.linalg import eigsh
        A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
        x = np.array([1.0, 2.0, 3.0])
        self.assertEqual(np.shape(csgraph.laplacian(A, form="function")(x)), (3, 3))       # stock: wrong
        with self.assertRaises(ValueError):
            csgraph.laplacian(A, form="lo") @ x                                              # stock: raises
        with knownwrong.enabled(PID):
            f = csgraph.laplacian(A, form="function")
            self.assertEqual(f(x).tolist(), [-1.0, 0.0, 1.0])
            lo = csgraph.laplacian(A, form="lo")
            self.assertEqual((lo @ x).tolist(), [-1.0, 0.0, 1.0])
            self.assertEqual(lo.matvec(x).tolist(), [-1.0, 0.0, 1.0])
            # every option agrees with the array form, dense and sparse
            G = np.random.default_rng(3).integers(0, 4, (9, 9)).astype(float)
            v = np.arange(9.0) - 4
            for normed in (False, True):
                for sym in (False, True):
                    for out in (False, True):
                        kw = dict(normed=normed, symmetrized=sym, use_out_degree=out)
                        ref = csgraph.laplacian(G, **kw) @ v
                        for g in (G, sp.csr_array(G)):
                            np.testing.assert_allclose(csgraph.laplacian(g, form="function", **kw)(v), ref,
                                                       rtol=1e-13, atol=1e-13)
                            np.testing.assert_allclose(csgraph.laplacian(g, form="lo", **kw) @ v, ref,
                                                       rtol=1e-13, atol=1e-13)
            # an eigensolver that calls matvec with 1-D vectors now works
            P = sp.diags_array([np.ones(29), np.ones(29)], offsets=[-1, 1]).tocsr()
            vals = eigsh(csgraph.laplacian(P, form="lo"), k=2, which="LA", return_eigenvectors=False)
            exact = 2 - 2 * np.cos(np.pi * np.arange(30) / 30)
            np.testing.assert_allclose(np.sort(vals), np.sort(exact)[-2:], rtol=1e-8)
            self.assertEqual(core.active()[PID]["replaced"], 2 + 8 * 4 + 1)

    def test_identity_with_stock_where_stock_is_right(self):
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        rng = np.random.default_rng(11)
        cases = []
        for t in range(60):
            n = 1 + t % 9
            G = rng.integers(0, 5, (n, n)).astype((np.float64, np.float32, np.int64, np.int32)[t % 4])
            g = G if t % 3 else sp.csr_matrix(G)
            kw = dict(normed=bool(t & 1), symmetrized=bool(t & 2), use_out_degree=bool(t & 4),
                      return_diag=bool(t & 8))
            X = rng.standard_normal((n, 1 + t % 3))
            cases.append((g, kw, X))

        def run():
            out = []
            for g, kw, X in cases:
                rf = csgraph.laplacian(g, form="function", **kw)
                rl = csgraph.laplacian(g, form="lo", **kw)
                rf, df = (rf if kw["return_diag"] else (rf, None))
                rl, dl = (rl if kw["return_diag"] else (rl, None))
                ra = csgraph.laplacian(g, **kw)
                ra = ra if kw["return_diag"] else (ra, None)
                out.append((rf(X), rl @ X, rl.matmat(X), df, dl, type(rl), rl.shape, rl.dtype) + tuple(ra))
            return out

        stock = run()
        with knownwrong.enabled(PID):
            new = run()
        for s, r in zip(stock, new):
            for a, b in zip(s, r):
                if isinstance(a, np.ndarray):
                    self.assertIs(type(a), type(b))
                    self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
                    self.assertTrue(np.array_equal(a, b))
                elif sp.issparse(a):
                    self.assertIs(type(a), type(b))
                    self.assertEqual((a != b).nnz, 0)
                else:
                    self.assertEqual(a, b)

    def test_guard_fallbacks_give_stock(self):
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        p = core.get(PID)
        A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
        x = np.array([1.0, 2.0, 3.0])
        outside = [
            ((A,), {}),                                              # form='array': not affected
            ((A.astype(complex),), {"form": "function"}),            # complex graph
            ((A.astype(bool),), {"form": "function"}),               # bool graph
            ((np.asmatrix(A),), {"form": "function"}),               # ndarray subclass
            ((A,), {"form": "function", "normed": 1}),               # non-bool option
            ((A,), {"form": "function", "dtype": np.complex128}),    # unusual dtype
            ((np.where(A == 1, np.nan, A),), {"form": "function"}),  # non-finite weights
            ((sp.lil_array(A),), {"form": "function"}),              # other sparse format
            ((A[:2],), {"form": "function"}),                        # not square
        ]
        for args, kw in outside:
            ok, why = p.guard(*args, **kw)
            self.assertFalse(ok, (args, kw))
            self.assertTrue(why)
        # extra keyword and missing argument: stock raises its own TypeError, unchanged
        stock_errs = []
        for call in (lambda: csgraph.laplacian(A, form="function", bogus=1), lambda: csgraph.laplacian()):
            try:
                call()
            except TypeError as e:
                stock_errs.append(str(e))
        with knownwrong.enabled(PID):
            for (args, kw) in outside:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        csgraph.laplacian(*args, **kw)
                    except Exception:
                        pass
            got = []
            for call in (lambda: csgraph.laplacian(A, form="function", bogus=1), lambda: csgraph.laplacian()):
                try:
                    call()
                except TypeError as e:
                    got.append(str(e))
            st = core.active()[PID]
            # inside the returned function: inputs outside the proof reach the stock lambda unchanged
            f = csgraph.laplacian(A, form="function")
            self.assertEqual(np.shape(f([1.0, 2.0, 3.0])), (3, 3))          # a list: stock behaviour
            self.assertEqual(np.shape(f(np.array([True, False, True]))), (3, 3))   # bool vector: stock behaviour
            with self.assertRaises(ValueError):
                f(np.ones(4))                                                # wrong length: stock error
        self.assertEqual(got, stock_errs)
        # hardened core (7 Dec 2026): the two calls that do not bind go straight to stock and are also counted
        # as 'unbound'
        self.assertEqual(st, {"replaced": 0, "fallback": len(outside) + 2, "unbound": 2})
        # the complex graph really is stock: same values as calling stock on it
        Cx = np.array([[0, 1 + 1j], [2, 0]])
        s = csgraph.laplacian(Cx, form="function", symmetrized=True)(np.eye(2))
        with knownwrong.enabled(PID):
            r = csgraph.laplacian(Cx, form="function", symmetrized=True)(np.eye(2))
        self.assertTrue(np.array_equal(s, r))

    def test_exact_restore_after_disable(self):
        import scipy.sparse.csgraph as C
        import scipy.sparse.csgraph._laplacian as L
        s1, s2 = C.laplacian, L.laplacian
        with knownwrong.enabled(PID):
            self.assertIs(C.laplacian, L.laplacian)
            self.assertIsNot(C.laplacian, s1)
            self.assertEqual(C.laplacian.__forge_layer__, PID)
        self.assertIs(C.laplacian, s1)
        self.assertIs(L.laplacian, s2)
        self.assertNotIn(PID, core.active())

    # ---------------------------------------------------------------- fix round (hostile check items)
    def test_square_row_batch_keeps_stock_bits(self):
        """Item 1: lo.matvec on a square (n, n) row batch goes to stock (stock can be right there)."""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        rng = np.random.default_rng(99)
        cases = []
        for trial in range(80):
            n = int(rng.integers(2, 9))
            A = rng.random((n, n)) * (rng.random((n, n)) < .7)
            A = A + A.T
            np.fill_diagonal(A, 0)
            cases.append((A if trial % 2 else sp.csr_array(A), dict(normed=True, symmetrized=bool(trial & 2)), n))
        stock = [csgraph.laplacian(g, form="lo", **kw).matvec(np.eye(n)) for g, kw, n in cases]
        with knownwrong.enabled(PID):
            new = [csgraph.laplacian(g, form="lo", **kw).matvec(np.eye(n)) for g, kw, n in cases]
            # a non-square row batch (stock raises there) is still fixed: rows come back as X @ L^T
            G = rng.random((5, 5))
            X = rng.standard_normal((3, 5))
            Y = csgraph.laplacian(G, form="lo", normed=True).matvec(X)
        for s, r in zip(stock, new):
            self.assertEqual((s.dtype, s.shape, s.tobytes()), (r.dtype, r.shape, np.ascontiguousarray(r).tobytes()))
        np.testing.assert_allclose(Y, X @ csgraph.laplacian(G, normed=True).T, rtol=1e-13, atol=1e-13)
        with self.assertRaises(ValueError):
            csgraph.laplacian(G, form="lo", normed=True).matvec(X)

    def test_overflow_goes_to_stock(self):
        """Item 2: int and float overflow is refused by the guard (degrees) or sent to stock (per vector)."""
        import numpy as np
        from scipy.sparse import csgraph
        p = core.get(PID)
        for G in (np.array([[0, 1e308], [1e308, 0]]), np.array([[0, 2 ** 62], [2 ** 62, 0]], np.int64),
                  np.array([[0, 2e38], [2e38, 0]], np.float32)):
            for form in ("function", "lo"):
                ok, why = p.guard(G, form=form, symmetrized=True)
                self.assertFalse(ok, (G, form))
                self.assertIn("overflow", why)
        cases = [(np.array([[0, 1e300], [1e300, 0]]), dict(symmetrized=True), np.array([1e10, 1e10])),
                 (np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.int32), {},
                  np.array([2 ** 31 - 1, -(2 ** 31 - 1), 2 ** 31 - 1], np.int32)),
                 (np.array([[0, 1], [1, 0]], np.int64), {}, np.array([2 ** 62, -2 ** 62], np.int64))]

        def run():
            out = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for G, kw, x in cases:
                    out.append(csgraph.laplacian(G, form="function", **kw)(x))
                    try:
                        csgraph.laplacian(G, form="lo", **kw) @ x
                        out.append("no error")
                    except ValueError as e:
                        out.append(str(e))
            return out
        stock = run()
        with knownwrong.enabled(PID):
            new = run()
            for G, kw, x in cases:
                self.assertTrue(p.guard(G, form="function", **kw)[0])     # graph fine, the vector goes to stock
        for s, r in zip(stock, new):
            if isinstance(s, str):
                self.assertEqual(s, r)
            else:
                self.assertEqual((s.dtype, s.shape, s.tobytes()), (r.dtype, r.shape, r.tobytes()))
        self.assertEqual(np.shape(new[0]), (2, 2))

    def test_dtype_instances_accepted(self):
        """Item 3: dtype= given as an np.dtype instance (numpy 2: Float64DType) that does not narrow is inside the
        domain; one that narrows the compute dtype is not (round 5)."""
        import numpy as np
        from scipy.sparse import csgraph
        from knownwrong.patches.scipy_laplacian_function_form import _SAFE_DTYPE_PAIRS
        p = core.get(PID)
        x = np.array([1.0, 2.0, 3.0])
        with knownwrong.enabled(PID):
            for gdt, dt in _SAFE_DTYPE_PAIRS:
                A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], gdt)
                dt = np.dtype(dt)
                self.assertTrue(p.guard(A, form="function", dtype=dt)[0], dt)
                self.assertEqual(csgraph.laplacian(A, form="function", dtype=dt)(x).tolist(), [-1.0, 0.0, 1.0])
                self.assertEqual((csgraph.laplacian(A, form="lo", dtype=dt) @ x).tolist(), [-1.0, 0.0, 1.0])
            A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
            for dt in ("complex128", "float32", "int64", "int32"):
                self.assertFalse(p.guard(A, form="function", dtype=np.dtype(dt))[0], dt)
            self.assertFalse(p.guard(A.astype(np.int64), form="lo", normed=True, dtype=np.int64)[0])
            self.assertEqual(core.active()[PID]["replaced"], 16)

    def test_guard_never_raises(self):
        import numpy as np
        p = core.get(PID)

        class Bad:
            @property
            def dtype(self):
                raise ZeroDivisionError("boom")
        ok, why = p.guard(np.zeros((2, 2)), form="function", dtype=Bad())
        self.assertFalse(ok)
        ok, why = p.guard(np.zeros((2, 2)), Bad(), form="function")      # normed= of a type that is not bool
        self.assertFalse(ok)
        # any exception inside the guard body becomes (False, "guard error: ...")
        import knownwrong.patches.scipy_laplacian_function_form as mod
        saved = mod._graph_bound

        def boom(*a):
            raise MemoryError("no room")
        mod._graph_bound = boom
        try:
            ok, why = p.guard(np.zeros((2, 2)), form="function")
        finally:
            mod._graph_bound = saved
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error:"), why)

    # ---------------------------------------------------------------- round 4 (third check)
    def test_shadow_mode_gives_stock_warnings_once(self):
        """Third check (a): in shadow mode the replacement re-runs stock's build; the caller must still see each of
        stock's build warnings once (cast warning of dtype=int32 on 1e20 weights; normed variants)."""
        import os
        import tempfile
        import numpy as np
        from scipy.sparse import csgraph
        from knownwrong.shadow import shadow
        G = np.array([[0, 1e20, 0], [1e20, 0, 1], [0, 1, 0]])
        cases = [dict(dtype=np.int32), dict(dtype=np.int32, normed=True, return_diag=True)]

        def run():
            out = []
            for kw in cases:
                for form in ("function", "lo"):
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        csgraph.laplacian(G, form=form, **kw)
                    out.append([(q.category, str(q.message)) for q in w])
            return out
        stock = run()
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                new = run()
                st = core.stats(PID)
        finally:
            os.remove(led)
        self.assertEqual([len(s) for s in stock], [1, 1, 1, 1])
        self.assertEqual(new, stock)
        # round 5: dtype=int32 narrows a float64 graph, so these calls now stay stock
        self.assertEqual((st["replaced"], st["fallback"]), (0, 4))

    def test_normed_negative_degree_goes_to_stock(self):
        """Third check (b): a normed graph with a negative degree is refused by the guard, so with a filter that
        makes the later cast warning an error the caller sees stock's sqrt warning once, not twice."""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        p = core.get(PID)
        G = np.array([[0, -2, 0], [1, 0, 1], [0, 1, 0]], float)

        def run():
            out = []
            for g in (G, sp.csr_array(G), sp.coo_array(G)):
                for form in ("function", "lo"):
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        warnings.filterwarnings("error", message="invalid value encountered in cast")
                        try:
                            csgraph.laplacian(g, form=form, normed=True, dtype=np.int32, return_diag=True)
                            r = "no error"
                        except RuntimeWarning as e:
                            r = str(e)
                    out.append((r, [(q.category, str(q.message)) for q in w]))
            return out
        stock = run()
        with knownwrong.enabled(PID):
            new = run()
            st = core.stats(PID)
        self.assertEqual(new, stock)
        self.assertEqual([len(w) for _, w in stock], [1] * 6)
        self.assertEqual((st["replaced"], st["fallback"]), (0, 6))
        for g in (G, sp.csr_array(G), sp.coo_array(G)):
            for sym in (False, True):
                ok, why = p.guard(g, form="lo", normed=True, symmetrized=sym)
                self.assertFalse(ok)
                self.assertIn("negative", why)
            self.assertTrue(p.guard(g, form="lo")[0])            # not normed: no sqrt, still fixed

    def test_normed_negative_weight_positive_degrees_still_fixed(self):
        """The negative-degree refusal does not take normed graphs with a negative weight but positive degrees out
        of the fixed domain. (Repair 5: a node with only a self loop, H below, is now sent to stock, as is every
        self loop larger than the node's other edges.)"""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        G = np.array([[0, 3, -1], [3, 0, 2], [-1, 2, 0]], float)
        H = np.array([[5, 0, 0], [0, 0, 1], [0, 1, 0]], float)          # node 0: only a self-loop
        x = np.array([1.0, -2.0, 0.5])
        for g in (H, sp.csr_array(H), sp.csc_array(H), sp.coo_array(H)):
            for sym in (False, True):
                self.assertFalse(core.get(PID).guard(g, form="lo", normed=True, symmetrized=sym)[0])
        with knownwrong.enabled(PID):
            for A in (G,):
                for g in (A, sp.csr_array(A), sp.csc_array(A), sp.coo_array(A)):
                    for sym in (False, True):
                        ref = csgraph.laplacian(A, normed=True, symmetrized=sym) @ x
                        np.testing.assert_allclose(csgraph.laplacian(g, form="function", normed=True,
                                                                     symmetrized=sym)(x), ref, rtol=1e-14, atol=1e-14)
                        np.testing.assert_allclose(csgraph.laplacian(g, form="lo", normed=True, symmetrized=sym) @ x,
                                                   ref, rtol=1e-14, atol=1e-14)
            self.assertEqual(core.active()[PID], {"replaced": 16, "fallback": 8})

    def test_guard_degree_check_matches_stock_sign(self):
        """Seeded: whenever the guard passes a normed graph, stock's own build gives no warning (no negative
        degree); refused normed graphs include every graph where stock's sqrt warns."""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        p = core.get(PID)
        rng = np.random.default_rng(404)
        warned = passed = 0
        for t in range(600):
            n = 1 + t % 7
            A = rng.integers(-3, 5, (n, n)) * (rng.random((n, n)) < .6)
            A = A.astype((np.float64, np.float32, np.int64, np.int32)[t % 4])
            g = (A, sp.csr_array(A), sp.csc_array(A), sp.coo_array(A))[(t // 4) % 4]
            kw = dict(form="lo", normed=True, symmetrized=bool(t & 1), use_out_degree=bool(t & 2))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                csgraph.laplacian(g, **kw)
            ok = p.guard(g, **kw)[0]
            warned += bool(w)
            passed += ok
            if ok:
                self.assertEqual(w, [], (A.tolist(), kw))
        self.assertGreater(warned, 50)
        self.assertGreater(passed, 60)           # repair 5: random self loops now send part of these to stock

    def test_text_rule_no_cost_figures(self):
        """Text rule: no cost figure in claim, limits, notes or docstrings; the third check's text items."""
        import re
        import knownwrong.patches.scipy_laplacian_function_form as mod
        p = core.get(PID)
        texts = [p.claim, p.limits, p.notes, mod.__doc__] + [
            f.__doc__ or "" for f in vars(mod).values() if callable(f) and getattr(f, "__module__", "") == mod.__name__]
        pat = re.compile(r"\d+(\.\d+)?\s*x\b|\bx\s*stock|\d+(\.\d+)?\s*(us|ms|GB|MB)\b|times stock|\btwice\b|"
                         r"\bratio", re.I)
        for s in texts:
            self.assertIsNone(pat.search(s), (pat.search(s), s[:80]))
        # round 5 (fourth check, text items 1-4); repair 5: the dtype sentence and the rounding bound replaced
        self.assertIn("exactly for non-normed integer graphs with integer vectors", p.claim)
        self.assertNotIn("promoted with x's dtype", p.limits)                # false for int32 graphs (fifth check)
        self.assertNotIn("return L @ x: bit for bit", p.claim)               # false with large self loops
        self.assertIn("Rounding bound: |y_i - (L @ x)_i| <= 64 (k + 2) eps R_i + 64 (k + 2) S eta", p.limits)
        self.assertNotIn("runs in the graph's dtype as in", p.limits)
        self.assertIn("Arguments that are not of exact plain types go to stock", p.limits)
        self.assertNotIn("the only warning stock's build can give is one cast warning", mod.__doc__)
        self.assertNotIn("floating-point warnings once", mod.__doc__ + p.notes)
        self.assertIn("equal()'s probes run under np.errstate(all='ignore')", " ".join(mod.__doc__.split()))
        self.assertIn("knownwrong bench", p.limits)

    def test_bench_workloads_cover_the_call_forms(self):
        """Text rule: cost is measured by knownwrong bench, so the workloads must cover a tiny, an ordinary and a
        large call inside the guard and at least one call that falls back to stock, and the report must run."""
        import numpy as np
        p = core.get(PID)
        wl = p.bench()
        names = [w[0] for w in wl]
        inside = [w for w in wl if not w[0].startswith("falls back:")]
        fall = [w for w in wl if w[0].startswith("falls back:")]
        self.assertTrue(fall)
        self.assertTrue(any(w[1][0].shape[0] <= 16 for w in inside), names)
        self.assertTrue(any(w[1][0].shape[0] >= 10000 for w in inside), names)
        self.assertTrue(any(w[1][0].dtype == np.int32 for w in inside), names)
        self.assertTrue({w[2].get("form") for w in inside} >= {"function", "lo"})
        for name, args, kw in inside:
            self.assertTrue(p.guard(*args, **kw)[0], name)
        for name, args, kw in fall:
            self.assertFalse(p.guard(*args, **kw)[0], name)
        from scipy.sparse import csgraph
        for name, args, kw in wl:
            if args[0].shape[0] > 5000:
                continue
            so = csgraph.laplacian(*args, **kw)
            with knownwrong.enabled(PID):
                no = csgraph.laplacian(*args, **kw)
            line = p.report(so, no, args, kw)
            self.assertTrue(line.startswith("falls back") if name.startswith("falls back") else
                            "same bits: True" in line, line)

    # ---------------------------------------------------------------- round 3 (hardened core, second check)
    def test_core_pins_recorded_and_registered(self):
        """The core's own target pins are recorded, so check() accepts the patch; core.patches() finds it."""
        self.assertIn(PID, core.patches())
        ok, msg, _ = core.check(PID, run_certificate=False)
        self.assertTrue(ok, msg)
        rec = core.record_pins(PID)
        self.assertEqual({k: v for k, v in core.get(PID).pins["1.18.1"].items() if k in rec}, rec)

    def test_replacement_hands_work_to_captured_stock(self):
        """Point c: a spy put on top of the enabled wrapper is called once; the replacement uses
        core.stock_callable and never looks laplacian up by name (that would call back into the spy)."""
        import numpy as np
        import scipy.sparse.csgraph._laplacian as L
        A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
        x = np.array([1.0, 2.0, 3.0])
        with knownwrong.enabled(PID):
            self.assertIs(core.stock_callable(PID), L.laplacian.__forge_stock__)
            inner = L.laplacian
            calls = []

            def spy(*a, **k):
                calls.append(1)
                return inner(*a, **k)
            L.laplacian = spy
            try:
                f = L.laplacian(A, form="function")
                lo = L.laplacian(A, form="lo")
            finally:
                L.laplacian = inner
            self.assertEqual(f(x).tolist(), [-1.0, 0.0, 1.0])
            self.assertEqual((lo @ x).tolist(), [-1.0, 0.0, 1.0])
            self.assertEqual(len(calls), 2)
            self.assertEqual(core.active()[PID], {"replaced": 2, "fallback": 0})

    def test_lo_with_list_takes_fixed_path_and_limits_say_so(self):
        """Second check (a): lo @ list / lo.matvec(tuple) are converted by LinearOperator and fixed; the
        function form keeps stock for lists. The limits must say exactly this."""
        import numpy as np
        from scipy.sparse import csgraph
        A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
        with self.assertRaises(ValueError):
            csgraph.laplacian(A, form="lo") @ [1.0, 2.0, 3.0]                       # stock raises
        with knownwrong.enabled(PID):
            lo = csgraph.laplacian(A, form="lo")
            self.assertEqual((lo @ [1.0, 2.0, 3.0]).tolist(), [-1.0, 0.0, 1.0])
            self.assertEqual(lo.matvec((1, 2, 3)).tolist(), [-1.0, 0.0, 1.0])
            self.assertEqual(np.shape(csgraph.laplacian(A, form="function")([1.0, 2.0, 3.0])), (3, 3))
        limits = core.get(PID).limits
        self.assertIn("lists and tuples passed to L @ x, L.dot(x), L * x or L.matvec(x)", limits)
        self.assertIn("NOT stock", limits)
        self.assertNotIn("vectors, lists, lo batches", limits)                     # the old, wrong sentence

    # ---------------------------------------------------------------- round 5 (fourth check)
    def test_narrowing_dtype_goes_to_stock_under_errstate(self):
        """Fourth check, rule b: a float64 -> float32 cast that overflows and underflows. Under
        np.errstate(under='raise') stock warns once and raises; the enabled call used to warn twice (replacement's
        stock call, then the core's re-run). Narrowing dtype= now goes to stock: identical outcome and warnings."""
        import numpy as np
        from scipy.sparse import csgraph
        G = np.array([[0, 1e300, 0], [1e300, 0, 1e-300], [0, 1e-300, 0]])

        def run():
            out = []
            for errs in (dict(under="raise"), dict(under="warn"), dict(all="warn")):
                for form in ("function", "lo"):
                    for kw in (dict(dtype=np.float32), dict(dtype=np.float32, normed=True, return_diag=True)):
                        with warnings.catch_warnings(record=True) as w:
                            warnings.simplefilter("always")
                            try:
                                with np.errstate(**errs):
                                    csgraph.laplacian(G, form=form, **kw)
                                r = "ok"
                            except FloatingPointError as e:
                                r = str(e)
                        out.append((r, [(q.category, str(q.message)) for q in w]))
            return out
        stock = run()
        with knownwrong.enabled(PID):
            new = run()
            st = core.stats(PID)
        self.assertEqual(new, stock)
        self.assertEqual(st["replaced"], 0)
        self.assertTrue(any(r != "ok" for r, _ in stock))

    def test_in_guard_build_raises_no_float_flag(self):
        """Docstring sentence: inside the guard stock's build raises no floating-point flag, so under
        np.errstate(all='raise') and warnings as errors every guard-passing build succeeds (seeded, incl.
        subnormal, huge and mixed-sign weights)."""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        p = core.get(PID)
        rng = np.random.default_rng(5150)
        passed = 0
        scales = (1.0, 1e-310, 5e-324, 1e300, 1e-30, 3e37)
        for t in range(1500):
            n = 1 + t % 6
            gdt = (np.float64, np.float32, np.int64, np.int32)[t % 4]
            A = rng.integers(-2, 4, (n, n)) * (rng.random((n, n)) < .6)
            if np.dtype(gdt).kind == "f":
                with np.errstate(all="ignore"):
                    A = (A * scales[(t // 4) % len(scales)] * rng.random((n, n))).astype(gdt)
            else:
                A = (A * (1 + (t // 4) % 3) * 2 ** (25 if gdt is np.int32 else 57)).astype(gdt)
            g = (A, sp.csr_array(A), sp.csc_matrix(A), sp.coo_array(A))[(t // 2) % 4]
            kw = dict(form=("function", "lo")[t % 2], normed=bool(t & 4), symmetrized=bool(t & 8),
                      use_out_degree=bool(t & 16), return_diag=bool(t & 32))
            if t % 5 == 0:
                kw["dtype"] = (None, np.float64, "float32", np.dtype("int64"), int, float)[t % 6]
            if not p.guard(g, **kw)[0]:
                continue
            passed += 1
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with np.errstate(all="raise"):
                    csgraph.laplacian(g, **kw)
        self.assertGreater(passed, 400)          # repair 5: random self loops now send part of these to stock

    def test_equal_probe_adds_no_warning(self):
        """Fourth check, shadow: equal()'s (n, 2) probe overflowed in multiply on a normed graph the guard passes;
        stock gives no warning there. Now: no warning, and under errstate 'raise' / a RuntimeWarning 'error'
        filter the ledger does not record a false difference."""
        import json
        import os
        import tempfile
        import numpy as np
        from scipy.sparse import csgraph
        from knownwrong.shadow import shadow
        P = np.array([[0, 2.5e306], [5e-324, 0]])
        self.assertTrue(core.get(PID).guard(P, form="lo", normed=True)[0])

        def run():
            out = []
            for errs, filt in (({}, "always"), (dict(over="raise"), "always"), ({}, "error")):
                for form in ("function", "lo"):
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter(filt, RuntimeWarning)
                        with np.errstate(**errs):
                            csgraph.laplacian(P, form=form, normed=True)
                    out.append([(q.category, str(q.message)) for q in w])
            return out
        stock = run()
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                new = run()
            with open(led, encoding="utf-8") as fh:
                recs = [json.loads(s) for s in fh]
        finally:
            os.remove(led)
        self.assertEqual(stock, [[]] * 6)
        self.assertEqual(new, stock)
        self.assertEqual([r.get("same") for r in recs], [True] * 6)

    def test_guard_runs_no_caller_code(self):
        """Fourth check, rule d: a graph whose metaclass has a __name__ property, a dtype= with a __class__
        property and a dtype= class with a `dtype` descriptor: their code runs as often enabled as in stock."""
        import numpy as np
        from scipy.sparse import csgraph
        counter = [0]

        class Meta(type):
            @property
            def __name__(cls):
                counter[0] += 1
                return "csr_array"

        class Graph(metaclass=Meta):
            ndim, shape = 2, (2, 2)

        class ClassProp:
            @property
            def __class__(self):
                counter[0] += 1
                return np.dtype

        class Desc:
            def __get__(self, obj, owner):
                counter[0] += 1
                return np.dtype(np.float64)

        class WithDtype:
            dtype = Desc()
        A = np.array([[0, 1.0], [1.0, 0]])
        calls = [((Graph(),), dict(form="function")), ((A,), dict(form="function", dtype=ClassProp())),
                 ((A,), dict(form="function", dtype=WithDtype)), ((A,), dict(form="lo", dtype=WithDtype))]

        def run():
            out = []
            for args, kw in calls:
                counter[0] = 0
                try:
                    csgraph.laplacian(*args, **kw)
                except Exception:
                    pass
                out.append(counter[0])
            return out
        stock = run()
        with knownwrong.enabled(PID):
            new = run()
            for args, kw in calls:
                counter[0] = 0
                self.assertFalse(core.get(PID).guard(*args, **kw)[0])
                self.assertEqual(counter[0], 0, kw)
        self.assertEqual(new, stock)

    def test_shadow_mode_returns_stock_and_leaves_graph_alone(self):
        """Shadow mode: stock is returned, the replacement (run after stock on the same graph, copy=False too)
        compares equal and does not touch the graph."""
        import json
        import os
        import tempfile
        import numpy as np
        from scipy.sparse import csgraph
        from knownwrong.shadow import shadow
        A = np.random.default_rng(8).integers(0, 4, (7, 7)).astype(float)
        A0 = A.copy()
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                f = csgraph.laplacian(A, form="function", copy=False)
                lo = csgraph.laplacian(A, form="lo", normed=True, copy=False)
            self.assertEqual(np.shape(f(np.ones(7))), (7, 7))                  # the stock lambda was returned
            with self.assertRaises(ValueError):
                lo @ np.ones(7)
            with open(led, encoding="utf-8") as fh:
                recs = [json.loads(s) for s in fh]
        finally:
            os.remove(led)
        self.assertEqual([r.get("same") for r in recs], [True, True])
        self.assertTrue(np.array_equal(A, A0))

    def test_shadow_equal_rule(self):
        import numpy as np
        from knownwrong.patches.scipy_laplacian_function_form import equal, replacement, _stock
        A = np.random.default_rng(5).integers(0, 3, (6, 6)).astype(float)
        for kw in ({"form": "function"}, {"form": "lo", "return_diag": True, "normed": True}):
            self.assertTrue(equal(_stock()(A, **kw), replacement(A, **kw), (A,), kw))

    # ---------------------------------------------------------------- repair 5 (fifth check)
    def test_self_loop_swamping_goes_to_stock(self):
        """Fifth check O1: G = [[1, e, 0], [e, 0, 1], [0, 1, 0]], x = [1, 0, 0]. Stock's operator keeps the self
        loop in graph_sum and in m @ v, so for e = 1e-17 it gives [0, 0, 0] (exact: [1, -3.2e-9, 0] normed,
        [1e-17, -1e-17, 0] not). The guard now sends such graphs to stock: every call is stock's, bit for bit."""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        p = core.get(PID)
        x = np.array([1.0, 0.0, 0.0])
        cases = [np.array([[1, e, 0], [e, 0, 1], [0, 1, 0]]) for e in (1e-17, 1e-12, 1e-8)] + [
            np.array([[1e10, 1e-9], [1e-9, 1e10]]), np.array([[-1.0, 0.5], [0.5, 0]], np.float32),
            np.array([[3, 1, 0], [1, 0, 1], [0, 1, 0]], np.int64)]
        for G in cases:
            xx = x[:len(G)]
            for g in (G, sp.csr_array(G), sp.csc_matrix(G), sp.coo_array(G)):
                for normed in (False, True):
                    for sym in (False, True):
                        for form in ("function", "lo"):
                            kw = dict(form=form, normed=normed, symmetrized=sym)
                            self.assertFalse(p.guard(g, **kw)[0], (G.tolist(), kw))

                            def call():
                                o = csgraph.laplacian(g, **kw)
                                try:
                                    r = o(xx) if form == "function" else o @ xx
                                    return ("ok", r.dtype, r.shape, r.tobytes())
                                except ValueError as e:
                                    return ("exc", str(e))
                            s = call()
                            with knownwrong.enabled(PID):
                                self.assertEqual(call(), s)

    def test_self_loops_of_every_size_right_or_stock(self):
        """Seeded: self loops of every size and sign beside edges of every size, int32/int64/float32/float64,
        dense and sparse, every option. A call the guard passes gives a 1-D result equal to the exact oracle
        (exactly for non-normed integer graphs with integer x) or within the limits' rounding bound, with the
        dtype the limits state; a refused call is stock's; the guard refuses only graphs outside the node rules
        (or with overflow-scale degrees)."""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        import knownwrong.patches.scipy_laplacian_function_form as M
        p = core.get(PID)
        rng = np.random.default_rng(5505)
        passed = refused = loops_passed = 0
        for t in range(500):
            n = 2 + int(rng.integers(0, 5))
            gdt = (np.int32, np.int64, np.float32, np.float64)[t % 4]
            normed, sym, out = bool(rng.integers(0, 2)), bool(rng.integers(0, 2)), bool(rng.integers(0, 2))
            W0 = rng.integers(-2 if rng.random() < 0.3 else 0, 6, (n, n)) * (rng.random((n, n)) < 0.6)
            if np.dtype(gdt).kind == "f":
                W0 = W0 * 2.0 ** float(rng.integers(-60, 60))
                D = np.diag(rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-70, 70, n) * (rng.random(n) < 0.7))
            else:
                D = np.diag(rng.integers(-8, 9, n))
            Gd = (W0 * (1 - np.eye(n)) + D).astype(gdt)
            g = Gd if t % 3 == 0 else (sp.csr_array, sp.csc_matrix, sp.coo_array)[t % 3](Gd)
            xdt = (np.int64, np.float32, np.float64)[int(rng.integers(0, 3))]
            x = (rng.integers(-5, 6, n) * (1 if np.dtype(xdt).kind == "i" else 0.75)).astype(xdt)
            kw = dict(form=("function", "lo")[t % 2], normed=normed, symmetrized=sym, use_out_degree=out)
            ok = p.guard(g, **kw)[0]

            def call():
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try:
                        o = csgraph.laplacian(g, **kw)
                        r = o(x) if kw["form"] == "function" else o @ x
                        return ("ok", r, [str(q.message) for q in w])
                    except ValueError as e:
                        return ("exc", str(e), [str(q.message) for q in w])
            s = call()
            with knownwrong.enabled(PID):
                r = call()
            if not ok:
                refused += 1
                self.assertTrue(M._outside_nodes(Gd.tolist(), normed, out, sym), (Gd.tolist(), kw))
                self.assertEqual(s[0], r[0])
                self.assertEqual(s[2], r[2])
                if s[0] == "ok":
                    self.assertEqual((s[1].dtype, s[1].shape, s[1].tobytes()), (r[1].dtype, r[1].shape,
                                                                                 r[1].tobytes()))
                continue
            passed += 1
            loops_passed += bool(np.any(np.diagonal(Gd) != 0))
            self.assertEqual(r[0], "ok", (Gd.tolist(), kw))
            y = r[1]
            self.assertEqual(y.shape, (n,))
            want = ("int64" if (not normed and np.dtype(gdt).kind == "i" and np.dtype(xdt).kind == "i") else
                    "float32" if (gdt is np.float32 and xdt is np.float32) else "float64")
            self.assertEqual(y.dtype.name, want, (gdt, xdt, normed))
            vals, mags, scl = M._exact_apply(Gd.tolist(), normed, out, sym, x[:, None].tolist())
            eps, eta = M._bound_eps_eta(Gd.dtype, x.dtype, normed)
            exact = not normed and y.dtype.kind == "i"
            self.assertTrue(M._matches(y[:, None], vals, mags, exact, eps, n, M._k_of(g), scl, eta),
                            (Gd.tolist(), kw, x.tolist(), y.tolist(), [float(v) for v in vals[0]]))
        self.assertGreater(passed, 100)
        self.assertGreater(refused, 100)
        self.assertGreater(loops_passed, 30)

    def test_result_dtype_sentence_holds(self):
        """Fifth check O2: an int32 graph with int32 x gives int64. The limits' dtype sentence holds for every
        pair of the four dtypes, normed or not, symmetrized or not, dense and sparse, function and lo."""
        import numpy as np
        import scipy.sparse as sp
        from scipy.sparse import csgraph
        lim = core.get(PID).limits
        self.assertIn("Result dtype: int64 for non-normed integer graphs with integer vectors, float32 for float32 "
                      "graphs with float32 vectors, float64 for every other pair of these dtypes", lim)
        D = ("int32", "int64", "float32", "float64")
        with knownwrong.enabled(PID):
            for gd in D:
                G = np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]], gd)
                for xd in D:
                    x = np.array([1, 2, 3], xd)
                    want = ("int64" if gd[0] == "i" and xd[0] == "i" else
                            "float32" if gd == xd == "float32" else "float64")
                    for normed in (False, True):
                        for sym in (False, True):
                            for g in (G, sp.csr_array(G), sp.coo_matrix(G)):
                                f = csgraph.laplacian(g, form="function", normed=normed, symmetrized=sym)
                                lo = csgraph.laplacian(g, form="lo", normed=normed, symmetrized=sym)
                                w = "float64" if (normed and want == "int64") else want
                                self.assertEqual(f(x).dtype.name, w, (gd, xd, normed))
                                self.assertEqual((lo @ x).dtype.name, w, (gd, xd, normed))

    def test_lo_ndarray_subclasses_take_fixed_path_and_limits_say_so(self):
        """Fifth check O3: masked arrays and recarray views passed to L @ x, L.dot(x), L * x are turned into plain
        ndarrays by LinearOperator and take the fixed path (mask dropped); L.matvec and the function keep stock."""
        import numpy as np
        from scipy.sparse import csgraph
        A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
        xs = (np.ma.array([1.0, 2.0, 3.0], mask=[False, True, False]), np.array([1.0, 2.0, 3.0]).view(np.recarray))
        for x in xs:
            with self.assertRaises(ValueError):
                csgraph.laplacian(A, form="lo") @ x                                       # stock raises
        with knownwrong.enabled(PID):
            lo = csgraph.laplacian(A, form="lo")
            for x in xs:
                for y in (lo @ x, lo.dot(x), lo * x):
                    self.assertIs(type(y), np.ndarray)
                    self.assertEqual(y.tolist(), [-1.0, 0.0, 1.0])
                with self.assertRaises(ValueError):
                    lo.matvec(x)                                                          # stock's error
                self.assertEqual(np.shape(csgraph.laplacian(A, form="function")(x)), (3, 3))
        lim = core.get(PID).limits
        self.assertIn("numpy ndarray subclasses (masked arrays, whose mask is dropped; memmaps; recarrays) passed "
                      "to L @ x, L.dot(x) or L * x take the fixed path", lim)
        self.assertIn("lists and tuples passed to the function, and ndarray subclasses passed to the function or to "
                      "L.matvec", lim)

        class Arr:                                    # exotic: an object with __array__ (the limits name it)
            def __array__(self, dtype=None, copy=None):
                return np.array([1.0, 2.0, 3.0])
        with knownwrong.enabled(PID):
            lo = csgraph.laplacian(A, form="lo")
            for y in (lo @ Arr(), lo.dot(Arr()), lo * Arr(), lo.matvec(Arr())):
                self.assertEqual(y.tolist(), [-1.0, 0.0, 1.0])
        self.assertIn("as do other objects with __array__ passed to any of these four", lim)


if __name__ == "__main__":
    unittest.main()
