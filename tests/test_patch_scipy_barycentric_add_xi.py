"""Certificate of the scipy-barycentric-add-xi patch, right answers where stock is wrong, identity where stock is
right, the guard fall-backs and exact restore."""
import os
import tempfile
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "scipy-barycentric-add-xi"
INF_POINTS = [1.2776880192445417e+45, 5.829994930167909e+46, 2.7560343048937646e+46]


def _B():
    from scipy.interpolate import BarycentricInterpolator
    return BarycentricInterpolator


def _bits(b):
    import numpy as np

    def a(v):
        if v is not None and v.dtype == object:                       # object arrays: compare values, not pointers
            return (v.dtype.str, v.shape, repr(v.tolist()))
        return None if v is None else (v.dtype.str, v.shape, np.ascontiguousarray(v).tobytes())
    return (a(b.xi), a(b.wi), a(b.yi), b.n, float(b._inv_capacity), str(b.dtype))


class TestScipyBarycentricAddXi(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        B = _B()
        from knownwrong.patches.scipy_barycentric_add_xi import exact_lagrange
        right = float(exact_lagrange([0, 1, 2], [0, 1, 4], 1.5))
        self.assertEqual(right, 2.25)
        b = B([0.0, 1.0], [0.0, 1.0])
        b.add_xi([2.0], [4.0])
        self.assertAlmostEqual(float(b(1.5)), -3.0, places=12)           # stock
        with knownwrong.enabled(PID):
            b = B([0.0, 1.0], [0.0, 1.0])
            b.add_xi([2.0], [4.0])
            self.assertAlmostEqual(float(b(1.5)), right, places=12)
            self.assertAlmostEqual(float(b.derivative(1.5)), 3.0, places=12)
            # one starting point (stock: NaN), 4 and 6 starting points, vector-valued y, y given later
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)          # stock's constructor: 4/0
                b1 = B([0.5], [0.25])
            b1.add_xi(np.array([2.0, -1.0]), np.array([4.0, 1.0]))
            self.assertAlmostEqual(float(b1(1.5)), right, places=12)
            for n in (4, 6):
                x = np.arange(n, dtype=float)
                f = lambda t: t ** 3 - 2 * t + 1
                y2 = np.stack([f(x), 2 * f(x)], axis=1)
                b2 = B(x, y2)
                b2.add_xi([n + 0.5, -1.25], np.stack([[f(n + 0.5), f(-1.25)], [2 * f(n + 0.5), 2 * f(-1.25)]], 1))
                np.testing.assert_allclose(b2(0.3), [f(0.3), 2 * f(0.3)], rtol=1e-12)
                b3 = B(x)
                b3.add_xi([n + 0.5])
                b3.set_yi(f(np.append(x, n + 0.5)))
                self.assertAlmostEqual(float(b3(0.3)), f(0.3), places=11)
            st = core.active()[PID]
        self.assertEqual(st, {"replaced": 6, "fallback": 0})

    def test_identical_to_stock_where_stock_is_right(self):
        import numpy as np
        B = _B()
        rng = np.random.default_rng(7)
        cases = []
        for k in range(150):
            n0 = int(rng.choice([3, 5, 7]))
            x = rng.permutation(np.arange(-30, 31))[: n0 + 6] / 7.0
            y = rng.standard_normal((n0 + 6, 1 + k % 2))
            cases.append((n0, x, y))
        stock_states = []
        for k, (n0, x, y) in enumerate(cases):
            b = B(x[:n0], y[:n0], rng=k)
            b.add_xi(x[n0:n0 + 1], y[n0:n0 + 1])
            b.add_xi(list(x[n0 + 1:n0 + 3]), y[n0 + 1:n0 + 3])     # 4, then 6 points: stock right on this chain
            b.add_xi(x[n0 + 3:], y[n0 + 3:])
            stock_states.append((_bits(b), b(np.linspace(-4, 4, 9)).tobytes(), b.derivative(0.1).tobytes()))
        with knownwrong.enabled(PID):
            for k, (n0, x, y) in enumerate(cases):
                b = B(x[:n0], y[:n0], rng=k)
                b.add_xi(x[n0:n0 + 1], y[n0:n0 + 1])
                b.add_xi(list(x[n0 + 1:n0 + 3]), y[n0 + 1:n0 + 3])
                b.add_xi(x[n0 + 3:], y[n0 + 3:])
                got = (_bits(b), b(np.linspace(-4, 4, 9)).tobytes(), b.derivative(0.1).tobytes())
                self.assertEqual(got, stock_states[k], f"case {k}")
            st = core.active()[PID]
        self.assertEqual(st, {"replaced": 450, "fallback": 0})

    def test_same_exceptions_for_invalid_input(self):
        import numpy as np
        B = _B()

        def outcome(fn):
            try:
                fn()
                return None
            except Exception as e:
                return (type(e), str(e))
        calls = [
            lambda: B([0.0, 1.0], [0.0, 1.0]).add_xi([2.0]),                 # y missing
            lambda: B([0.0, 1.0]).add_xi([2.0], [4.0]),                      # y without y values
            lambda: B([0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]]).add_xi([2.0], [4.0]),   # wrong y shape
            lambda: B([0.0, 1.0], [0.0, 1.0]).add_xi(2.0, [4.0]),            # 0-d xi
            lambda: B([0.0, 1.0], [0.0, 1.0], wi=[1.0, -1.0]).add_xi([2.0], [4.0]),  # user weights
            lambda: B([0.0, 1.0], [0.0, 1.0]).add_xi([2.0], [4.0], None),    # extra argument
            lambda: B([0.0, 1.0], [0.0, 1.0]).add_xi(np.array([[2.0]]), [4.0]),  # 2-D xi
        ]
        stock = [outcome(c) for c in calls]
        self.assertTrue(all(s is not None for s in stock), stock)
        with knownwrong.enabled(PID):
            got = [outcome(c) for c in calls]
        self.assertEqual(got, stock)

    def test_guard_falls_back_to_stock(self):
        import numpy as np
        B = _B()

        class Sub(B):
            pass

        def run(make, xi, yi):
            err = v = None
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                b = make()
                try:
                    b.add_xi(xi, yi)
                    v = b(np.array([0.25, 1.5])).tobytes()
                except Exception as e:
                    err = (type(e), str(e))
            return _bits(b), v, err, [(x.category, str(x.message)) for x in w]

        jobs = [
            (lambda: Sub([0.0, 1.0], [0.0, 1.0], rng=1), [2.0], [4.0]),            # subclass
            (lambda: B([0.0, 1.0], [0.0, 1.0], rng=1), [1.0], [4.0]),              # repeated node
            (lambda: B([0.0, 1.0], [0.0, 1.0], rng=1), [2.0, 2.0], [4.0, 4.0]),    # repeated new node
            (lambda: B([0.0, 1.0], [0.0, 1.0], rng=1), [np.float32(2.0)], [4.0]),  # numpy scalar in a list
            (lambda: B([0.0, 1.0], [0.0, 1.0], rng=1), np.array([2.0 + 0j]), [4.0]),  # complex xi
            (lambda: B([0.0, 1.0], [0.0, 1.0], rng=1), [np.inf], [4.0]),           # non-finite node
            (lambda: B([0.0, 1.0], [0.0, 1.0], rng=1), [2.0], [4.0, 5.0]),         # two y rows for one node
        ]
        stock = [run(*j) for j in jobs]
        b0 = B([0.0, 1.0], [0.0, 1.0], rng=3)
        b0.add_xi([2.0], [4.0])
        b0.add_xi([3.0], [9.0])
        stock_broken = (_bits(b0), b0(1.5).tobytes())
        with knownwrong.enabled(PID):
            got = [run(*j) for j in jobs]
            st = dict(core.active()[PID])
            b1 = B([0.0, 1.0], [0.0, 1.0], rng=3)
            B.__dict__["add_xi"].__forge_stock__(b1, [2.0], [4.0])   # broken by stock before the patch saw it
            b1.add_xi([3.0], [9.0])
            st2 = dict(core.active()[PID])
        for i, (g, s) in enumerate(zip(got, stock)):
            self.assertEqual(g, s, f"job {i}")
        self.assertEqual(st, {"replaced": 0, "fallback": len(jobs)})
        self.assertEqual((_bits(b1), b1(1.5).tobytes()), stock_broken)
        self.assertEqual(st2, {"replaced": 0, "fallback": len(jobs) + 1})
        from knownwrong.patches.scipy_barycentric_add_xi import guard
        b = B([0.0, 1.0], [0.0, 1.0])
        self.assertEqual(guard(b, [2.0], [4.0], 1)[0], False)
        self.assertIn("extra arguments", guard(b, [2.0], yi=[4.0], foo=1)[1])
        self.assertIn("repeat", guard(b, [1.0], [4.0])[1])
        self.assertIn("wi=", guard(B([0.0, 1.0], [0.0, 1.0], wi=np.array([1.0, -1.0])), [2.0], [4.0])[1])

    # ---------------------------------------------------------------- fix round (hostile check HOLDS-PARTLY)
    def test_claim_is_narrowed(self):
        """Constant y makes stock's broken weights give right values; the patch corrects the weights there, so the
        claim may only promise identity where stock's weights are sign-consistent."""
        import numpy as np
        from knownwrong.patches.scipy_barycentric_add_xi import PATCH, weights_consistent
        B = _B()
        claim = PATCH.claim
        self.assertNotIn("where stock was right", claim)
        self.assertIn("sign-consistent", claim)
        self.assertIn("constant y", PATCH.limits)
        x = [0.0, 1.0, 2.5, 3.0, 4.5, 6.0]
        b = B(x, [0.75] * 6, rng=1)
        b.add_xi([7.0, -1.0], [0.75, 0.75])
        np.testing.assert_allclose(b([0.3, 5.5]), [0.75, 0.75], rtol=1e-12)      # stock values right
        self.assertFalse(weights_consistent(b))                                     # stock weights broken
        with knownwrong.enabled(PID):
            p = B(x, [0.75] * 6, rng=1)
            p.add_xi([7.0, -1.0], [0.75, 0.75])
        self.assertTrue(weights_consistent(p))
        self.assertNotEqual(p.wi.tobytes(), b.wi.tobytes())
        np.testing.assert_allclose(p([0.3, 5.5]), [0.75, 0.75], rtol=1e-12)

    def _run_add(self, make, xi, yi, ts):
        import numpy as np
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            b = make()
            err = v = None
            try:
                b.add_xi(xi, yi)
                r = np.asarray(b(ts))
                v = repr(r.tolist()) if r.dtype == object else (r.dtype.str, r.tobytes())
            except Exception as e:
                err = (type(e), str(e))
        return _bits(b), v, err, [(x.category, str(x.message)) for x in w]

    def test_out_of_range_products_go_to_stock(self):
        """Must-fix 2: overflowing/underflowing capacity products and a one-point start whose 4/(max-min) is not
        finite are not covered by the proof; they go to stock (same state, values and warnings as stock)."""
        from knownwrong.patches.scipy_barycentric_add_xi import guard
        B = _B()
        jobs = [
            (lambda: B([0.0, 1e-200], [0.0, 1.0], rng=1), [1.0], [5.0], [0.5]),                  # overflow
            (lambda: B([0.0, 1e-200, 3e-200], [0.0, 1.0, 2.0], rng=1), [1.0], [5.0], [0.5]),     # overflow
            (lambda: B([0.0, 1e200], [0.0, 1.0], rng=1), [1.0, 2.0], [2.0, 3.0], [0.5]),        # underflow
            (lambda: B([0.0], [1.0]), [1e-310], [2.0], [0.5e-310]),                             # 4/range = inf
            (lambda: B([0.0], [1.0]), [2e-309], [2.0], [1e-309]),
        ]
        stock = [self._run_add(*j) for j in jobs]
        with knownwrong.enabled(PID):
            got = [self._run_add(*j) for j in jobs]
            st = dict(core.active()[PID])
        for i, (g, s) in enumerate(zip(got, stock)):
            self.assertEqual(g, s, f"job {i}")
        self.assertEqual(st, {"replaced": 0, "fallback": len(jobs)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.assertIn("overflow or underflow", guard(B([0.0, 1e-200], [0.0, 1.0]), [1.0], [5.0])[1])
            self.assertIn("4/(max - min)", guard(B([0.0], [1.0]), [1e-310], [2.0])[1])
        # neighbours that stay in range are admitted and right, with no warning of the replacement's own
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b1 = B([0.0], [1.0])
        with knownwrong.enabled(PID):
            b = B([0.0, 1e-100], [0.0, 1e-100], rng=1)                 # f(x) = x on a very wide spread
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                b.add_xi([1.0], [1.0])
                b1.add_xi([1e-300], [2.0])
            st = dict(core.active()[PID])
        self.assertEqual(st, {"replaced": 2, "fallback": 0})
        # nodes 0, 1e-100, 1 are badly conditioned for evaluation at t ~ 0.5 (the second barycentric form cancels):
        # the patched object must match the one-shot constructor, whose weights are right by construction
        import numpy as np
        ref = B([0.0, 1e-100, 1.0], [0.0, 1e-100, 1.0], rng=1)
        ratio = b.wi / ref.wi
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-14)               # same weights up to one scale
        np.testing.assert_allclose(b([0.25, 0.5, 2.0]), ref([0.25, 0.5, 2.0]), rtol=1e-12)
        self.assertAlmostEqual(float(b1(0.5e-300)), 1.5, places=12)

    def test_non_numeric_y_goes_to_stock_integer_y_is_fixed(self):
        """Must-fix 3 (optional): object-dtype y values go to stock; integer y (what lists of ints give) stays in."""
        from fractions import Fraction
        from knownwrong.patches.scipy_barycentric_add_xi import guard
        B = _B()
        make = lambda: B([0.0, 1.0], [Fraction(0), Fraction(1)], rng=1)
        self.assertIn("not float, complex or integer", guard(make(), [2.0], [4.0])[1])
        stock = self._run_add(make, [2.0], [4.0], [1.5])
        with knownwrong.enabled(PID):
            got = self._run_add(make, [2.0], [4.0], [1.5])
            st = dict(core.active()[PID])
            bi = B([0, 1], [0, 1])
            bi.add_xi([2], [4])
            st2 = dict(core.active()[PID])
        self.assertEqual(got, stock)
        self.assertEqual(st, {"replaced": 0, "fallback": 1})
        self.assertEqual(st2, {"replaced": 1, "fallback": 1})
        self.assertAlmostEqual(float(bi(1.5)), 2.25, places=12)

    def test_guard_never_raises(self):
        """A guard must never raise: anything that goes wrong inside it sends the call to stock."""
        import knownwrong.patches.scipy_barycentric_add_xi as P
        B = _B()
        b = B([0.0, 1.0], [0.0, 1.0])
        real = P._cls

        def boom():
            raise RuntimeError("scipy moved")
        P._cls = boom
        try:
            ok, why = P.guard(b, [2.0], [4.0])
        finally:
            P._cls = real
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error: RuntimeError"), why)

        class Weird(dict):
            def get(self, *a):
                raise ValueError("no")
        b2 = B([0.0, 1.0], [0.0, 1.0])
        object.__setattr__(b2, "__dict__", Weird(b2.__dict__))
        ok, why = P.guard(b2, [2.0], [4.0])
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error: ValueError"), why)

    def test_shadow_runs_stock_once(self):
        import numpy as np
        from knownwrong.shadow import shadow, summarize
        B = _B()
        ref = B([0.0, 1.0], [0.0, 1.0], rng=5)
        ref.add_xi([2.0], [4.0])
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                b = B([0.0, 1.0], [0.0, 1.0], rng=5)
                b.add_xi([2.0], [4.0])
            s = summarize(led)[PID]
        finally:
            os.remove(led)
        self.assertEqual(_bits(b), _bits(ref))           # the stock answer, points added once
        self.assertEqual((s["calls"], s["compared"]), (1, 0))
        self.assertEqual(b.n, 3)
        self.assertTrue(np.isfinite(b(1.5)))

    # ---------------------------------------------------------------- round 3 (hardened core, second check's wording)
    def test_round3_target_pins_recorded(self):
        """The core's own target pins (source text and code object) are recorded, next to the patch's own pins."""
        from knownwrong.patches.scipy_barycentric_add_xi import PATCH
        import scipy
        want = PATCH.pins[scipy.__version__]
        now = core.record_pins(PID)
        self.assertIn("target function source text (inspect.getsource)", want)
        self.assertTrue(any(k.startswith("target function code object") for k in want))
        self.assertEqual({k: want.get(k) for k in now}, now)
        ok, msg, _ = core.check(PID, run_certificate=False)
        self.assertTrue(ok, msg)

    def test_round3_stock_through_core_callable(self):
        """Point c: with another wrapper put on top of the enabled one (a spy), the replacement must reach stock
        through core.stock_callable, not through the class attribute (which would call back into the patch)."""
        B = _B()
        with knownwrong.enabled(PID):
            w = B.__dict__["add_xi"]
            self.assertIs(core.stock_callable(PID), w.__forge_stock__)
            calls = []

            def spy(self_, *a, **k):
                calls.append(1)
                return w(self_, *a, **k)
            B.add_xi = spy
            try:
                b = B([0.0, 1.0], [0.0, 1.0], rng=1)
                b.add_xi([2.0], [4.0])
            finally:
                B.add_xi = w
            st = dict(core.active()[PID])
        self.assertEqual(len(calls), 1)
        self.assertEqual(b.n, 3)
        self.assertAlmostEqual(float(b(1.5)), 2.25, places=12)
        self.assertEqual(st, {"replaced": 1, "fallback": 0})
        self.assertIs(core.stock_callable(PID), None)

    def test_round3_wrong_y_shape_goes_to_stock_and_replacement_changes_nothing_before_failing(self):
        """Point b: wrong-shape y rows go to stock from the guard (stock raises its own error); called directly with
        such y, the replacement leaves the object exactly as it was (one-point capacity restored) and raises stock's
        error type, so the core's re-run of stock sees unchanged arguments. In shadow mode it touches nothing."""
        import numpy as np
        import knownwrong.patches.scipy_barycentric_add_xi as P
        B = _B()
        make = lambda: B([0.0, 1.0], [[0.0, 1.0], [1.0, 2.0]], rng=1)
        stock = self._run_add(make, [2.0], [4.0], [1.5])
        self.assertIsNotNone(stock[2])
        self.assertIn("shape of the existing y", P.guard(make(), [2.0], [4.0])[1])
        with knownwrong.enabled(PID):
            got = self._run_add(make, [2.0], [4.0], [1.5])
            st = dict(core.active()[PID])
        self.assertEqual(got, stock)
        self.assertEqual(st, {"replaced": 0, "fallback": 1})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b1 = B([0.5], [[0.25, 1.0]])
        before = _bits(b1)
        with self.assertRaises(ValueError):
            P.replacement(b1, [2.0], [4.0])                # stock: wrong y shape
        self.assertEqual(_bits(b1), before)
        self.assertTrue(np.isinf(b1._inv_capacity))
        b2 = B([0.0, 1.0], [0.0, 1.0], rng=1)
        before = _bits(b2)
        core._SHADOW.depth = getattr(core._SHADOW, "depth", 0) + 1
        try:
            with self.assertRaises(RuntimeError):
                P.replacement(b2, [2.0], [4.0])
        finally:
            core._SHADOW.depth -= 1
        self.assertEqual(_bits(b2), before)

    def test_round4_text_rule(self):
        """No cost figure and no history anywhere in the text; the limits name what the third check found
        (clustered starts: inf/NaN where the constructor stays finite) and the bound behind 'rounding bounds';
        verify_quote is left empty for the merge."""
        import re
        import knownwrong.patches.scipy_barycentric_add_xi as P
        text = "\n".join([P.PATCH.claim, P.PATCH.limits, P.PATCH.notes, P.__doc__ or ""] +
                         [f.__doc__ or "" for f in (P.guard, P.replacement, P.certificate, P._broken_cases,
                                                    P.bench_workloads, P._FreshCall, P.equal, P._products_in_range,
                                                    P._terms_stay_normal)])
        for pat in (r"\bx\d", r"\d\s*x\b", r"\d\s*(us|µs|ms|microsec)", r"\btimes (slower|faster)",
                    r"(?i)\babout \d", r"(?i)fix round", r"(?i)round \d", r"(?i)left to the core", r"(?i)measured"):
            self.assertIsNone(re.search(pat, text), pat)
        for phrase in ("changes nothing before stock can fail", "same, unchanged arguments",
                       "stock never raises inside the replacement", "which the patched object then matches"):
            self.assertNotIn(phrase, text)
        for s in ("clustered", "inf or NaN", "constructor stays finite"):
            self.assertIn(s, P.PATCH.claim)
            self.assertIn(s, P.PATCH.limits)
        self.assertIn("rounding_bound()", P.PATCH.limits)
        self.assertIn("read-only", P.PATCH.limits)
        self.assertIn("knownwrong bench", P.PATCH.limits)
        self.assertIsInstance(P.PATCH.verify_quote, str)        # filled from the hostile check at the merge

    # ---------------------------------------------------------------- round 4 (third check)
    def _twin_run(self, make, xi, yi):
        """One stock run and one enabled run on twins: (state bits, outcome, warnings) of each, and the counters."""
        B = _B()
        stock = B.__dict__["add_xi"]

        def run(fn, b):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                err = None
                try:
                    fn(b)
                except Exception as e:
                    err = (type(e), str(e))
            return _bits(b), err, [(x.category, str(x.message)) for x in w]
        s = run(lambda b: stock(b, xi, yi), make())
        with knownwrong.enabled(PID):
            g = run(lambda b: b.add_xi(xi, yi), make())
            st = core.stats(PID)
        return s, g, st

    def test_round4_readonly_wi_goes_to_stock_once(self):
        """Third check, item 1: stock rebinds xi/yi/n and then fails on read-only wi; the core's second stock run
        then added the nodes twice. The guard now refuses read-only weights, so stock runs once."""
        import numpy as np
        B = _B()

        def ro(b):
            b.wi.flags.writeable = False
            return b

        def fb(b):
            b.wi = np.frombuffer(b.wi.tobytes(), dtype=np.float64)
            return b

        def quiet(f):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return f()
        jobs = [
            (lambda: ro(B([0.0, 1.0], [0.0, 1.0], rng=1)), [2.0], [4.0]),
            (lambda: ro(quiet(lambda: B([0.0], [0.0]))), [2.0], [4.0]),
            (lambda: ro(B([0.0, 1.0], rng=1)), [2.0], None),
            (lambda: fb(B([0.0, 1.0], [0.0, 1.0], rng=1)), [2.0], [4.0]),
        ]
        for i, (make, xi, yi) in enumerate(jobs):
            s, g, st = self._twin_run(make, xi, yi)
            self.assertIsNotNone(s[1], f"job {i}: stock should raise")
            self.assertEqual(g, s, f"job {i}")
            self.assertEqual(g[0][3], s[0][3])                       # n added once
            self.assertEqual((st["replaced"], st["fallback"], st["replacement_raised_like_stock"]), (0, 1, 0))
        from knownwrong.patches.scipy_barycentric_add_xi import guard
        self.assertIn("read-only", guard(jobs[0][0](), [2.0], [4.0])[1])

    def test_round4_replacement_restores_object_when_stock_fails(self):
        """Should stock fail inside the replacement all the same (here: a guard forced to admit read-only weights),
        the replacement puts the object back before the error propagates, so the core's second stock run leaves
        exactly the state of one stock run."""
        import knownwrong.patches.scipy_barycentric_add_xi as P
        B = _B()

        def make():
            b = B([0.0, 1.0], [0.0, 1.0], rng=1)
            b.wi.flags.writeable = False
            return b
        real = P._guard
        P._guard = lambda self, xi, yi: (True, "")
        try:
            s, g, st = self._twin_run(make, [2.0], [4.0])
        finally:
            P._guard = real
        self.assertEqual(st["replacement_raised_like_stock"], 1)
        self.assertEqual(g, s)
        self.assertEqual(g[0][3], 3)

    def test_round4_clustered_start_goes_to_stock(self):
        """Third check, item 2: start nodes clustered far below the later spread gave inf/NaN where the constructor
        stays finite. Such calls now go to stock; every call still admitted evaluates to finite values."""
        import numpy as np
        from knownwrong.patches.scipy_barycentric_add_xi import CLUSTERED_146
        B = _B()
        stock = B.__dict__["add_xi"]
        x, y = CLUSTERED_146, [0.75] * 6
        ts = np.array([2.900727185276111e+54, 1.856264762407983e+55, 1.9872972499359643e+55])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with knownwrong.enabled(PID):
                b, twin = B(x[:1], y[:1], rng=1), B(x[:1], y[:1], rng=1)
                for lo, hi in ((1, 2), (2, 4)):
                    b.add_xi(x[lo:hi], y[lo:hi])
                    twin.add_xi(x[lo:hi], y[lo:hi])
                b.add_xi(x[4:], y[4:])
                st = dict(core.stats(PID))
            stock(twin, x[4:], y[4:])
            self.assertEqual((st["replaced"], st["fallback"]), (4, 1))
            self.assertEqual(_bits(b), _bits(twin))
            self.assertEqual(b(ts).tobytes(), twin(ts).tobytes())
            # the family of the check: two clustered start nodes, then far nodes; admitted chains stay finite
            with knownwrong.enabled(PID):
                for S in (1e30, 1e40, 1e50, 1e55, 1e60, 1e80, 1e120):
                    xs = [0.0, 1e-3, 0.4 * S, 0.7 * S, 1.0 * S]
                    r0 = core.stats(PID)["replaced"]
                    bp = B(xs[:2], [1.0, 1.0], rng=1)
                    bp.add_xi(xs[2:3], [1.0])
                    bp.add_xi(xs[3:], [1.0, 1.0])
                    if core.stats(PID)["replaced"] - r0 == 2:     # ill-conditioned: the constructor is the yardstick
                        t = np.array([0.55 * S, 0.85 * S])
                        got, ref = bp(t), B(xs, [1.0] * 5, rng=1)(t)
                        self.assertTrue(np.all(np.isfinite(got)), f"S={S}")
                        np.testing.assert_allclose(got, ref, rtol=1e-6, err_msg=f"S={S}")
            self.assertIn("too small for the span", __import__(
                "knownwrong.patches.scipy_barycentric_add_xi", fromlist=["guard"]).guard(
                B([0.0, 1e-3, 2e-3], [1.0, 2.0, 3.0]), [1e80], [1.0])[1])

    def test_round4_bench_workloads(self):
        """The bench covers a tiny, an ordinary and a large replaced call and calls that fall back; every unpacking
        hands out a fresh interpolator, so repeated timing never adds the same points twice."""
        from knownwrong.patches.scipy_barycentric_add_xi import PATCH, _FreshCall
        B = _B()
        wl = PATCH.bench()
        names = [w[0] for w in wl]
        for prefix in ("tiny", "ordinary", "large", "falls back"):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        with knownwrong.enabled(PID):
            for name, args, kwargs in wl:
                self.assertIsInstance(args, _FreshCall)
                r0 = core.stats(PID)["replaced"]
                n_before = args._b.n
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    B.__dict__["add_xi"].__forge_stock__(*args, **kwargs)
                    B.add_xi(*args, **kwargs)
                    B.add_xi(*args, **kwargs)                     # a second timed run: fresh copy again
                replaced = core.stats(PID)["replaced"] - r0
                self.assertEqual(replaced, 0 if name.startswith("falls back") else 2, name)
                self.assertEqual(args._b.n, n_before)
                self.assertEqual(args.last.n, n_before + len(args[1]))
                if name.startswith("falls back"):
                    self.assertTrue(PATCH.equal(None, None, args, kwargs), name)

    # ---------------------------------------------------------------- round 5 (fourth check)
    def test_round5_caller_code_runs_as_often_as_in_stock(self):
        """Point d: the guard decides from exact types before numpy converts yi or xi. yi or xi items with their
        own hashing, comparing or conversion code go to stock, and that code runs exactly as often as in one
        stock call, with the same warnings."""
        import numpy as np
        B = _B()
        count = {"n": 0}

        class Meta(type):
            def __hash__(cls):
                count["n"] += 1
                warnings.warn("Meta hash", UserWarning)
                return 1

            def __eq__(cls, other):
                count["n"] += 1
                warnings.warn("Meta eq", UserWarning)
                return type.__eq__(cls, other)

        class MFloat(float, metaclass=Meta):
            def __eq__(self, o):
                count["n"] += 1
                warnings.warn("MFloat eq", UserWarning)
                return float.__eq__(self, o)

            def __hash__(self):
                count["n"] += 1
                warnings.warn("MFloat hash", UserWarning)
                return float.__hash__(self)

        class ArrLike:
            def __init__(self, v):
                self.v = v

            def __array__(self, dtype=None, copy=None):
                count["n"] += 1
                warnings.warn("ArrLike.__array__", UserWarning)
                return np.asarray(self.v, dtype=np.float64)

        class SeqY:
            def __len__(self):
                count["n"] += 1
                warnings.warn("SeqY len", UserWarning)
                return 1

            def __getitem__(self, i):
                count["n"] += 1
                if i == 0:
                    return 4.0
                raise IndexError(i)

        stock = B.__dict__["add_xi"]
        jobs = [([2.0], lambda: [MFloat(4.0)]), ([2.0], lambda: [ArrLike(4.0)]), ([2.0], lambda: SeqY()),
                ([2.0], lambda: (ArrLike(4.0),)), ([2.0], lambda: [[MFloat(4.0)]][0]),
                (None, lambda: [4.0])]
        for i, (xi, mky) in enumerate(jobs):
            mkx = (lambda: [MFloat(2.0)]) if xi is None else (lambda: list(xi))

            def run(fn):
                b = B([0.0, 1.0], [0.0, 1.0], rng=1)
                x_, y_ = mkx(), mky()
                count["n"] = 0
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    err = None
                    try:
                        fn(b, x_, y_)
                    except Exception as e:
                        err = (type(e), str(e))
                return count["n"], err, [str(x.message) for x in w], _bits(b)
            s = run(lambda b, x_, y_: stock(b, x_, y_))
            with knownwrong.enabled(PID):
                g = run(lambda b, x_, y_: b.add_xi(x_, y_))
                st = core.stats(PID)
            self.assertEqual(g, s, f"job {i}")
            self.assertEqual((st["replaced"], st["fallback"]), (0, 1), f"job {i}")

    def test_round5_plain_inputs_admitted_others_to_stock(self):
        """Plain lists and tuples (nested for vector y), complex and numpy float64 items, exact ndarrays are
        admitted and right; uint64 xi arrays, ints above 2**53 and other numpy scalars in lists go to stock."""
        import numpy as np
        B = _B()
        from knownwrong.patches.scipy_barycentric_add_xi import guard
        admitted = [
            (lambda: B([0.0, 1.0], [0.0, 1.0]), (2,), (4,), 2.25),
            (lambda: B([0.0, 1.0], [0.0, 1.0]), [np.float64(2.0)], [np.float64(4.0)], 2.25),
            (lambda: B([0.0, 1.0], [0.0, 1.0]), [2.0], [4.0 + 0j], 2.25),
            (lambda: B([0.0, 1.0], [[0.0, 0.0], [1.0, 2.0]]), [2.0], [[4.0, 8.0]], [2.25, 4.5]),
            (lambda: B([0.0, 1.0], [[0.0, 0.0], [1.0, 2.0]]), np.array([2.0]), ((4.0, 8),), [2.25, 4.5]),
            (lambda: B([0.0, 1.0], [0.0, 1.0]), [2 ** 53], [4.0], None),
        ]
        with knownwrong.enabled(PID):
            for i, (make, xi, yi, want) in enumerate(admitted):
                b = make()
                r0 = core.stats(PID)["replaced"]
                b.add_xi(xi, yi)
                self.assertEqual(core.stats(PID)["replaced"], r0 + 1, f"admitted {i}")
                if want is not None:
                    np.testing.assert_allclose(np.real(b(1.5)), want, rtol=1e-12)
        refused = [
            (np.array([2], dtype=np.uint64), [4.0]),
            ([2 ** 53 + 2], [4.0]),
            ([2.0], [2 ** 60]),
            ([2.0], [-(2 ** 60)]),
            ([np.float32(2.0)], [4.0]),
            ([2.0], [np.float32(4.0)]),
            ([2.0], [np.int64(4)]),
            ([2.0], np.ma.array([4.0])),
            ([2.0], 4.0),
            ([2.0], [True]),
        ]
        for i, (xi, yi) in enumerate(refused):
            make = lambda: B([0.0, 1.0], [0.0, 1.0], rng=1)
            self.assertFalse(guard(make(), xi, yi)[0], f"refused {i}")
            s, g, st = self._twin_run(make, xi, yi)
            self.assertEqual(g, s, f"refused {i}")
            self.assertEqual((st["replaced"], st["fallback"]), (0, 1), f"refused {i}")

    def test_round5_text(self):
        """The claim and limits admit inf/NaN inside the guard (no sentence says those sets go to stock), keep the
        one-point NaN apart from the sign rule, and name the type rule, uint64 and ints above 2**53."""
        import knownwrong.patches.scipy_barycentric_add_xi as P
        claim, limits = P.PATCH.claim, P.PATCH.limits
        self.assertNotIn("go to stock", claim)
        self.assertNotIn("(NaN with one starting point) whenever", claim)
        self.assertNotIn("clustered far below the later spread", claim + limits)
        self.assertIn("in any order", claim)
        self.assertIn("huge y", claim)
        for s in ("not of exact plain types", "uint64", "above 2**53", "huge y"):
            self.assertIn(s, limits)

    def test_round5_inf_inside_guard_where_constructor_is_finite(self):
        """What the claim admits, shown: clustered nodes plus a far node added to one starting point; the call is
        replaced, and evaluation within the span gives inf or NaN at a point where the constructor is finite."""
        import numpy as np
        B = _B()
        x0, y0 = [-0.8116951660145724], [0.75]
        nx = [6.913158259921917e46, -0.6817094099788845, 0.999987329385563, 0.18578400856223998]
        ts = np.array(INF_POINTS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with knownwrong.enabled(PID):
                b = B(x0, y0)
                b.add_xi(nx, [0.75] * 4)
                st = core.stats(PID)
                got = b(ts)
            ref = B(x0 + nx, y0 + [0.75] * 4, rng=1)(ts)
        self.assertEqual(st["replaced"], 1)
        self.assertTrue(np.all(np.isfinite(ref)))
        self.assertFalse(np.any(np.isfinite(got)))

    def test_exact_restore_after_disable(self):
        B = _B()
        import scipy.interpolate._polyint as P
        before = B.__dict__["add_xi"]
        self.assertIs(P.BarycentricInterpolator, B)
        with knownwrong.enabled(PID):
            self.assertIsNot(B.__dict__["add_xi"], before)
            self.assertEqual(B.__dict__["add_xi"].__forge_layer__, PID)
        self.assertIs(B.__dict__["add_xi"], before)
        knownwrong.enable(PID)
        knownwrong.disable(PID)
        self.assertIs(B.__dict__["add_xi"], before)
        self.assertNotIn(PID, core.active())


if __name__ == "__main__":
    unittest.main()
