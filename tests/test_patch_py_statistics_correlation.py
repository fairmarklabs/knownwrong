"""Certificate of the py-statistics-correlation and py-statistics-linear-regression patches, plus identity with stock,
the guard fall-backs and exact restore."""
import contextlib
import random
import statistics
import unittest
from decimal import Decimal
from fractions import Fraction

import _path  # noqa: F401
import knownwrong
from knownwrong import core

CORR, LR = "py-statistics-correlation", "py-statistics-linear-regression"


def _call(f, *a, **k):
    try:
        return "value", f(*a, **k)
    except Exception as e:  # noqa: BLE001
        return "raise", (type(e), str(e))


def _bits(v):
    if isinstance(v, tuple) and v[0] == "value" and isinstance(v[1], statistics.LinearRegression):
        return ("value", type(v[1].slope), v[1].slope.hex(), type(v[1].intercept), v[1].intercept.hex())
    if isinstance(v, tuple) and v[0] == "value" and type(v[1]) is float:
        return ("value", v[1].hex())
    return v


def _exact_slope(x, y):
    X, Y = [Fraction(v) for v in x], [Fraction(v) for v in y]
    mx, my = sum(X) / len(X), sum(Y) / len(Y)
    return float(sum((a - mx) * (b - my) for a, b in zip(X, Y)) / sum((a - mx) ** 2 for a in X))


class TestPyStatisticsCorrelation(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate_correlation(self):
        cr = core.get(CORR).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_certificate_linear_regression(self):
        cr = core.get(LR).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        x, y = [1e200, 2e200, 3e200], [1, 2, 3]
        self.assertEqual(statistics.correlation(x, y), 0.0)                       # stock
        self.assertEqual(statistics.linear_regression(x, y).slope, 0.0)
        with self.assertRaises(statistics.StatisticsError):                       # underflow: spurious "constant"
            statistics.correlation([1e-200, 2e-200, 3e-200], [1, 2, 3])
        with self.assertRaises(OverflowError):                                    # fsum overflow near 1.8e308
            statistics.correlation([1e308, 1.5e308, -1e308], [1, 2, 3])
        with knownwrong.enabled(CORR, LR):
            self.assertEqual(statistics.correlation(x, y), 1.0)
            self.assertEqual(statistics.correlation(x, y, method="linear"), 1.0)
            lr = statistics.linear_regression(x, y)
            self.assertEqual(lr.slope, _exact_slope(x, y))
            self.assertEqual(lr.intercept, 0.0)                                   # exact: ybar - slope*xbar = 0
            self.assertEqual(statistics.linear_regression(x, y, proportional=True).slope,
                             float(Fraction(sum(Fraction(a) * b for a, b in zip(x, y)),
                                            sum(Fraction(a) ** 2 for a in x))))
            self.assertEqual(statistics.correlation([1e-200, 2e-200, 3e-200], [1, 2, 3]), 1.0)
            self.assertEqual(statistics.correlation([1e200, 2e200, 3e200], [3e200, 1e200, 2e200]), -0.5)
            xb = [1e308, 1.5e308, -1e308]
            r = statistics.correlation(xb, [1, 2, 3])
            X = [Fraction(v) for v in xb]
            m = sum(X) / 3
            sxy, sxx = sum((a - m) * (b - 2) for a, b in zip(X, [1, 2, 3])), sum((a - m) ** 2 for a in X)
            self.assertAlmostEqual(r, -float(sxy * sxy / (sxx * 2)) ** 0.5 if sxy < 0 else
                                   float(sxy * sxy / (sxx * 2)) ** 0.5, places=14)
            st = core.active()
        self.assertEqual(st[CORR]["fallback"], 0)
        self.assertEqual(st[LR]["fallback"], 0)

    def test_identical_to_stock_on_ordinary_data_and_errors(self):
        rng = random.Random(7)
        cases = []
        for i in range(400):
            n = rng.randint(2, 60)
            x = [rng.gauss(0, 10 ** rng.uniform(-8, 8)) for _ in range(n)]
            y = [rng.uniform(-1, 1) * 10 ** rng.uniform(-8, 8) + 0.3 * v for v in x]
            if i % 5 == 0:
                x = [rng.randint(-99, 99) for _ in range(n)]
            cases.append((x, y))
        cases += [([1, 1, 1], [1, 2, 3]), ([0.1, 0.1, 0.1], [1, 2, 3]), ([1, 2, 3], [5, 5, 5]),
                  ([1.0], [2.0]), ([1, 2], [1, 2, 3]), ([0, 0, 0], [1, 2, 3])]
        calls = []
        for x, y in cases:
            calls += [(statistics.correlation, x, y, {}), (statistics.linear_regression, x, y, {}),
                      (statistics.linear_regression, x, y, {"proportional": True})]
        names = [(f.__name__, x, y, kw) for f, x, y, kw in calls]
        want = [_bits(_call(f, x, y, **kw)) for f, x, y, kw in calls]
        with knownwrong.enabled(CORR, LR):
            got = [_bits(_call(getattr(statistics, nm), x, y, **kw)) for nm, x, y, kw in names]
        for w, g, c in zip(want, got, names):
            self.assertEqual(w, g, c)

    def test_guard_falls_back_to_stock(self):
        x, y = [1e200, 2e200, 3e200], [1, 2, 3]
        fallbacks = [
            ((x, y), {"method": "ranked"}),                       # ranked: stock
            (([Fraction(1), Fraction(2), Fraction(4)], y), {}),   # Fraction elements
            (([Decimal(1), Decimal(2), Decimal(4)], y), {}),      # Decimal elements
            (([True, False, True], y), {}),                       # bool elements
            ((iter(x), y), {}),                                    # iterator: stock raises TypeError
            ((x, y), {"method": "spline"}),                        # unknown method: stock raises ValueError
            ((x,), {}),                                            # missing argument
        ]
        want = [_bits(_call(statistics.correlation, *a, **k)) for a, k in fallbacks]
        lr_fb = [((x, y), {"proportional": 1}), ((tuple(x), [1, 2]), {}), (([1e200], [1]), {})]
        want_lr = [_bits(_call(statistics.linear_regression, *a, **k)) for a, k in lr_fb]
        with knownwrong.enabled(CORR, LR):
            fallbacks[4] = ((iter(x), y), {})                      # fresh iterator
            got = [_bits(_call(statistics.correlation, *a, **k)) for a, k in fallbacks]
            got_lr = [_bits(_call(statistics.linear_regression, *a, **k)) for a, k in lr_fb]
            st = core.active()
        self.assertEqual(want, got)
        self.assertEqual(want_lr, got_lr)
        # the missing-argument call does not bind: the core sends it to stock before the guard (counted as unbound)
        self.assertEqual(st[CORR], {"replaced": 0, "fallback": len(fallbacks), "unbound": 1})
        self.assertEqual(st[LR], {"replaced": 0, "fallback": len(lr_fb)})
        from knownwrong.patches.py_statistics_correlation import guard_correlation
        self.assertEqual(guard_correlation(x, y, method="ranked")[0], False)
        self.assertEqual(guard_correlation(x, y), (True, ""))

    def test_exact_restore_after_disable(self):
        c0, l0 = statistics.correlation, statistics.linear_regression
        knownwrong.enable(CORR, LR)
        self.assertIsNot(statistics.correlation, c0)
        self.assertIs(statistics.correlation.__forge_stock__, c0)
        self.assertIs(statistics.linear_regression.__forge_stock__, l0)
        knownwrong.disable(CORR, LR)
        self.assertIs(statistics.correlation, c0)
        self.assertIs(statistics.linear_regression, l0)
        self.assertIn("correlation", statistics.__dict__)
        self.assertEqual(statistics.correlation([1e200, 2e200, 3e200], [1, 2, 3]), 0.0)   # stock again

    # ---- fix round (hostile check 2026-12-07): each test failed before the fix
    def test_exact_zero_correlation_is_plus_zero(self):
        import math
        cases = [([1e-200, 2e-200, 3e-200, 4e-200], [1, -1, -1, 1]),          # stock: spurious StatisticsError
                 ([1.5e308, 1.5e308, -1.5e308, -1.5e308], [1, -1, -1, 1])]    # stock: OverflowError in fsum
        for x, y in cases:
            self.assertEqual(_call(statistics.correlation, x, y)[0], "raise")
        with knownwrong.enabled(CORR, LR):
            for x, y in cases:
                r = statistics.correlation(x, y)
                self.assertEqual(r, 0.0)
                self.assertEqual(math.copysign(1.0, r), 1.0, (x, y))           # +0.0, not -0.0

    def test_weakly_correlated_zone_regression_is_exact(self):
        x, y = [1e160, 2e160, 3e160, 4e160], [1, -1, -1, 1 + 2 ** -45]
        X, Y = [Fraction(v) for v in x], [Fraction(v) for v in y]
        mx, my = sum(X) / 4, sum(Y) / 4
        s = sum((a - mx) * (b - my) for a, b in zip(X, Y)) / sum((a - mx) ** 2 for a in X)
        b = my - s * mx
        st = statistics.linear_regression(x, y)
        self.assertEqual(st.slope, 0.0)                                          # stock: slope lost
        with knownwrong.enabled(CORR, LR):
            got = statistics.linear_regression(x, y)
        self.assertEqual(got.slope.hex(), float(s).hex())                        # 8.56e-175
        self.assertEqual(got.intercept.hex(), float(b).hex())                    # -1.4e-14 (stock: +7.1e-15)
        self.assertLess(got.intercept, 0.0)

    def test_text_has_no_cost_figures_and_bench_covers_the_call_forms(self):
        # round 4 text rule: cost is measured by knownwrong bench, never written down (failed before: figures in text)
        import re
        from knownwrong.patches import py_statistics_correlation as m
        figure = re.compile(r"\d\s*x\b|\btimes (stock|slower|faster)|microsec|\bus\b|µs|\bms\b|\bratio", re.I)
        texts = {"module docstring": m.__doc__}
        for pid in (CORR, LR):
            p = core.get(pid)
            texts.update({pid + " claim": p.claim, pid + " limits": p.limits, pid + " notes": p.notes})
            self.assertIsInstance(p.verify_quote, str, pid)     # filled from the hostile check at the merge
            self.assertIn("knownwrong bench", p.limits, pid)
        for fn in (m.correlation_replacement, m.linear_regression_replacement, m._lr_exact, m._correlation_exact):
            texts[fn.__name__] = fn.__doc__ or ""
        for where, t in texts.items():
            self.assertIsNone(figure.search(t), (where, figure.search(t)))
            for old in ("round 3", "fix round", "left to the core", "hostile check (", "4,045"):
                self.assertNotIn(old, t, where)
        for pid, need in ((CORR, ("tiny", "ordinary", "large", "falls back", "inf/nan", "overflow")),
                          (LR, ("tiny", "ordinary", "large", "falls back", "inf/nan", "overflow", "proportional",
                                "constant y", "sxy underflow", "sxy exactly zero"))):
            names = " | ".join(w[0] for w in core.get(pid).bench())
            for k in need:
                self.assertIn(k, names, pid)

    def test_bench_workloads_run_through_the_enabled_wrapper(self):
        for pid, name in ((CORR, "correlation"), (LR, "linear_regression")):
            p = core.get(pid)
            stock = getattr(statistics, name)
            wl = p.bench()
            with knownwrong.enabled(pid):
                w = getattr(statistics, name)
                for label, a, k in wl:
                    so, no = stock(*a, **k), w(*a, **k)
                    if "(stock right)" in label or label.startswith(("tiny", "ordinary", "large", "falls back",
                                                                     "inf/nan", "ints")):
                        self.assertTrue(p.equal(so, no, a, k) or label.startswith("inf/nan"), (pid, label))
                st = core.active()[pid]
            self.assertEqual(st.get("replacement_failed", 0) + st.get("guard_raised", 0), 0, pid)
            self.assertEqual(st["fallback"], sum(1 for w_ in wl if w_[0].startswith("falls back")), pid)

    # ---- round 4 (third hostile check): each test failed before the change
    def test_sxy_underflow_slope_is_exact(self):
        def exact(x, y, prop):
            X, Y = [Fraction(v) for v in x], [Fraction(v) for v in y]
            n = len(X)
            mx, my = (Fraction(0), Fraction(0)) if prop else (sum(X) / n, sum(Y) / n)
            s = sum((u - mx) * (v - my) for u, v in zip(X, Y)) / sum((u - mx) ** 2 for u in X)
            b = Fraction(0) if prop else my - s * mx
            return float(s).hex(), float(b).hex(), s, b

        def within(got, ex):                      # the claim's tolerance: each within 1e-12 relative
            t = Fraction(1e-12)
            return (abs(Fraction(got.slope) - ex[2]) <= t * abs(ex[2])
                    and abs(Fraction(got.intercept) - ex[3]) <= t * abs(ex[3]))

        a = 1.4142e-162
        cases = [([1.0, 0.0] + [a] * 100, [0.0, 1.0] + [a] * 100, False),
                 ([1.0, 0.0] + [a] * 100, [0.0, 1.0] + [a] * 100, True)]
        rng = random.Random(3)
        for i in range(300):                      # the hostile check's family (probe_sub.py)
            k = rng.randint(1, 6)
            u = [rng.uniform(1, 2) * 10.0 ** rng.uniform(-160, -154) * rng.choice((-1, 1)) for _ in range(k)]
            v = [rng.uniform(1, 2) * 10.0 ** rng.uniform(-160, -154) * rng.choice((-1, 1)) for _ in range(k)]
            x, y, prop = [1.0, 0.0] + u, [0.0, 1.0] + v, i % 2 == 0
            if not prop:
                x, y = x + [-1.0, 0.0], y + [0.0, -1.0]
            cases.append((x, y, prop))
        st1 = statistics.linear_regression(*cases[1][:2], proportional=True)
        self.assertEqual(st1.slope, 0.0)                                         # stock: slope lost (exact 2e-322)
        self.assertNotEqual(exact(*cases[1])[0], (0.0).hex())
        want = [(statistics.linear_regression(x, y, proportional=p), exact(x, y, p)) for x, y, p in cases]
        self.assertGreater(sum(not within(s, e) for s, e in want), 100)          # stock off by more than 1e-12
        with knownwrong.enabled(CORR, LR):
            for (x, y, p), (s, e) in zip(cases, want):
                got = statistics.linear_regression(x, y, proportional=p)
                g = (got.slope.hex(), got.intercept.hex())
                if g != e[:2]:                    # not the exact pair: only stock's own pair, and only when close
                    self.assertEqual(g, (s.slope.hex(), s.intercept.hex()), (x[:3], y[:3], p))
                    self.assertTrue(within(s, e), (x[:3], y[:3], p))
            st = core.active()[LR]
        self.assertEqual(st, {"replaced": len(cases), "fallback": 0})

    def test_stock_routed_errors_carry_no_chained_context(self):
        inf = float("inf")
        cases = [("correlation", [1.0, inf, -inf], [1, 2, 3], {}),               # fsum ValueError
                 ("correlation", [2 ** 1100, 1, 2], [1, 2, 3], {}),              # int beyond the float range
                 ("correlation", [1, 1, 1], [1, 2, 3], {}),                      # constant (context as stock's)
                 ("linear_regression", [1.0, inf, -inf], [1, 2, 3], {}),
                 ("linear_regression", [2 ** 1100, 1, 2], [1, 2, 3], {}),
                 ("linear_regression", [2 ** 600, 1], [2 ** 600, 1], {"proportional": True}),   # sumprod + 0.0
                 ("linear_regression", [5, 5, 5], [1, 2, 3], {})]

        def err(f, x, y, kw):
            try:
                f(x, y, **kw)
            except Exception as e:  # noqa: BLE001
                return type(e), str(e), type(e.__context__), type(e.__cause__)
            self.fail("no error")

        want = [err(getattr(statistics, f), x, y, kw) for f, x, y, kw in cases]
        with knownwrong.enabled(CORR, LR):
            got = [err(getattr(statistics, f), x, y, kw) for f, x, y, kw in cases]
        for w, g, c in zip(want, got, cases):
            self.assertEqual(w, g, c)

    def test_guard_never_raises(self):
        from unittest import mock
        from knownwrong.patches import py_statistics_correlation as m
        with mock.patch.object(core, "all_exact", side_effect=RuntimeError("forced")):   # an error inside the guard
            for g in (m.guard_correlation, m.guard_linear_regression):
                ok, why = g([1.0, 2.0], [3.0, 4.0])
                self.assertFalse(ok)
                self.assertTrue(why.startswith("guard error:"), why)

    # ---- round 5 (fourth hostile check): each test failed before the change
    def test_mean_underflow_takes_exact_path(self):
        def exact(x, y):
            X, Y = [Fraction(v) for v in x], [Fraction(v) for v in y]
            mx, my = sum(X) / len(X), sum(Y) / len(Y)
            s = sum((a - mx) * (b - my) for a, b in zip(X, Y)) / sum((a - mx) ** 2 for a in X)
            return float(s).hex(), float(my - s * mx).hex()

        p, q = 2.0 ** -600, 2.0 ** -400
        cases = [([1e-100, -1e-100, 5e-324], [1e150, -1e150, 0.0]),                # fsum(x)/3 underflows to 0.0
                 ([0.0, 1.76e-135, -1.76e-135, 0.0, 5e-324, 0.0],
                  [0.0, 2.41e139, -2.41e139, 1.75e-51, 0.0, 0.0]),                  # stock's intercept has the wrong sign
                 ([1.0, -1.0, 5 * p, 0.0, 0.0], [p, -p, 0.0, q, -q])]               # slope*xbar underflows to 0.0
        want = [exact(x, y) for x, y in cases]
        stock = [statistics.linear_regression(x, y) for x, y in cases]
        for s, w in zip(stock, want):
            self.assertNotEqual((s.slope.hex(), s.intercept.hex()), w)
        with knownwrong.enabled(CORR, LR):
            got = [statistics.linear_regression(x, y) for x, y in cases]
        for g, w, c in zip(got, want, cases):
            self.assertEqual((g.slope.hex(), g.intercept.hex()), w, c)
        self.assertEqual(got[0].intercept, -1.6468854861374885e-74)

    def test_guard_runs_no_code_of_the_callers_types(self):
        import warnings
        calls = []

        class M(type):
            def __hash__(cls):
                calls.append("hash")
                return type.__hash__(cls)

            def __eq__(cls, other):
                calls.append("eq")
                return type.__eq__(cls, other)

            def __instancecheck__(cls, inst):
                calls.append("instancecheck")
                return type.__instancecheck__(cls, inst)

        class F(float, metaclass=M):
            pass

        class L(list, metaclass=M):
            pass

        x, y = [F(1.0), F(2.0), F(3.5)], [2.0, 1.0, 4.0]
        lx = L([1.0, 2.0, 3.5])
        inputs = [((x, y), {}), ((lx, y), {}), ((y, x), {})]
        want_c = [_bits(_call(statistics.correlation, *a, **k)) for a, k in inputs]
        want_l = [_bits(_call(statistics.linear_regression, *a, **k)) for a, k in inputs]
        base = len(calls)
        from knownwrong.patches import py_statistics_correlation as m
        for a, k in inputs:
            self.assertFalse(m.guard_correlation(*a, **k)[0])
            self.assertFalse(m.guard_linear_regression(*a, **k)[0])
        self.assertEqual(calls[base:], [])
        with warnings.catch_warnings(record=True) as wr, knownwrong.enabled(CORR, LR):
            warnings.simplefilter("always")
            base = len(calls)
            got_c = [_bits(_call(statistics.correlation, *a, **k)) for a, k in inputs]
            got_l = [_bits(_call(statistics.linear_regression, *a, **k)) for a, k in inputs]
            in_calls = calls[base:]
            st = core.active()
        self.assertEqual(in_calls, [])          # stock itself runs none of M's methods on these inputs either
        self.assertEqual(want_c, got_c)
        self.assertEqual(want_l, got_l)
        self.assertEqual(st[CORR], {"replaced": 0, "fallback": 3})
        self.assertEqual(st[LR], {"replaced": 0, "fallback": 3})
        self.assertEqual(wr, [])

    def test_docstring_has_no_false_sentences(self):
        from knownwrong.patches import py_statistics_correlation as m
        doc = m.__doc__
        for gone in ("~1e-9", "2**-511 give sxx == 0", "no other intermediate is subnormal", "1.3e154"):
            self.assertNotIn(gone, doc)
        self.assertIn("2**-537", doc)
        self.assertIn("OverflowError", core.get(CORR).claim)
        self.assertIn("slope*xbar", core.get(LR).claim)
        self.assertNotIn("hostile", m._broken_cases.__doc__)

    # ---- round 3 (second hostile check, 2026-12-07): failed before the fix (RecursionError)
    def test_stock_routed_inputs_under_outer_wrapper_added_after_enable(self):
        from unittest import mock
        inf, nan = float("inf"), float("nan")
        cases = [("correlation", [1, 1, 1], [1, 2, 3], {}),                  # constant: StatisticsError
                 ("correlation", [1, 2, inf], [1, 2, 3], {}),                # nan
                 ("correlation", [1.0, 2.0, nan], [1, 2, 3], {}),
                 ("correlation", [2 ** 60, 2 ** 60 + 1, 2 ** 61], [1, 2, 3], {}),   # int above 2**53
                 ("linear_regression", [5, 5, 5], [1, 2, 3], {}),            # x is constant
                 ("linear_regression", [1, 2, inf], [1, 2, 3], {}),
                 ("linear_regression", [1, 2, 3], [1, 2, nan], {"proportional": True}),
                 ("linear_regression", [2 ** 60, 2 ** 60 + 1, 2 ** 61], [1, 2, 3], {}),
                 ("linear_regression", [0.0, 0.0, 0.0], [1, 2, 3], {"proportional": True})]
        want = [_bits(_call(getattr(statistics, f), x, y, **kw)) for f, x, y, kw in cases]
        self.assertTrue(any(w[0] == "raise" for w in want))
        for outer in ("mock", "closure"):
            with knownwrong.enabled(CORR, LR):
                W = {f: getattr(statistics, f) for f in ("correlation", "linear_regression")}
                with contextlib.ExitStack() as es:
                    for f, w in W.items():
                        if outer == "mock":
                            es.enter_context(mock.patch.object(statistics, f, wraps=w))
                        else:
                            es.enter_context(mock.patch.object(statistics, f, lambda *a, _w=w, **k: _w(*a, **k)))
                    got = [_bits(_call(getattr(statistics, f), x, y, **kw)) for f, x, y, kw in cases]
                st = core.active()
            for w, g, c in zip(want, got, cases):
                self.assertNotEqual(g[0:2], ("raise", RecursionError), (outer, c))
                self.assertEqual(w, g, (outer, c))
            # one pass each: no recursion, no replacement failure; stock's errors come out as raised-like-stock
            self.assertEqual(st[CORR], {"replaced": 3, "fallback": 0, "replacement_raised_like_stock": 1}, outer)
            self.assertEqual(st[LR], {"replaced": 3, "fallback": 0, "replacement_raised_like_stock": 2}, outer)

    def test_replacement_uses_stock_captured_at_enable(self):
        from knownwrong.patches import py_statistics_correlation as m
        with knownwrong.enabled(CORR, LR):
            self.assertIs(core.stock_callable(CORR), statistics.correlation.__forge_stock__)
            self.assertIs(m._stock_of(CORR, "correlation"), core.stock_callable(CORR))
            self.assertIs(m._stock_of(LR, "linear_regression"), core.stock_callable(LR))
        self.assertIs(m._stock_of(CORR, "correlation"), statistics.correlation)   # not active: the stock function

    def test_both_patches_found_by_core_patches(self):
        ps = core.patches()
        self.assertIn(CORR, ps)
        self.assertIn(LR, ps)
        from knownwrong.patches import py_statistics_linear_regression as reg
        from knownwrong.patches.py_statistics_correlation import PATCH_LINEAR_REGRESSION
        self.assertIs(reg.PATCH, PATCH_LINEAR_REGRESSION)

    def test_tampered_source_refused(self):
        import dataclasses
        p = core.get(CORR)
        bad = dataclasses.replace(p, id="py-statistics-correlation-tampered",
                                  pin_values=lambda stock: dict(p.pin_values(stock),
                                                                **{"statistics._sqrtprod (inspect.getsource)": "0" * 64}))
        ok, msg, _ = core.check(bad, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("does not match", msg)


if __name__ == "__main__":
    unittest.main()
