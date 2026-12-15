"""Certificate of the numpy-isclose-int64 patch, enabled calls that fix stock (isclose, allclose, assert_allclose),
identity with stock where stock is right, the guard's fall-backs, shadow mode, and exact restore after disable."""
import io
import json
import os
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "numpy-isclose-int64"
BIG = 2 ** 62


def _run(f, *a, **k):
    """(outcome, warnings) of one call: the value with its type/dtype/shape, or the error type and message."""
    import numpy as np
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with redirect_stdout(buf):
            try:
                r = f(*a, **k)
                if type(r) is np.ndarray:
                    out = ("ok", np.ndarray, str(r.dtype), r.shape, r.tolist())
                else:
                    out = ("ok", type(r), repr(r))
            except Exception as e:
                out = ("err", type(e), str(e))
    return out, [(x.category, str(x.message)) for x in w], buf.getvalue()


def _snap(x):
    import numpy as np
    if type(x) is np.ndarray:
        return ("nd", str(x.dtype), x.shape, x.tobytes(), x.flags.writeable)
    return ("v", type(x), repr(x))


class TestNumpyIscloseInt64(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_hashes_match_installed_source(self):
        ok, msg, facts = core.check(PID, run_certificate=False)
        self.assertTrue(ok, msg)
        self.assertEqual(facts["target_kind"], "numpy dispatcher")

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        import numpy._core.numeric as N
        a, b = BIG + 1, BIG
        self.assertTrue(bool(np.isclose(a, b, rtol=0, atol=0)))                  # stock: wrong True
        self.assertTrue(np.allclose(np.array([a]), np.array([b]), rtol=0, atol=0))
        np.testing.assert_allclose(np.array([a]), np.array([b]), rtol=0, atol=0)  # stock: passes, wrongly
        with knownwrong.enabled(PID):
            r = np.isclose(a, b, rtol=0, atol=0)
            self.assertIs(type(r), np.bool_)
            self.assertFalse(bool(r))
            self.assertFalse(bool(np.isclose(np.int64(a), np.int64(b), rtol=0, atol=0)))
            self.assertFalse(bool(N.isclose(a=np.uint64(a), b=np.uint64(b), rtol=0.0, atol=0.0)))
            r = np.isclose(np.array([a, 3, a]), np.array([b, 3, a]), 0, 0)
            self.assertEqual((type(r), r.dtype, r.tolist()), (np.ndarray, np.dtype(bool), [False, True, True]))
            self.assertFalse(np.allclose(np.array([a]), np.array([b]), rtol=0, atol=0))
            self.assertIs(type(np.allclose(np.array([a]), np.array([b]), rtol=0, atol=0)), bool)
            with self.assertRaises(AssertionError):
                np.testing.assert_allclose(np.array([a]), np.array([b]), rtol=0, atol=0)
            # opposite signs below 2**53: the float64 difference rounds
            x, y = np.int64(2 ** 53 - 1), np.int64(-(2 ** 53 - 2))
            self.assertTrue(bool(N.isclose.__forge_stock__(x, y, rtol=0, atol=float(2 ** 54 - 4))))
            self.assertFalse(bool(np.isclose(x, y, rtol=0, atol=float(2 ** 54 - 4))))
            # default tolerances, near the threshold rtol*|b| at 2**62 (stock's error there is about 1e3)
            bb = np.int64(BIG)
            t = int(1e-5 * BIG)                    # below the exact threshold 1e-8 + 1e-5 * 2**62 by a margin
            for d, want in ((t - 600, True), (t + 2000, False)):
                self.assertEqual(bool(np.isclose(bb + np.int64(d), bb)), want, d)
            st = core.active()[PID]
        self.assertEqual(st["fallback"], 0)
        self.assertGreaterEqual(st["replaced"], 9)

    def test_identical_to_stock_where_stock_is_right(self):
        """Value, type, dtype, shape, warnings and their count, printed text, errors and messages, argument state."""
        import numpy as np
        from knownwrong.patches.numpy_isclose_int64 import oracle
        stock = np.isclose
        rng = np.random.default_rng(11)
        calls = []
        for t in range(600):
            n = int(rng.integers(1, 9))
            a = rng.integers(-2 ** 62, 2 ** 62, n, dtype=np.int64)
            b = a + rng.integers(-2 ** 20, 2 ** 20, n, dtype=np.int64) if t % 2 else a.copy()
            kw = ({}, dict(rtol=0, atol=0), dict(rtol=1e-3), dict(atol=5, rtol=0), dict(equal_nan=True))[t % 5]
            if t % 7 == 0:
                a, b = int(a[0]), int(b[0])
            elif t % 7 == 1:
                b = b.astype(np.uint64) if (b >= 0).all() else b.astype(">i8")
            calls.append(((a, b), kw))
        n_right = 0
        want = [_run(stock, *a, **k) for a, k in calls]
        with knownwrong.enabled(PID):
            for ((a, b), k), w in zip(calls, want):
                before = (_snap(a), _snap(b))
                got = _run(np.isclose, a, b, **k)
                self.assertEqual((_snap(a), _snap(b)), before)
                ex, band = oracle(a, b, rtol=k.get("rtol", 1e-5), atol=k.get("atol", 1e-8))
                s = np.asarray(np.isclose.__forge_stock__(a, b, **k), dtype=bool)
                if ((s == np.asarray(ex)) | np.asarray(band)).all():
                    n_right += 1
                    self.assertEqual(got, w, (a, b, k))
                self.assertEqual(got[1:], w[1:])               # no warning or printed text of its own
            st = core.active()[PID]
        self.assertGreater(n_right, 500)
        self.assertGreater(st["replaced"], 500)

    def test_guard_falls_back_to_stock(self):
        import numpy as np
        p = core.get(PID)
        big = np.array([BIG + 1, BIG], dtype=np.int64)
        ref = np.array([BIG, BIG], dtype=np.int64)
        cases = [
            ((big.tolist(), ref.tolist()), {}, "lists"),
            ((tuple(big.tolist()), ref), {}, "tuple"),
            ((big.astype(float), ref), {}, "float operand"),
            ((big, ref.astype(float)), {}, "float reference"),
            ((np.array([True, False]), np.array([True, True])), {}, "bool arrays"),
            ((np.ma.masked_array(big), ref), {}, "masked array"),
            ((big, ref), dict(rtol=-1e-5), "negative rtol"),
            ((big, ref), dict(atol=np.nan), "nan atol (stock warns)"),
            ((big, ref), dict(atol=np.inf, rtol=0), "inf atol"),
            ((big, ref), dict(rtol=np.array([0.0, 0.0]), atol=0), "array rtol"),
            ((big, ref), dict(rtol=1e-320, atol=0), "tiny rtol"),
            ((big, ref), dict(atol=1e300, rtol=0), "huge atol"),
            ((big, ref), dict(atol=np.float32(0)), "float32 atol"),
            ((big, ref), dict(equal_nan=1), "equal_nan not a bool"),
            ((big, ref), dict(rtol=True), "bool rtol"),
            ((np.array([1, 2]), np.array([1, 3])), {}, "small values"),
            ((np.array([1, 2], dtype=np.int32), np.array([1, 3], dtype=np.uint16)), {}, "small dtypes"),
            ((np.array([], dtype=np.int64), np.array([], dtype=np.int64)), {}, "empty"),
            ((2 ** 64 + 1, 2 ** 64), {}, "Python int above uint64"),
            ((big, np.array([BIG, BIG, BIG])), {}, "shapes that do not broadcast"),
            ((np.array([1, 2], dtype="m8[s]"), np.array([1, 2], dtype="m8[s]")), dict(atol=0), "timedelta"),
            ((np.array(["a"]), np.array(["a"])), {}, "strings"),
            ((big, ref), dict(rtol=0, atol=2 ** 64), "int atol 2**64 (stock: TypeError)"),
            ((BIG + 1, BIG), dict(rtol=2 ** 64, atol=0), "int rtol 2**64 (stock: TypeError)"),
            ((big, ref), dict(atol=2 ** 100), "int atol 2**100 (stock: TypeError)"),
        ]
        want = [_run(np.isclose, *a, **k) for a, k, _ in cases]
        with knownwrong.enabled(PID):
            for (a, k, label), w in zip(cases, want):
                self.assertFalse(p.guard(*a, **k)[0], label)
                self.assertEqual(_run(np.isclose, *a, **k), w, label)
            with self.assertRaises(TypeError):
                np.isclose(big)                                   # does not bind: the core sends it to stock
            st = core.active()[PID]
        self.assertEqual(st["replaced"], 0)
        self.assertEqual(st["fallback"], len(cases) + 1)

    def test_int_tolerance_below_2_64_is_covered_and_2_64_goes_to_stock(self):
        import numpy as np
        p = core.get(PID)
        a, b = np.array([BIG + 1, -2 ** 63]), np.array([-BIG, 2 ** 63 - 1])
        self.assertEqual(np.isclose(a, b, rtol=0, atol=2 ** 63).tolist(), [True, False])  # stock: |d| = 2**63+1
        for k in (dict(rtol=0, atol=2 ** 64), dict(rtol=2 ** 64, atol=0)):
            with self.assertRaises(TypeError):
                np.isclose(a, b, **k)                               # stock
        want = [_run(np.isclose, a, b, **k) for k in (dict(rtol=0, atol=2 ** 64), dict(rtol=2 ** 64, atol=0))]
        with knownwrong.enabled(PID):
            for k, w in zip((dict(rtol=0, atol=2 ** 64), dict(rtol=2 ** 64, atol=0)), want):
                self.assertFalse(p.guard(a, b, **k)[0])
                self.assertEqual(_run(np.isclose, a, b, **k), w)
            self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": 2})
            self.assertTrue(p.guard(a, b, rtol=0, atol=2 ** 64 - 1)[0])
            self.assertEqual(np.isclose(a, b, rtol=0, atol=2 ** 64 - 1).tolist(), [True, True])
            self.assertEqual(np.isclose(a, b, rtol=0, atol=2 ** 63).tolist(), [False, False])   # exact
            self.assertEqual(core.active()[PID]["replaced"], 2)

    def test_lists_fixed_through_assert_allclose_not_through_isclose(self):
        import numpy as np
        a, b = [BIG + 1, 7], [BIG, 7]
        with knownwrong.enabled(PID):
            self.assertTrue(bool(np.all(np.isclose(a, b, rtol=0, atol=0))))   # lists: stock, still wrong
            self.assertTrue(np.allclose(a, b, rtol=0, atol=0))
            with self.assertRaises(AssertionError):
                np.testing.assert_allclose(a, b, rtol=0, atol=0)             # turned into arrays: fixed

    def test_band_between_the_two_thresholds_keeps_stock(self):
        """|a-b| between the exact threshold and stock's float64 threshold: the documentation does not decide it."""
        import numpy as np
        from knownwrong.patches.numpy_isclose_int64 import oracle
        a, b, atol = 2 ** 53 + 1, 0, 2 ** 53 + 1          # Python int atol rounds to 2**53 in float64
        ex, band = oracle(a, b, rtol=0, atol=atol)
        self.assertTrue(band)
        s = np.isclose(a, b, rtol=0, atol=atol)
        with knownwrong.enabled(PID):
            self.assertTrue(core.get(PID).guard(a, b, rtol=0, atol=atol)[0])
            r = np.isclose(a, b, rtol=0, atol=atol)
        self.assertIs(type(r), type(s))
        self.assertEqual(bool(r), bool(s))

    def test_small_values_go_to_stock_which_rounds_only_the_threshold(self):
        """Check 2: within 2**52 stock is not exact (it rounds the threshold), it computes |a - b| exactly; the text
        must say so, and isclose(4, 3, rtol=0.3333333333333333, atol=0) keeps stock's True (a band element)."""
        import inspect
        import numpy as np
        from knownwrong.patches import numpy_isclose_int64 as mod
        p = core.get(PID)
        kw = dict(rtol=0.3333333333333333, atol=0)
        for a, b in ((4, 3), (np.array([4], dtype=np.int64), np.array([3], dtype=np.int64))):
            ok, why = p.guard(a, b, **kw)
            self.assertFalse(ok)
            self.assertEqual(why, "every value is within 2**52 in size: stock computes |a - b| exactly there")
            ex, band = mod.oracle(a, b, **kw)
            self.assertFalse(bool(np.ravel(ex)[0]))
            self.assertTrue(bool(np.ravel(band)[0]))
            s = _run(np.isclose, a, b, **kw)
            with knownwrong.enabled(PID):
                r = _run(np.isclose, a, b, **kw)
            self.assertEqual(r, s)
            self.assertTrue(bool(np.ravel(np.isclose(a, b, **kw))[0]))
        text = " ".join((p.claim, p.limits, p.notes, inspect.getsource(mod)))
        for false in ("which is exact there", "float64 arithmetic is exact", "arithmetic is exact there"):
            self.assertNotIn(false, text)
        self.assertIn("go to stock, which computes |a - b| exactly there, so its answer differs from the exact test "
                      "only between the two thresholds, where the answer is stock's anyway.", p.limits)

    def test_no_warning_and_no_error_from_errstate_or_filters_inside_the_guard(self):
        import numpy as np
        a = np.array([BIG + 1, 2 ** 63 - 1, -2 ** 63], dtype=np.int64)
        b = np.array([BIG, -2 ** 63, 2 ** 63 - 1], dtype=np.int64)
        with knownwrong.enabled(PID):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with np.errstate(all="raise"):
                    r = np.isclose(a, b, rtol=0, atol=0)
                    r2 = np.isclose(np.uint64(2 ** 64 - 1), -1, rtol=1e-200, atol=2.0 ** 200)
            self.assertEqual(core.active()[PID], {"replaced": 2, "fallback": 0})
        self.assertEqual(r.tolist(), [False, False, False])
        self.assertTrue(bool(r2))

    def test_shadow_returns_stocks_answer(self):
        import numpy as np
        from knownwrong.shadow import shadow
        a = np.array([BIG + 1, 5], dtype=np.int64)
        b = np.array([BIG, 5], dtype=np.int64)
        before = (_snap(a), _snap(b))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                out, w, printed = _run(np.isclose, a, b, rtol=0, atol=0)
                same_out = _run(np.isclose, a, a.copy(), rtol=0, atol=0)
            self.assertEqual(out[4], [True, True])               # stock's (wrong) answer
            self.assertEqual((w, printed), ([], ""))
            self.assertEqual(same_out[0][4], [True, True])
            self.assertEqual((_snap(a), _snap(b)), before)
            with open(led, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f]
        finally:
            os.remove(led)
        self.assertEqual(len(lines), 2)
        self.assertEqual([x["same"] for x in lines], [False, True])

    def test_all_patches_enabled_together(self):
        import numpy as np
        on = knownwrong.enable()
        self.assertIn(PID, on)
        self.assertFalse(bool(np.isclose(BIG + 1, BIG, rtol=0, atol=0)))
        self.assertTrue(bool(np.isclose(BIG, BIG, rtol=0, atol=0)))

    def test_inputs_not_of_exact_plain_types_go_to_stock_with_its_fault(self):
        import enum
        import numpy as np

        class E(enum.IntEnum):
            A = BIG + 1

        class A(np.ndarray):
            pass
        cases = [(E.A, BIG), (np.array([BIG + 1]).view(A), np.array([BIG])), ([BIG + 1], [BIG]),
                 (np.array([BIG + 1]), np.array([float(BIG)]))]
        with knownwrong.enabled(PID):
            for a, b in cases:
                self.assertTrue(bool(np.all(np.isclose(a, b, rtol=0, atol=0))), type(a))     # still stock's
            self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": len(cases)})

    def test_guard_never_raises(self):
        from unittest import mock
        import numpy as np
        p = core.get(PID)

        def boom(*a, **k):
            raise RuntimeError("boom")
        with mock.patch.object(np, "broadcast_shapes", boom):
            ok, why = p.guard(np.array([BIG]), np.array([[BIG]]))
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error"), why)

    def test_defaults_are_stocks(self):
        import inspect
        import numpy as np
        from knownwrong.patches.numpy_isclose_int64 import _DEFAULTS, _NAMES
        sig = inspect.signature(np.isclose)
        self.assertEqual(tuple(sig.parameters), _NAMES)
        for k, v in _DEFAULTS.items():
            d = sig.parameters[k].default
            self.assertIs(type(d), type(v))
            self.assertEqual(d, v)

    def test_bench_workloads_take_the_route_their_name_says(self):
        import numpy as np
        p = core.get(PID)
        wl = p.bench()
        names = [w[0] for w in wl]
        for prefix in ("tiny:", "ordinary:", "large:", "falls back:"):
            self.assertTrue(any(n.startswith(prefix) for n in names), (prefix, names))
        want = [np.isclose(*a, **k) for _, a, k in wl]
        with knownwrong.enabled(PID):
            for (name, a, k), s in zip(wl, want):
                before = dict(core.active()[PID])
                r = np.isclose(*a, **k)
                route = "fallback" if name.startswith("falls back:") else "replaced"
                self.assertEqual(core.active()[PID][route], before[route] + 1, name)
                self.assertTrue(p.equal(s, r, a, k), name)

    def test_text_has_no_cost_figures(self):
        import inspect
        import re
        from knownwrong.patches import numpy_isclose_int64 as mod
        p = core.get(PID)
        text = " ".join((p.claim, p.limits, p.notes, inspect.getsource(mod)))
        cost = re.compile(r"\b\d+(\.\d+)?\s*x\b|\d\s*(us|µs|ms)\b|microsecond|\btimes (faster|slower)\b|"
                          r"\babout \d+(\.\d+)? times\b|\bmin of \d", re.I)
        self.assertIsNone(cost.search(text), cost.search(text) and cost.search(text).group(0))
        self.assertIsInstance(p.verify_quote, str)      # filled from the hostile check at the merge
        self.assertIn("knownwrong bench", p.limits)

    def test_exact_restore_after_disable(self):
        import numpy as np
        import numpy._core as C
        import numpy._core.numeric as N
        s = N.isclose
        self.assertIs(np.isclose, s)
        self.assertIs(C.isclose, s)
        knownwrong.enable(PID)
        self.assertIsNot(N.isclose, s)
        self.assertIs(np.isclose, N.isclose)
        self.assertIs(C.isclose, N.isclose)
        self.assertIs(N.isclose._implementation, s._implementation)
        held = np.isclose
        knownwrong.disable(PID)
        for m in (np, C, N):
            self.assertIs(m.isclose, s)
        self.assertTrue(bool(np.isclose(BIG + 1, BIG, rtol=0, atol=0)))     # stock behaviour is back
        self.assertTrue(bool(held(BIG + 1, BIG, rtol=0, atol=0)))           # an outliving wrapper calls stock


if __name__ == "__main__":
    unittest.main()
