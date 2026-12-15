"""Certificate of the scipy-coo-setitem-duplicates patch, the fixed calls, identity with stock, fall-backs, restore."""
import json
import os
import tempfile
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "scipy-coo-setitem-duplicates"


def _np_sp():
    import numpy as np
    import scipy.sparse as sp
    return np, sp


class TestScipyCooSetitemDuplicates(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import oracle
        cases = [
            ((2, 2), ([0, 0], [1, 1]), [3, 4]),                       # the audit's minimal example
            ((2, 2), ([0, 0], [1, 1]), [3, 0]),                       # last write is a zero
            ((2, 2), ([0, -2], [1, 1]), [3, 4]),                      # repeat through a negative index
            ((2, 3), ([0, 0], slice(None)), [[1, 2, 3], [4, 5, 6]]),  # array + slice
            ((2, 3), (0, [1, 1]), [1, 2]),                            # int + array
            ((2, 3), [0, 0], [[1, 2, 3], [4, 5, 6]]),                 # implicit trailing slice
            ((4,), [1, 1, 2], [3, 4, 5]),                             # 1-D
            ((2, 2, 2), ([1, 1], [0, 0], [1, 1]), [3, 4]),            # 3-D
            ((2, 3, 2), ([1, 1], slice(None), [0, 0]), np.arange(6.0).reshape(2, 3)),   # non-adjacent arrays
        ]
        for shape, key, x in cases:
            A0 = sp.coo_array(np.zeros(shape, dtype=np.int64))
            want = oracle(A0, key, x)
            dense = np.zeros(shape, dtype=np.int64)
            dense[key] = np.asarray(x, dtype=np.int64)
            self.assertTrue(np.array_equal(want, dense), (key, "oracle vs numpy"))
            S = A0.copy()
            S[key] = x
            self.assertFalse(np.array_equal(S.toarray(), want), (key, "stock is expected wrong here"))
            with knownwrong.enabled(PID):
                R = A0.copy()
                R[key] = x
                self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
            self.assertTrue(np.array_equal(R.toarray(), want), (key, R.toarray(), want))
            self.assertEqual(R.dtype, A0.dtype)
            self.assertIs(type(R), sp.coo_array)

    def test_identical_to_stock_where_stock_is_right(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import _same_internals
        rng = np.random.default_rng(5)
        n_repl = n_fb = 0
        for t in range(300):
            shape = (int(rng.integers(2, 7)), int(rng.integers(2, 7)))
            A0 = sp.coo_array((rng.integers(-2, 3, shape) * (rng.random(shape) < 0.5)).astype(np.float64))
            m = int(rng.integers(1, 8))
            if t % 2:     # distinct positions: the guard sends these to stock
                flat = rng.permutation(shape[0] * shape[1])[:m]
                key = (flat // shape[1], flat % shape[1])
                x = rng.integers(-3, 4, flat.size).astype(np.float64)
            else:         # repeated positions that all receive the same value: stock is right, replacement runs
                r, c = rng.integers(0, shape[0], m), rng.integers(0, shape[1], m)
                key = (np.concatenate([r, r]), np.concatenate([c, c]))
                v = (r * 7 + c).astype(np.float64) * (rng.random(m) < 0.8)
                x = np.concatenate([v, v])
                d = {}
                for i, j, val in zip(key[0], key[1], x):
                    d.setdefault((i, j), set()).add(val)
                if any(len(s) > 1 for s in d.values()):
                    continue
            S = A0.copy()
            S[key] = x
            with knownwrong.enabled(PID):
                R = A0.copy()
                R[key] = x
                st = core.active()[PID]
            n_repl += st["replaced"]
            n_fb += st["fallback"]
            self.assertTrue(_same_internals(S, R), (t, key, x))
        self.assertGreater(n_repl, 50)
        self.assertGreater(n_fb, 100)

    def test_same_warnings_and_exceptions(self):
        np, sp = _np_sp()

        def run(A, key, x):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    A[key] = x
                    out = A.toarray().tolist()
                except Exception as e:  # noqa: BLE001
                    out = (type(e), str(e))
            return out, [(x_.category, str(x_.message)) for x_ in w]

        calls = [
            (np.zeros((2, 2)), ([0, 0], [1, 1]), np.array([1 + 2j, 3 + 4j])),   # ComplexWarning
            (np.zeros((2, 2), np.int8), ([0, 0], [1, 1]), [300, 4]),             # OverflowError
            (np.zeros((2, 2)), ([0, 0], [1, 1]), [1, 2, 3]),                     # shape mismatch
            (np.zeros((2, 2)), ([0, 5], [1, 1]), [1, 2]),                        # index out of range
            (np.zeros((2, 2)), ([0.0, 0], [1, 1]), [1, 2]),                      # float index
        ]
        for dense, key, x in calls:
            s = run(sp.coo_array(dense), key, x)
            with knownwrong.enabled(PID):
                r = run(sp.coo_array(dense), key, x)
            if isinstance(s[0], tuple):
                self.assertEqual(s, r)
            else:
                self.assertEqual(s[1], r[1])          # same warnings (values differ: stock keeps the first)

    def test_guard_fallbacks(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard

        class MyCoo(sp.coo_array):
            pass

        A = sp.coo_array(np.zeros((3, 3)))
        out = [
            guard(MyCoo(np.zeros((2, 2))), ([0, 0], [1, 1]), [3, 4]),                     # subclass
            guard(A, ([0, 0], [1, 1]), sp.coo_array(np.array([3.0, 4.0]))),                # sparse x
            guard(A, (None, [0, 0], [1, 1]), [3, 4]),                                      # None in key
            guard(A, (np.array([True, False, True]), [1, 1]), [3, 4]),                     # boolean mask
            guard(A, (np.array([[0], [0]]), np.array([[0, 1]])), np.array([[5], [7]])),    # length-1 axis in x
            guard(A, ([0, 1], [1, 2]), [3, 4]),                                            # no repeated position
            guard(A, ([0, 0], [1, 1]), [3, 4], extra=1),                                   # extra keyword
            guard(A, ([0, 0], [1, 1]), np.array(["a", "b"])),                              # string x
            guard(A, ([0, 3], [1, 1]), [3, 4]),                                            # out of range
            guard(A, ([0, 0], [1, 1]), np.array(["2020-01-01", "2020-01-02"], dtype="M8[D]")),  # datetime x
            guard(A, (np.array(0.0), [1, 1]), [3, 4]),                                     # 0-d float array index
            guard(A, (np.array(True), [1, 1]), [3, 4]),                                    # 0-d bool array index
            guard(A, ([[0, 0], [1, 1]], Ellipsis, Ellipsis), [3, 4]),                      # two Ellipsis
        ]
        for ok, why in out:
            self.assertFalse(ok)
            self.assertTrue(why)
        self.assertEqual(guard(A, ([0, 0], [1, 1]), [3, 4]), (True, ""))
        # enabled: out-of-domain calls give exactly the stock result
        key, x = (np.array([[0], [0]]), np.array([[0, 1]])), np.array([[5], [7]])
        S = A.copy()
        S[key] = x
        with knownwrong.enabled(PID):
            R = A.copy()
            R[key] = x
            m = MyCoo(np.zeros((2, 2)))
            m[[0, 0], [1, 1]] = [3, 4]
            self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": 2})
        self.assertTrue(np.array_equal(S.toarray(), R.toarray()))
        self.assertEqual(m.toarray()[0, 1], 3.0)          # subclass keeps stock behaviour
        with self.assertRaises(TypeError):                # coo_matrix never supported assignment
            sp.coo_matrix(np.zeros((2, 2)))[[0, 0], [1, 1]] = [3, 4]

    def test_exact_restore_after_disable(self):
        np, sp = _np_sp()
        import scipy.sparse._coo as m
        before = m._coo_base.__dict__["__setitem__"]
        mat_before = m.coo_matrix.__dict__["__setitem__"]
        with knownwrong.enabled(PID):
            self.assertIsNot(m._coo_base.__dict__["__setitem__"], before)
            self.assertIs(m.coo_matrix.__dict__["__setitem__"], mat_before)
        self.assertIs(m._coo_base.__dict__["__setitem__"], before)
        self.assertNotIn("__setitem__", m.coo_array.__dict__)
        A = sp.coo_array(np.zeros((2, 2), int))
        A[[0, 0], [1, 1]] = [3, 4]
        self.assertEqual(A.toarray()[0, 1], 3)            # stock again

    # ---------------------------------------------------------------- layouts, index dtypes, conversion, guard, pins
    def _stock_vs_enabled(self, dense, key, x):
        """(stock array or exception, enabled array or exception, enabled stats); arrays compared by internals."""
        np, sp = _np_sp()

        def run(A):
            try:
                A[key] = x
                return A
            except Exception as e:  # noqa: BLE001
                return (type(e), str(e))
        S = run(sp.coo_array(dense))
        with knownwrong.enabled(PID):
            R = run(sp.coo_array(dense))
            st = core.active()[PID]
        return S, R, st

    def test_4d_one_array_layout_is_repaired(self):
        # changed with fault B: this family once went to stock; now it is replaced and gives numpy's answer
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard, _inside
        s = slice(None)
        for shape, key, x in [((2, 3, 4, 5), (s, 0, s, [1, 1]), 7),
                              ((2, 3, 4, 5), (s, [1, 1], s, 0), 7),
                              ((2, 3, 4, 5), (s, 0, Ellipsis, [1, 1]), 7),
                              ((2, 3, 2, 3), (s, 0, s, [2, 2]), np.array([[5, 6], [7, 8]]))]:
            dense = np.zeros(shape)
            self.assertEqual(guard(sp.coo_array(dense), key, x), (True, ""), key)
            want = dense.copy()
            want[key] = x
            with knownwrong.enabled(PID):
                R = sp.coo_array(dense)
                R[key] = x
                self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
            self.assertTrue(_inside(R), key)
            self.assertTrue(np.array_equal(R.toarray(), want), key)
        # the first one is a plain valid call where stock gives numpy's answer: it must work when enabled
        D = np.zeros((2, 3, 4, 5))
        D[s, 0, s, [1, 1]] = 7
        with knownwrong.enabled(PID):
            A = sp.coo_array(np.zeros((2, 3, 4, 5)))
            A[s, 0, s, [1, 1]] = 7
        self.assertTrue(np.array_equal(A.toarray(), D))
        # covered 4-D layouts still get numpy's last-write answer
        from knownwrong.patches.scipy_coo_setitem_duplicates import oracle
        for key, x in [(([1, 1], 0, s, s), np.arange(40.0).reshape(2, 4, 5)),
                       ((0, s, s, [1, 1]), np.arange(24.0).reshape(2, 3, 4)),
                       (([0, 0], s, 1, [2, 2]), np.arange(6.0).reshape(2, 3))]:
            A0 = sp.coo_array(np.zeros((2, 3, 4, 5)))
            want = oracle(A0, key, x)
            with knownwrong.enabled(PID):
                R = A0.copy()
                R[key] = x
                self.assertEqual(core.active()[PID]["replaced"], 1, key)
            self.assertTrue(np.array_equal(R.toarray(), want), key)

    def test_uint64_index_goes_to_stock(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard, _same_internals
        u = np.uint64
        for shape, key, x in [((3, 3), (np.array([0, 0], u), [1, 1]), [3, 4]),
                              ((4,), np.array([1, 1], u), [3, 4]),
                              ((2, 3, 4), (np.array([1, 1], u), slice(None), np.array([2, 2], u)), 5.0)]:
            dense = np.zeros(shape)
            ok, why = guard(sp.coo_array(dense), key, x)
            self.assertFalse(ok)
            self.assertIn("uint64", why)
            S, R, st = self._stock_vs_enabled(dense, key, x)
            self.assertEqual(st, {"replaced": 0, "fallback": 1})
            self.assertTrue(_same_internals(S, R))

    def test_conversion_warnings_come_from_stock_code(self):
        np, sp = _np_sp()
        import re
        import scipy.sparse._coo as m

        def warns(module_filter):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                if module_filter:
                    warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning,
                                            module=re.escape("scipy.") + ".*")
                A = sp.coo_array(np.zeros((2, 2)))
                A[[0, 0], [1, 1]] = np.array([1 + 2j, 3 + 4j])
            return [(x_.category, str(x_.message), x_.filename, x_.lineno) for x_ in w]
        s_all, s_filt = warns(False), warns(True)
        with knownwrong.enabled(PID):
            r_all, r_filt = warns(False), warns(True)
            self.assertEqual(core.active()[PID]["replaced"], 2)
        self.assertEqual(len(s_all), 1)
        self.assertEqual(os.path.normcase(s_all[0][2]), os.path.normcase(m.__file__))
        self.assertEqual(r_all, s_all)                   # same category, text, file and line
        self.assertEqual(s_filt, [])
        self.assertEqual(r_filt, [])                     # a filter by module silences both

    def test_key_is_validated_before_x(self):
        np, sp = _np_sp()
        # stock rejects the int8 index (-5 + 200 does not fit int8) before it converts x (300 does not fit int8)
        S, R, st = self._stock_vs_enabled(np.zeros(200, np.int8), np.array([-5, -5], np.int8), [300, 4])
        self.assertIsInstance(S, tuple)
        self.assertEqual(S, R)
        # valid key, x that does not convert: stock's own conversion error, from the enabled path too
        S, R, st = self._stock_vs_enabled(np.zeros((2, 2), np.int8), ([0, 0], [1, 1]), [300, 4])
        self.assertIsInstance(S, tuple)
        self.assertEqual(S, R)
        # the replacement raised; the core then ran stock on the same call, which raised the same type
        self.assertEqual(st, {"replaced": 0, "fallback": 0, "replacement_raised_like_stock": 1})

    def test_guard_never_raises(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard
        A = sp.coo_array(np.zeros((2, 2)))
        A.data = [1.0, 2.0]                              # .dtype now raises AttributeError inside the guard
        ok, why = guard(A, ([0, 0], [1, 1]), [3, 4])
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error:"), why)

    def test_pins_cover_coo_bindings_and_refuse_wrapped_targets(self):
        np, sp = _np_sp()
        import functools
        import types
        import scipy.sparse._coo as m
        p = core.get(PID)
        self.assertTrue(core.check(p, run_certificate=False)[0])
        for attr in ("_validate_indices", "_broadcast_arrays"):
            orig = getattr(m, attr)
            twin = types.FunctionType(orig.__code__, orig.__globals__, orig.__name__, orig.__defaults__,
                                      orig.__closure__)        # same source text, a different object
            try:
                setattr(m, attr, twin)
                ok, msg, _ = core.check(p, run_certificate=False)
                self.assertFalse(ok, attr)
                self.assertIn(attr, msg)
            finally:
                setattr(m, attr, orig)
        stock = m._coo_base.__dict__["__setitem__"]

        @functools.wraps(stock)
        def spy(*a, **k):
            return stock(*a, **k)
        try:
            m._coo_base.__setitem__ = spy
            ok, msg, facts = core.check(p, run_certificate=False)
            self.assertFalse(ok)
            self.assertIn("__wrapped__", msg)             # refused by the core's identity rule, before any pin
        finally:
            m._coo_base.__setitem__ = stock
        self.assertIs(m._coo_base.__dict__["__setitem__"], stock)
        self.assertTrue(core.check(p, run_certificate=False)[0])

    def test_shadow_returns_stock_and_logs_difference(self):
        np, sp = _np_sp()
        from knownwrong.shadow import shadow
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            A = sp.coo_array(np.zeros((2, 2), int))
            with shadow([PID], led):
                A[[0, 0], [1, 1]] = [3, 4]
                B = sp.coo_array(np.zeros((2, 2), int))
                B[[0, 0], [1, 1]] = [5, 5]
            with open(led, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
        finally:
            os.remove(led)
        self.assertEqual(A.toarray()[0, 1], 3)            # shadow leaves the stock answer in place
        self.assertEqual(B.toarray()[0, 1], 5)
        self.assertEqual([r.get("same") for r in recs], [False, True])

    # ---------------------------------------------------------------- warnings, stock_callable, shadow, certificate
    @staticmethod
    def _rec(A, key, x, err=None):
        """A[key] = x through the public entry point: (outcome, [(category, text, file, line)])."""
        np, _ = _np_sp()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with np.errstate(**(err or {})):
                try:
                    A[key] = x
                    out = "ok"
                except Exception as e:  # noqa: BLE001
                    out = (type(e), str(e))
        return out, [(v.category, str(v.message), v.filename, v.lineno) for v in w]

    def test_conversion_that_warns_then_raises_warns_once(self):
        np, sp = _np_sp()
        calls = [   # (dense, key, x, errstate): stock's conversion warns (ComplexWarning) and then raises
            (np.zeros((2, 2), np.int64), ([0, 0], [1, 1]), np.array([1 + 2j, np.nan + 1j]), {"invalid": "raise"}),
            (np.zeros((2, 2), np.float32), ([0, 0], [1, 1]), np.array([1e300 + 1j, 2]), {"over": "raise"}),
            (np.zeros((3, 3), np.int8), ([0, 0, 1], [1, 1, 2]), np.array([1 + 1j, np.inf, 2]), {"all": "raise"}),
            (np.zeros((2, 2), np.int8), ([0, 0], [1, 1]), [np.complex128(1 + 1j), 300], None),
        ]
        for dense, key, x, err in calls:
            s = self._rec(sp.coo_array(dense), key, x, err)
            self.assertIsInstance(s[0], tuple, (key, x))           # stock raises
            self.assertGreaterEqual(len(s[1]), 1, (key, x))        # after a warning
            with knownwrong.enabled(PID):
                r = self._rec(sp.coo_array(dense), key, x, err)
                st = core.stats(PID)
            self.assertEqual(r, s, (x, err))                       # same exception, the warning exactly once
            self.assertEqual((st["replaced"], st["fallback"], st["replacement_raised_like_stock"]), (0, 1, 0))

    def test_stock_is_taken_from_the_core_not_by_name(self):
        np, sp = _np_sp()
        import scipy.sparse._coo as m
        from knownwrong.patches.scipy_coo_setitem_duplicates import oracle
        cases = [((2, 2), np.float64, np.array([1 + 2j, 3 + 4j])),     # stock converts x (ComplexWarning)
                 ((2, 2), np.int32, [3, 4]),                            # stock converts x (int64 list into int32)
                 ((2, 2), np.float64, [3.0, 4.0])]                      # safe cast
        for shape, dt, x in cases:
            with knownwrong.enabled(PID):
                w = m._coo_base.__dict__["__setitem__"]
                seen = []

                def spy(self_, key, val):
                    seen.append(1)
                    return w(self_, key, val)
                m._coo_base.__setitem__ = spy                       # a tracer put on top of the enabled wrapper
                try:
                    A = sp.coo_array(np.zeros(shape, dt))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        A[[0, 0], [1, 1]] = x
                    st = core.stats(PID)
                finally:
                    m._coo_base.__setitem__ = w
            self.assertEqual(len(seen), 1, x)                         # the tracer sees the user's one call only
            self.assertEqual((st["replaced"], st["fallback"]), (1, 0), x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = oracle(sp.coo_array(np.zeros(shape, dt)), ([0, 0], [1, 1]), x)
            self.assertTrue(np.array_equal(A.toarray(), want), x)

    def test_shadow_mode_gives_the_conversion_warning_once(self):
        np, sp = _np_sp()
        from knownwrong.shadow import shadow
        key, x = ([0, 0], [1, 1]), np.array([1 + 2j, 3 + 4j])
        s = self._rec(sp.coo_array(np.zeros((2, 2))), key, x)
        S = sp.coo_array(np.zeros((2, 2)))
        S[key] = np.array([1.0, 3.0])
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                A = sp.coo_array(np.zeros((2, 2)))
                r = self._rec(A, key, x)
            with open(led, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
        finally:
            os.remove(led)
        self.assertEqual(len(s[1]), 1)
        self.assertEqual(r, s)                                   # stock's one ComplexWarning, not two
        self.assertEqual(A.toarray().tolist(), S.toarray().tolist())
        self.assertEqual([rec.get("same") for rec in recs], [False])   # the replacement ran and found the difference

    def test_slice_bounds_stock_cannot_use_go_to_stock(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard
        big = 2 ** 70
        calls = [(np.float64, slice(0, 3, big)),            # step beyond int64
                 (np.float64, slice(None, None, -big)),
                 (np.int32, slice(0, 3, 2 ** 31)),           # fits int64, not the int32 coordinates
                 (np.float64, slice(None, None, -(2 ** 62))),
                 (np.float64, slice(-big, big, 1)),         # start / stop beyond int64
                 (np.float64, slice(np.uint64(2 ** 64 - 1), None, -1))]
        for dt, sl in calls:
            key = ([0, 0], sl)
            n = len(range(*sl.indices(3)))
            x = np.array([[1 + 1j] * n, [4 + 1j] * n])         # x's conversion warns (ComplexWarning)
            self.assertFalse(guard(sp.coo_array(np.ones((2, 3), dt)), key, x)[0], sl)
            s = self._rec(sp.coo_array(np.ones((2, 3), dt)), key, x)
            with knownwrong.enabled(PID):
                R = sp.coo_array(np.ones((2, 3), dt))
                r = self._rec(R, key, x)
                st = core.stats(PID)
            self.assertEqual(r, s, sl)                         # stock's outcome, its one warning once
            self.assertEqual((st["replaced"], st["fallback"], st["replacement_raised_like_stock"]), (0, 1, 0), sl)
        # a step that fits the coordinates stays covered
        self.assertTrue(guard(sp.coo_array(np.ones((2, 3))), ([0, 0], slice(0, 3, 2)), np.ones((2, 2)))[0])

    def test_guard_runs_no_type_hooks_of_the_caller(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard
        from knownwrong.shadow import shadow
        calls = {"n": 0}

        class Meta(type):
            def __hash__(cls):
                calls["n"] += 1
                return type.__hash__(cls)

            def __eq__(cls, other):
                calls["n"] += 1
                return type.__eq__(cls, other)

        class MInt(metaclass=Meta):
            def __init__(self, v):
                self.v = v

            def __index__(self):
                return self.v

            def __int__(self):
                return self.v

            def __float__(self):
                return float(self.v)

        class MList(list, metaclass=Meta):
            pass

        cases = [((2, 2), (MInt(0), [1, 1]), [3, 4]),
                 ((2, 2), ([MInt(0), MInt(0)], [1, 1]), [3, 4]),
                 ((2, 2), ([0, 0], [1, 1]), [MInt(3), MInt(4)]),
                 ((2, 2), ([0, 0], [1, 1]), MInt(3)),
                 ((2, 3), ([0, 0], slice(MInt(0), None)), 5),
                 ((2, 3), ([0, 0], slice(0, None, MInt(1))), 5),
                 ((2, 2), (MList([0, 0]), [1, 1]), [3, 4]),
                 ((2, 2), ([0, 0], [1, 1]), MList([3, 4])),
                 ((4,), MInt(1), 5)]

        def run(shape, key, x, fn):
            calls["n"] = 0
            A = sp.coo_array(np.zeros(shape))
            try:
                fn(A, key, x)
                out = A.toarray().tolist()
            except Exception as e:  # noqa: BLE001
                out = (type(e), str(e))
            return calls["n"], out

        def assign(A, key, x):
            A[key] = x

        stock = sp.coo_array.__setitem__
        for shape, key, x in cases:
            calls["n"] = 0
            ok, why = guard(sp.coo_array(np.zeros(shape)), key, x)
            self.assertEqual(calls["n"], 0, (key, x))           # the guard alone runs none of the caller's hooks
            self.assertFalse(ok, (key, x))
            run(shape, key, x, stock)               # warm-up: numpy caches what it learns about a new type
            s = run(shape, key, x, stock)
            with knownwrong.enabled(PID):
                e = run(shape, key, x, assign)
            fd, led = tempfile.mkstemp(suffix=".jsonl")
            os.close(fd)
            try:
                with shadow([PID], led):
                    h = run(shape, key, x, assign)
            finally:
                os.remove(led)
            self.assertEqual(e, s, (key, x))                     # same hook count and outcome as stock alone
            self.assertEqual(h, s, (key, x))

    def test_shadow_ledger_for_complex_into_bool(self):
        np, sp = _np_sp()
        from knownwrong.shadow import shadow
        from knownwrong.patches.scipy_coo_setitem_duplicates import oracle
        key = ([0, 0], [1, 1])
        cases = [(np.array([1j, 1j]), True),        # stock right: the ledger must say same
                 (np.array([1 + 0j, 2j]), True),
                 (np.array([1j, 0j]), False)]       # stock keeps the first value: a real difference
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                for x, _ in cases:
                    A = sp.coo_array(np.zeros((2, 2), bool))
                    self.assertEqual(self._rec(A, key, x), ("ok", []))
            with open(led, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
        finally:
            os.remove(led)
        self.assertEqual([r.get("same") for r in recs], [c[1] for c in cases])
        for x, _ in cases:                          # enabled: numpy's answer
            A0 = sp.coo_array(np.zeros((2, 2), bool))
            with knownwrong.enabled(PID):
                R = A0.copy()
                R[key] = x
            self.assertTrue(np.array_equal(R.toarray(), oracle(A0, key, x)), x)

    # ---------------------------------------------------------------- fault B: the one-array layout family
    # Stock's array may hold coordinates outside its shape here: it is read through .coords only, never made dense.
    def test_fault_b_minimal_example(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import _inside
        s = slice(None)
        key = (s, [0, 1, 2], s, 1)
        want = np.zeros((2, 3, 2, 2))
        want[key] = 5.0
        S = sp.coo_array(np.zeros((2, 3, 2, 2)))
        S[key] = 5.0                                      # stock
        self.assertFalse(_inside(S))
        self.assertEqual([int(c.max()) for c in S.coords], [2, 1, 1, 1])   # coordinate 2 on an axis of length 2
        with knownwrong.enabled(PID):
            R = sp.coo_array(np.zeros((2, 3, 2, 2)))
            R[key] = 5.0
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
        self.assertTrue(_inside(R))
        self.assertEqual([int(c.max()) for c in R.coords], [1, 2, 1, 1])
        self.assertTrue(np.array_equal(R.toarray(), want))

    def _fault_b_check(self, shape, key, x):
        """Enabled = numpy; returns stock's outcome ('outside' / 'raises' / 'wrong' / 'right')."""
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import _inside, _same_internals
        base = np.zeros(shape)
        base.reshape(-1)[::3] = 1.0
        want = base.copy()
        want[key] = x
        S = sp.coo_array(base)
        try:
            S[key] = x
            stock = "outside" if not _inside(S) else ("right" if np.array_equal(S.toarray(), want) else "wrong")
        except Exception:  # noqa: BLE001
            stock = "raises"
        with knownwrong.enabled(PID):
            R = sp.coo_array(base)
            R[key] = x
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0}, key)
        self.assertTrue(_inside(R), key)
        self.assertTrue(np.array_equal(R.toarray(), want), key)
        if stock == "right":
            self.assertTrue(_same_internals(S, R), key)
        return stock

    def test_fault_b_five_six_axes_several_ints(self):
        np, _ = _np_sp()
        s = slice(None)
        cases = [((2, 3, 2, 2, 3), (s, [0, 2, 1], s, 1, -1), 4.0),
                 ((3, 2, 2, 3, 2), (s, 1, s, [2, 0], s), np.arange(1.0, 25).reshape(2, 3, 2, 2)),
                 ((2, 2, 3, 2, 3, 3), (s, np.int64(1), s, -2, [0, 2, 2], 1), 9.0),       # repeated position
                 ((2, 3, 2, 2, 2, 2), (s, [[0, 1], [2, 2]], s, 0, Ellipsis), np.ones((1, 2))),
                 ((3, 2, 4, 2), (s, 1, s, np.array([1, 0], np.int32)), np.arange(1.0, 4).reshape(1, 3, 1))]
        outcomes = [self._fault_b_check(*c) for c in cases]
        self.assertTrue(set(outcomes) - {"right"}, outcomes)      # stock is wrong on some of them

    def test_fault_b_stock_raises_numpy_accepts(self):
        np, sp = _np_sp()
        s = slice(None)
        key, x = (s, [0, 1, 2], s, 1), np.arange(1.0, 13).reshape(3, 2, 2)      # numpy's layout of x
        with self.assertRaises(Exception):
            sp.coo_array(np.zeros((2, 3, 2, 2)))[key] = x                     # stock raises
        self.assertEqual(self._fault_b_check((2, 3, 2, 2), key, x), "raises")

    def test_fault_b_numpy_refuses_goes_to_stock(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard, _same_internals
        s = slice(None)
        key, x = (s, [0, 1, 2], s, 1), np.arange(1.0, 13).reshape(2, 3, 2)      # stock's layout: numpy refuses
        with self.assertRaises(ValueError):
            np.zeros((2, 3, 2, 2))[key] = x
        ok, why = guard(sp.coo_array(np.zeros((2, 3, 2, 2))), key, x)
        self.assertFalse(ok)
        self.assertIn("numpy refuses", why)
        S, R, st = self._stock_vs_enabled(np.zeros((2, 3, 2, 2)), key, x)
        self.assertEqual(st, {"replaced": 0, "fallback": 1})
        self.assertNotIsInstance(S, tuple)
        self.assertTrue(_same_internals(S, R))                                 # stock's own (wrong) result

    def test_fault_b_still_to_stock(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard
        s = slice(None)
        A = sp.coo_array(np.zeros((2, 3, 2, 2)))
        for key, x in [((s, [0, 1, 2], s, 1), sp.coo_array(np.ones((3, 2, 2)))),       # sparse x
                       ((s, None, [0, 1, 2], s, 1), 5.0),                               # None
                       ((s, np.array([True, False, True]), s, 1), 5.0),                 # boolean array
                       ((s, [], s, 1), 5.0),                                            # empty list
                       ((slice(0, 0), [0, 1, 2], s, 1), 5.0),                           # empty slice
                       ((s, np.array([0, 1], np.uint64), s, 1), 5.0)]:                  # uint64
            ok, why = guard(A, key, x)
            self.assertFalse(ok, (key, why))
        # a cast that warns (nan into an integer array): stock converts and warns, so the call goes to stock
        ok, why = guard(sp.coo_array(np.zeros((2, 3, 2, 2), np.int64)), (s, [0, 1, 2], s, 1),
                        np.array([np.nan, 1.0]))
        self.assertFalse(ok, why)

    def test_fault_b_shadow_returns_stock_and_logs_difference(self):
        np, sp = _np_sp()
        from knownwrong.shadow import shadow
        from knownwrong.patches.scipy_coo_setitem_duplicates import _inside
        s = slice(None)
        key = (s, [0, 1, 2], s, 1)
        S = sp.coo_array(np.zeros((2, 3, 2, 2)))
        S[key] = 5.0
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        calls = []
        import scipy.sparse._coo as m
        orig = m._coo_base.toarray

        def spy(self_, *a, **k):
            if not _inside(self_):
                calls.append(1)
                raise AssertionError("toarray on an array with coordinates outside it")
            return orig(self_, *a, **k)
        try:
            m._coo_base.toarray = spy
            with shadow([PID], led):
                A = sp.coo_array(np.zeros((2, 3, 2, 2)))
                A[key] = 5.0
            with open(led, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
        finally:
            m._coo_base.toarray = orig
            os.remove(led)
        self.assertEqual(calls, [])                          # stock's array was never made dense
        self.assertEqual(len(recs), 1)
        self.assertIs(recs[0].get("same"), False)
        self.assertNotIn("comparison_error", recs[0])
        self.assertNotIn("replacement_error", recs[0])
        from knownwrong.patches.scipy_coo_setitem_duplicates import _same_internals
        self.assertTrue(_same_internals(S, A))               # the caller keeps stock's result untouched
        self.assertEqual(core.active(), {})

    def test_fault_b_exact_restore_after_disable(self):
        np, sp = _np_sp()
        import scipy.sparse._coo as m
        from knownwrong.patches.scipy_coo_setitem_duplicates import _inside
        before = m._coo_base.__dict__["__setitem__"]
        with knownwrong.enabled(PID):
            A = sp.coo_array(np.zeros((2, 3, 2, 2)))
            A[:, [0, 1, 2], :, 1] = 5.0
            self.assertTrue(_inside(A))
        self.assertIs(m._coo_base.__dict__["__setitem__"], before)
        B = sp.coo_array(np.zeros((2, 3, 2, 2)))
        B[:, [0, 1, 2], :, 1] = 5.0
        self.assertFalse(_inside(B))                          # stock again (read through coords only)

    # ---------------------------------------------------------------- repair 1: cost, memory errors, 0-d ints
    @staticmethod
    def _cost_case(n, M, seed):
        """The hostile check's kind of call (break_cost.py), smaller: shape (n, n, 1, 50), M stored entries, key
        (:, permutation of n, :, 3), x of numpy's indexed shape. Equal lengths, so stock is right here."""
        np, sp = _np_sp()
        rng = np.random.default_rng(seed)
        shape = (n, n, 1, 50)
        A = sp.coo_array((rng.random(M), tuple(rng.integers(0, N, M) for N in shape)), shape=shape)
        return A, (slice(None), rng.permutation(n), slice(None), 3), rng.random((n, n, 1))

    @staticmethod
    def _peak(fn):
        import tracemalloc
        tracemalloc.start()
        try:
            fn()
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    def test_layout_family_memory_is_of_stock_order(self):
        # Before repair 1 stock's _zero_many compared every stored entry with every written position for two index
        # arrays (a boolean of 2 x M x n); now the caller's int narrows that search as in stock's own call.
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import _inside, _same_internals
        A, key, x = self._cost_case(200, 200_000, 3)
        S, R = A.copy(), A.copy()

        def run_stock():
            S[key] = x

        def run_enabled():
            with knownwrong.enabled(PID):
                R[key] = x
                self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
        p_stock = self._peak(run_stock)
        p_enabled = self._peak(run_enabled)
        # the limit set here: twice stock's own peak plus 4 MB (the pre-repair call needed over 2 x M x n bytes)
        limit = 2 * p_stock + 4 * 2 ** 20
        self.assertLess(limit, 2 * 200_000 * 200)
        self.assertLess(p_enabled, limit, (p_enabled, p_stock))
        self.assertTrue(_inside(S) and _inside(R))
        self.assertTrue(_same_internals(S, R))                   # stock is right here: identical internals

    def test_layout_family_three_steps_identical_where_stock_is_right(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import _inside, _same_internals
        s = slice(None)
        rng = np.random.default_rng(17)
        n_right = 0
        for t in range(300):
            shape = (3, 3, 2, 3)
            dense = rng.integers(-2, 3, shape) * (rng.random(shape) < 0.5)
            A = sp.coo_array(dense.astype(np.float64))
            if t % 2:                                           # int32 coordinates, a stored duplicate
                A = sp.coo_array((np.concatenate([A.data, A.data[:1]]),
                                  tuple(np.concatenate([c, c[:1]]).astype(np.int32) for c in A.coords)), shape=shape)
            lst = rng.integers(0, 3, 3)                          # repeated positions now and then
            key = (s, lst.tolist(), s, int(rng.integers(-3, 3)))
            x = rng.integers(-2, 3, (3, 3, 2)).astype(np.float64)
            if t % 3 == 0:
                x[:] = 0.0
            S, R = A.copy(), A.copy()
            S[key] = x
            with knownwrong.enabled(PID):
                R[key] = x
            self.assertTrue(_inside(R))
            want = A.toarray()
            want[key] = x
            self.assertTrue(np.array_equal(R.toarray(), want), key)
            if _inside(S) and np.array_equal(S.toarray(), want):
                n_right += 1
                self.assertTrue(_same_internals(S, R), (t, key))
        self.assertGreater(n_right, 50)

    def test_layout_family_memory_error_leaves_the_array_and_returns_stock(self):
        # A MemoryError inside the replacement: the array is not changed before the last step, the core then runs
        # stock on the same arguments and returns stock's result; x's conversion warning (here ComplexWarning, done
        # by stock's code in the replacement) then shows twice.
        np, sp = _np_sp()
        import knownwrong.patches.scipy_coo_setitem_duplicates as P
        from knownwrong.patches.scipy_coo_setitem_duplicates import _same_internals
        s = slice(None)
        key = (s, [0, 1], s, 1)                                  # equal lengths: stock is right, inside the array
        base = np.zeros((2, 2, 2, 2))
        base.reshape(-1)[::3] = 1.0
        x = np.arange(8.0).reshape(2, 2, 2) + 1j
        S = sp.coo_array(base)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            S[key] = x
        R = sp.coo_array(base)
        before = (R.data, R.coords)
        seen = []
        orig = P._append_data

        def oom(old, new):
            seen.append(R.data is before[0] and R.coords is before[1])
            raise MemoryError("injected")
        P._append_data = oom
        try:
            with knownwrong.enabled(PID):
                with warnings.catch_warnings(record=True) as wr:
                    warnings.simplefilter("always")
                    R[key] = x
                st = core.stats(PID)
        finally:
            P._append_data = orig
        self.assertEqual(seen, [True])                           # untouched when the replacement failed
        self.assertEqual(st["replacement_failed"], 1)
        self.assertTrue(_same_internals(S, R))                   # stock's result
        self.assertEqual(len(ws), 1)
        self.assertEqual(len(wr), 2)
        # fault A: a MemoryError inside stock's call on the twin (its first np.hstack) leaves the array untouched
        S2 = sp.coo_array(np.zeros((2, 2), np.int64))
        S2[[0, 0], [1, 1]] = [3, 4]
        R2 = sp.coo_array(np.zeros((2, 2), np.int64))
        before2 = (R2.data, R2.coords)
        seen2 = []
        hs = np.hstack

        def hstack_once(*a, **k):
            np.hstack = hs
            seen2.append(R2.data is before2[0] and R2.coords is before2[1])
            raise MemoryError("injected")
        try:
            with knownwrong.enabled(PID):
                np.hstack = hstack_once
                R2[[0, 0], [1, 1]] = [3, 4]
                st2 = core.stats(PID)
        finally:
            np.hstack = hs
        self.assertEqual(seen2, [True])
        self.assertEqual(st2["replacement_failed"], 1)
        self.assertTrue(_same_internals(S2, R2))                  # stock's result (the first value, 3)

    def test_zero_d_integer_array_is_an_int(self):
        np, sp = _np_sp()
        from knownwrong.patches.scipy_coo_setitem_duplicates import guard, _inside
        s = slice(None)
        for z in (np.array(1), np.array(1, np.int8), np.array(-1, ">i4"), np.array(1, np.uint64)):
            key = (s, [0, 1, 2], s, z)
            S = sp.coo_array(np.zeros((2, 3, 2, 2)))
            S[key] = 5.0                                         # stock: coordinate 2 on axis 0 (length 2)
            self.assertFalse(_inside(S))
            self.assertEqual(guard(sp.coo_array(np.zeros((2, 3, 2, 2))), key, 5.0), (True, ""))
            self._fault_b_check((2, 3, 2, 2), key, 5.0)
        # fault A with a 0-d int: last write wins
        A = sp.coo_array(np.zeros((2, 3)))
        with knownwrong.enabled(PID):
            A[np.array(1), [2, 2]] = [3.0, 4.0]
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
        self.assertEqual(A.toarray()[1, 2], 4.0)
        # 0-d arrays that are not integers still go to stock
        for z in (np.array(True), np.array(1.0)):
            self.assertFalse(guard(sp.coo_array(np.zeros((2, 3, 2, 2))), (s, [0, 1, 2], s, z), 5.0)[0])

    def test_certificate_drives_the_real_enabled_wrapper(self):
        made = []
        orig = core._make_wrapper

        def counting(p, stock, stats):
            made.append(p.id)
            return orig(p, stock, stats)
        core._make_wrapper = counting
        try:
            cr = core.get(PID).certificate()
        finally:
            core._make_wrapper = orig
        self.assertTrue(cr.ok, cr.detail)
        self.assertIn(PID, made)                                 # enable() installed the real wrapper
        self.assertEqual(core.active(), {})                     # and the certificate took it off again


if __name__ == "__main__":
    unittest.main()
