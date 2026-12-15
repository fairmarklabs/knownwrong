"""Certificate of the scipy-is-isomorphic patch, an enabled call that fixes stock, identity with stock where stock is
right, the guard fall-backs, and exact restore after disable."""
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "scipy-is-isomorphic"


class TestScipyIsIsomorphic(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_hashes_match_installed_source(self):
        ok, msg, _ = core.check(PID, run_certificate=False)
        self.assertTrue(ok, msg)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_is_isomorphic import oracle
        cases = [([0, 1, 2, 3], [0, 1, 0, 1]), ([0, 1, 2, 3], [0, 1, 0, 2]),
                 (np.array([4, 1, 2, 3, 4, 1], dtype=np.int32), np.array([7, 5, 7, 5, 7, 5], dtype=np.int32))]
        for T1, T2 in cases:
            self.assertTrue(bool(H.is_isomorphic(T1, T2)))                   # stock: wrong True
            self.assertFalse(oracle(T1, T2))
        with knownwrong.enabled(PID):
            for T1, T2 in cases:
                r = H.is_isomorphic(T1, T2)
                self.assertIs(type(r), np.bool_)
                self.assertFalse(bool(r))
                self.assertFalse(bool(H.is_isomorphic(T1=T1, T2=T2)))        # keyword form too
            self.assertEqual(core.active()[PID], {"replaced": 6, "fallback": 0})

    def test_identical_to_stock_where_stock_is_right(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        from scipy.spatial.distance import pdist
        from knownwrong.patches.scipy_is_isomorphic import oracle
        stock = H.is_isomorphic
        rng = np.random.default_rng(7)
        samples = []
        for t in range(400):
            n = int(rng.integers(0, 60))
            a = rng.integers(0, 6, n).astype((np.int32, np.int64, np.uint8, np.float64)[t % 4])
            b = (rng.permutation(6) * 2 - 3)[a.astype(np.int64)] if t % 3 else rng.integers(0, 6, n)
            if t % 4 == 2:
                b = b.astype(np.float32)
            samples.append((a, b))
        X = rng.standard_normal((40, 2))       # the scipy docstring use: two linkages, cut to flat clusters
        T = H.fcluster(H.single(pdist(X)), 4, criterion="maxclust")
        T_ = H.fcluster(H.complete(pdist(X)), 4, criterion="maxclust")
        samples += [(T, T_), (T, T), ([], []), ([5], [9]), ((1.0, -0.0, 0.0), (2, 3, 3)),
                    (np.array([np.inf, 1.0, np.inf]), np.array([0, 1, 0]))]
        want = [(stock(a, b), oracle(a, b)) for a, b in samples]
        n_right = 0
        with knownwrong.enabled(PID):
            for (a, b), (s, o) in zip(samples, want):
                r = H.is_isomorphic(a, b)
                self.assertEqual(bool(r), o)
                if bool(s) == o:
                    n_right += 1
                    self.assertIs(type(r), type(s))
                    self.assertEqual(bool(r), bool(s))
            st = core.active()[PID]
        self.assertEqual(st["fallback"], 0)
        self.assertGreater(n_right, 300)

    def test_guard_falls_back_to_stock(self):
        import numpy as np
        from scipy.cluster import hierarchy as H
        stock = H.is_isomorphic
        nan = np.array([np.nan, 1.0, np.nan])
        calls = [
            ((np.array(["a", "b", "a"]), np.array([1, 2, 1])), "str labels"),
            ((nan, np.array([0, 1, 0])), "NaN labels"),
            ((np.ma.masked_array([0, 1, 2]), np.array([0, 1, 0])), "subclass"),
            ((np.array([1 + 0j, 2]), np.array([0, 1])), "complex"),
            ((np.array([0, 1], dtype=np.longdouble), np.array([0, 1])), "longdouble"),
            ((np.array([0, 1, 0], dtype=">i4"), np.array([0, 1, 0])), "byte-swapped"),
            (([0, 1, None], [0, 1, 0]), "object list"),
            ((range(4), [0, 1, 0, 1]), "range"),
        ]
        stock_out = []
        for args, _ in calls:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    stock_out.append(("ok", stock(*args)))
                except Exception as e:
                    stock_out.append(("err", type(e)))
        errors = [((np.zeros((2, 2)), np.zeros((2, 2))), ValueError),       # not 1-D
                  (([0, 1, 2], [0, 1]), ValueError),                         # lengths differ
                  ((np.int64(3), np.int64(3)), ValueError)]                  # 0-d
        with knownwrong.enabled(PID):
            for ((args, label), want) in zip(calls, stock_out):
                self.assertFalse(core.get(PID).guard(*args)[0], label)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        got = ("ok", H.is_isomorphic(*args))
                    except Exception as e:
                        got = ("err", type(e))
                self.assertEqual(got[0], want[0], label)
                if got[0] == "ok":
                    self.assertIs(type(got[1]), type(want[1]), label)
                    self.assertEqual(bool(got[1]), bool(want[1]), label)
                else:
                    self.assertIs(got[1], want[1], label)
            for args, exc in errors:
                with self.assertRaises(exc):
                    H.is_isomorphic(*args)
            with self.assertRaises(TypeError):
                H.is_isomorphic([0, 1], [0, 1], [0, 1])                       # extra argument
            with self.assertRaises(TypeError):
                H.is_isomorphic([0, 1], T3=[0, 1])                            # unknown keyword
            st = core.active()[PID]
        # the two wrong-arity calls do not bind to stock's signature: the core sends them straight to stock
        self.assertEqual(st, {"replaced": 0, "fallback": len(calls) + len(errors) + 2, "unbound": 2})

    def test_lossy_list_conversion_goes_to_stock(self):
        """Lists/tuples whose numpy conversion changes a value are outside the proof."""
        import numpy as np
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_is_isomorphic import oracle
        p = core.get(PID)
        lossy = [([2**53, 2**53 + 1, 0.5], [0, 0, 1]),                    # int+float, |int| > 2**53: truth False
                 ([2**53, 2**53 + 1, 1.0], [0, 1, 2]),                    # same family, truth True (stock False)
                 ((0.25, 2**53 + 1, 2**53), (0, 1, 2)),                   # tuple form
                 ([-1, 2**63, 2**63 + 1], [0, 1, 1]),                     # negatives next to ints >= 2**63
                 ([np.uint64(2**63), np.uint64(2**63 + 1), np.int64(0)], [0, 0, 1]),   # int64 next to uint64
                 ([np.int64(2**53 + 1), np.float32(0.5), np.int64(2**53)], [0, 1, 0])]
        stock = H.is_isomorphic
        want = [stock(a, b) for a, b in lossy]
        for (a, b), s in zip(lossy, want):
            self.assertNotEqual(bool(s), oracle(a, b), (a, b))            # stock is wrong on every one of them
        lossless = [([2**53, 0.5, 2**53], [1, 2, 1]), ([np.uint64(2**63), np.int64(0), 1.0], [0, 1, 1]),
                    ([True, 2, 2.5], [0, 1, 2])]
        with knownwrong.enabled(PID):
            for (a, b), s in zip(lossy, want):
                for x, y in ((a, b), (b, a)):
                    self.assertFalse(p.guard(x, y)[0], (x, y))
                    self.assertFalse(p.guard(T1=x, T2=y)[0], (x, y))
                r = H.is_isomorphic(a, b)
                self.assertIs(type(r), type(s))
                self.assertEqual(bool(r), bool(s))                        # stock's own answer, untouched
            self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": len(lossy)})
            for a, b in lossless:                                         # exact conversions stay inside
                self.assertTrue(p.guard(a, b)[0], (a, b))
                self.assertEqual(bool(H.is_isomorphic(a, b)), oracle(a, b))

    def test_list_input_is_converted_once(self):
        """The replacement reuses the guard's arrays (stock converts once; so do we)."""
        from unittest import mock
        import numpy as np
        from scipy.cluster import hierarchy as H
        p = core.get(PID)
        L1, L2 = list(range(50)) * 2, tuple(range(100))
        real = np.asarray
        calls = []

        def counting(*a, **k):
            calls.append(1)
            return real(*a, **k)
        with knownwrong.enabled(PID):
            with mock.patch.object(np, "asarray", counting):
                r = H.is_isomorphic(L1, L2)
            self.assertFalse(bool(r))
            self.assertEqual(len(calls), 2)                               # one conversion per list, in the guard
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
            # what the notes say: a list that falls back is converted by the guard and again by stock
            lossy = ([2**53, 2**53 + 1, 0.5], [0, 0, 1])
            calls.clear()
            with mock.patch.object(np, "asarray", counting):
                H.is_isomorphic.__forge_stock__(*lossy)
            n_stock = len(calls)
            calls.clear()
            with mock.patch.object(np, "asarray", counting):
                H.is_isomorphic(*lossy)
            self.assertEqual(len(calls), n_stock + 1)
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 1})
        # a replacement call on other objects than the guard saw converts afresh (no stale hand-off)
        self.assertTrue(p.guard([0, 0, 1], [5, 5, 6])[0])
        self.assertFalse(bool(p.replacement([0, 1, 1], [5, 5, 6])))

    def test_guard_runs_no_type_code_of_the_caller(self):
        """Element types are tested by identity: a metaclass __hash__/__eq__ that warns runs no more often enabled
        than in stock (same warnings, same count), and an int subclass whose metaclass poses as int falls back."""
        import numpy as np
        from scipy.cluster import hierarchy as H
        hits = []

        def hit(k):
            hits.append(k)
            warnings.warn(f"caller hook {k}", UserWarning)

        class MetaH(type):
            def __hash__(cls):
                hit("hash")
                return type.__hash__(cls)

            def __eq__(cls, other):
                hit("eq")
                return type.__eq__(cls, other)

        class MetaFake(type):               # poses as int in hashing and == (set / tuple membership)
            def __hash__(cls):
                hit("fake hash")
                return hash(int)

            def __eq__(cls, other):
                hit("fake eq")
                return other is int or other is cls

        class X(metaclass=MetaH):
            def __init__(self, v):
                self.v = v

            def __lt__(self, o):
                return self.v < o.v

        IntM = MetaH("IntM", (int,), {})
        F64M = MetaH("F64M", (float,), {})
        IntFake = MetaFake("IntFake", (int,), {})
        cases = [([X(1), X(2), X(1)], [0, 1, 0]),
                 ([IntM(1), IntM(2), IntM(1)], [0, 1, 0]),
                 ([F64M(0.5), F64M(1.5)], [0, 1]),
                 ([IntFake(0), IntFake(1), IntFake(2), IntFake(3)], [0, 1, 0, 1]),
                 ([0, 1, 2, 3], [IntFake(0), IntFake(1), IntFake(0), IntFake(1)]),
                 ([IntFake(2**53 + 1), 0.5, IntFake(2**53)], [0, 1, 2])]
        stock = H.is_isomorphic

        def call(f, a, b):
            hits.clear()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    r = f(a, b)
                    out = ("ok", type(r), bool(r))
                except Exception as e:
                    out = ("err", type(e), str(e))
            return out, list(hits), [str(x.message) for x in w]
        want = [call(stock, a, b) for a, b in cases]
        p = core.get(PID)
        with knownwrong.enabled(PID):
            for (a, b), s in zip(cases, want):
                self.assertEqual(call(H.is_isomorphic, a, b), s, (a, b))
                hits.clear()
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    self.assertFalse(p.guard(a, b)[0])
                self.assertEqual((hits, len(w)), ([], 0))                 # the guard alone runs no hook
            self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": len(cases)})

    def test_inputs_not_of_exact_plain_types_go_to_stock_with_its_fault(self):
        """What the limits say: subclasses (IntEnum, list/tuple/ndarray subclasses) and byte-swapped arrays fall
        back and keep stock's wrong True on [0,1,2,3] / [0,1,0,1]."""
        import enum
        import numpy as np
        from scipy.cluster import hierarchy as H

        class E(enum.IntEnum):
            A = 0
            B = 1
            C = 2
            D = 3

        class L(list):
            pass

        class T(tuple):
            pass

        class A(np.ndarray):
            pass
        b = [0, 1, 0, 1]
        cases = [([E.A, E.B, E.C, E.D], b), (L([0, 1, 2, 3]), b), (T((0, 1, 2, 3)), b),
                 (np.arange(4).view(A), b), (np.ma.masked_array([0, 1, 2, 3]), b),
                 (np.array([0, 1, 2, 3], dtype=">i4"), b), ([0, 1, 2, 3], np.array(b, dtype=">i8"))]
        for a, bb in cases:
            self.assertTrue(bool(H.is_isomorphic(a, bb)), type(a))            # stock: wrong True
        with knownwrong.enabled(PID):
            for a, bb in cases:
                r = H.is_isomorphic(a, bb)
                self.assertIs(type(r), np.bool_)
                self.assertTrue(bool(r), type(a))                             # still stock's wrong answer
            self.assertEqual(core.active()[PID], {"replaced": 0, "fallback": len(cases)})

    def test_guard_never_raises(self):
        """Any error inside the guard's checks sends the call to stock with a 'guard error' reason."""
        from unittest import mock
        import numpy as np
        p = core.get(PID)

        def boom(*a, **k):
            raise RuntimeError("boom")
        with mock.patch.object(np, "isnan", boom):
            ok, why = p.guard([0.5, 1.5], [0, 1])
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error"), why)

    def test_bench_workloads_cover_the_call_forms(self):
        """PATCH.bench gives a tiny, an ordinary and a large call inside the guard, one-type and mixed bool+int lists,
        and calls that fall back (named 'falls back: ...'); each takes the route its name says through the real
        enabled wrapper and gives stock's answer (all are same-partition or stock-right cases)."""
        from scipy.cluster import hierarchy as H
        from knownwrong.patches.scipy_is_isomorphic import oracle
        p = core.get(PID)
        wl = p.bench()
        names = [w[0] for w in wl]
        for prefix in ("tiny:", "ordinary:", "large:", "one-type list:", "mixed bool+int list:",
                       "falls back: lossy list", "falls back: object array"):
            self.assertTrue(any(n.startswith(prefix) for n in names), (prefix, names))
        stock = H.is_isomorphic
        want = [stock(*a, **k) for _, a, k in wl]
        with knownwrong.enabled(PID):
            for (name, a, k), s in zip(wl, want):
                before = dict(core.active()[PID])
                r = H.is_isomorphic(*a, **k)
                after = core.active()[PID]
                route = "fallback" if name.startswith("falls back:") else "replaced"
                self.assertEqual(after[route], before[route] + 1, name)
                self.assertTrue(p.equal(s, r, a, k), name)
                if route == "replaced":
                    self.assertEqual(bool(r), oracle(*a, **k), name)

    def test_text_has_no_cost_figures_or_stale_sentences(self):
        """Cost is measured by knownwrong bench, never written in the text; history and false sentences are gone."""
        import inspect
        import re
        from knownwrong.patches import scipy_is_isomorphic as mod
        p = core.get(PID)
        text = " ".join((p.claim, p.limits, p.notes, inspect.getsource(mod)))
        cost = re.compile(r"\b\d+(\.\d+)?\s*x\b|\d\s*(us|µs|ms)\b|microsecond|\btimes (faster|slower)\b|"
                          r"\babout \d+(\.\d+)? times\b|\bmin of \d", re.I)
        self.assertIsNone(cost.search(text), cost.search(text) and cost.search(text).group(0))
        for stale in ("reproduces the audit count", "nothing compiled is involved", "same logic is in scipy main",
                      "fix round", "left to the core", "untouched", "converted once, as in stock"):
            self.assertNotIn(stale, text.lower())
        self.assertIsInstance(p.verify_quote, str)      # filled from the hostile check at the merge
        self.assertIn("knownwrong bench", p.limits)

    def test_exact_restore_after_disable(self):
        import scipy.cluster.hierarchy as H
        import scipy.cluster.hierarchy._hierarchy_impl as impl
        s1, s2 = H.is_isomorphic, impl.is_isomorphic
        self.assertIs(s1, s2)
        knownwrong.enable(PID)
        self.assertIs(H.is_isomorphic, impl.is_isomorphic)
        self.assertIsNot(H.is_isomorphic, s1)
        self.assertEqual(getattr(H.is_isomorphic, "__forge_layer__", None), PID)
        knownwrong.disable(PID)
        self.assertIs(H.is_isomorphic, s1)
        self.assertIs(impl.is_isomorphic, s2)
        self.assertTrue(bool(H.is_isomorphic([0, 1, 2, 3], [0, 1, 0, 1])))    # stock behaviour is back


if __name__ == "__main__":
    unittest.main()
