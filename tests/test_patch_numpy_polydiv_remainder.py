"""Certificate of the numpy-polydiv-remainder patch, an enabled call that fixes stock, identity with stock where stock
is right, the guard fall-backs, shadow mode, and exact restore after disable."""
import os
import tempfile
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "numpy-polydiv-remainder"


def _call(f, *a, **k):
    """('ok', q, r) or ('err', type, message), with the warnings it gave (category, text)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            q, r = f(*a, **k)
            out = ("ok", q, r)
        except Exception as e:
            out = ("err", type(e), str(e))
    return out, [(x.category, str(x.message)) for x in w]


class TestNumpyPolydivRemainder(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def assertSameArray(self, x, y, msg=None):
        import numpy as np
        self.assertIs(type(x), np.ndarray, msg)
        self.assertIs(type(y), np.ndarray, msg)
        self.assertEqual((x.dtype, x.shape, x.tobytes()), (y.dtype, y.shape, y.tobytes()), msg)

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_hashes_match_installed_source(self):
        ok, msg, _ = core.check(PID, run_certificate=False)
        self.assertTrue(ok, msg)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        from knownwrong.patches.numpy_polydiv_remainder import agrees, oracle
        cases = [([1e-9, 1e-9, 5e-9], [1, 0, 0]),                        # the audit example: a term dropped
                 ((1e-9, 1.0), (1, 0, 0)),                               # no division step: u itself
                 (np.array([2e-10, 3e-10, -7e-11, 4e-12]), np.array([2.0, 0.0, 0.0])),
                 (np.array([3.0, 1.0, 1e-9, 2e-9]), [1.0, 0.0, 0.0])]    # large quotient, small remainder
        for u, v in cases:
            self.assertFalse(agrees(np.polydiv(u, v)[1], oracle(u, v)), (u, v))     # stock is wrong
        with knownwrong.enabled(PID):
            for u, v in cases:
                q, r = np.polydiv(u, v)
                self.assertTrue(agrees(r, oracle(u, v)), (u, v, r))
                q2, r2 = np.polydiv(u=u, v=v)
                self.assertSameArray(r, r2)
                q3, r3 = np.lib._polynomial_impl.polydiv(u, v=v)
                self.assertSameArray(r, r3)
            q, r = np.polydiv([1e-9, 1e-9, 5e-9], [1, 0, 0])
            self.assertEqual(r.tolist(), [1e-9, 5e-9])
            self.assertEqual(core.active()[PID], {"replaced": 3 * len(cases) + 1, "fallback": 0})

    def test_large_coefficient_residue_is_removed(self):
        """Stock keeps a leading rounding residue above 1e-8 in r when coefficients are large."""
        import numpy as np
        from knownwrong.patches.numpy_polydiv_remainder import agrees, oracle
        rng = np.random.default_rng(3)
        found = 0
        for _ in range(400):
            u = rng.standard_normal(6) * 1e11
            v = rng.integers(1, 9, 3) / 3.0
            q, r = np.polydiv(u, v)
            if len(r) > len(oracle(u, v)):
                found += 1
                with knownwrong.enabled(PID):
                    q2, r2 = np.polydiv(u, v)
                if core.get(PID).guard(u, v)[0]:
                    self.assertTrue(agrees(r2, oracle(u, v)))
                    self.assertSameArray(q, q2)
                    self.assertSameArray(r2, r[len(r) - len(r2):])
        self.assertGreater(found, 0)

    def test_identical_to_stock_where_stock_is_right(self):
        """Value, dtype, shape, bytes, warnings and argument state, on seeded plain calls with error cases mixed in."""
        import numpy as np
        from knownwrong.patches.numpy_polydiv_remainder import _fuzz_case, agrees, oracle
        rng = np.random.default_rng(11)
        samples = [_fuzz_case(rng, t) for t in range(600)]
        samples += [([], [1.0]), ([1.0], []), (np.zeros((2, 2)), [1.0]), ([1.0, 2.0], [0.0, 1.0]),
                    ([1.0, np.nan], [1.0, 2.0]), ([np.inf, 1.0], [1.0]), (5.0, [1.0, 2.0]), ([1e308, 1e308], [1e-308, 1.0]),
                    ([1 + 2j, 3], [1, 1]), (np.array([1.0, 2.0], dtype=np.float32), [1.0, 3.0])]
        stock = np.polydiv
        want = []
        for u, v in samples:
            cu = u.copy() if hasattr(u, "copy") else u
            want.append((_call(stock, u, v), cu))
        n_right = 0
        with knownwrong.enabled(PID):
            for (u, v), ((s, sw), cu) in zip(samples, want):
                g, gw = _call(np.polydiv, u, v)
                self.assertEqual(gw, sw, (u, v))
                self.assertEqual(g[0], s[0], (u, v))
                if hasattr(u, "copy") and hasattr(cu, "tobytes"):
                    self.assertEqual(u.tobytes(), cu.tobytes())                     # argument left as it was
                if s[0] == "err":
                    self.assertEqual(g[1:], s[1:])
                    continue
                self.assertSameArray(g[1], s[1])                                    # q is always stock's
                try:
                    right = agrees(s[2], oracle(u, v))
                except Exception:
                    right = None
                if right:
                    n_right += 1
                    self.assertSameArray(g[2], s[2], (u, v))
        self.assertGreater(n_right, 300)

    def test_guard_falls_back_to_stock(self):
        import numpy as np
        p = core.get(PID)

        class L(list):
            pass

        class A(np.ndarray):
            pass
        calls = [
            ((np.poly1d([1e-9, 1e-9, 5e-9]), np.poly1d([1, 0, 0])), "poly1d"),
            ((np.array([1e-9, 1e-9, 5e-9]) + 0j, [1, 0, 0]), "complex"),
            ((np.array([1e-9, 1e-9, 5e-9], dtype=np.float32), [1, 0, 0]), "float32"),
            ((np.array([1e-9, 1e-9, 5e-9], dtype=">f8"), [1, 0, 0]), "byte-swapped"),
            ((np.array([1e-9, 1e-9, 5e-9], dtype=np.longdouble), [1, 0, 0]), "longdouble"),
            ((L([1e-9, 1e-9, 5e-9]), [1, 0, 0]), "list subclass"),
            ((np.array([1e-9, 1e-9, 5e-9]).view(A), [1, 0, 0]), "ndarray subclass"),
            (([1e-9, 1e-9, 5e-9], [True, False, False]), "bool items"),
            (([2**53 + 1, 1, 0], [1, 0, 0]), "int beyond 2**53"),
            (([1.0, 2.0, 3.0], [0, 1.0]), "leading zero divisor"),
            ((np.float64(2.0), [1.0, 2.0]), "scalar"),
            (([1e-200, 1e-200, 1e-200], [1e200, 1.0]), "underflow in the steps"),
            (([3.8, 3.32, 0.04, 0.0, 0.0], [0.95, 0.83, 0.01]), "exactly zero remainder computed as residue"),
        ]
        stock = np.polydiv
        want = [_call(stock, *a) for a, _ in calls]
        with knownwrong.enabled(PID):
            for (args, label), (s, sw) in zip(calls, want):
                self.assertFalse(p.guard(*args)[0], label)
                g, gw = _call(np.polydiv, *args)
                self.assertEqual(gw, sw, label)
                self.assertEqual(g[0], s[0], label)
                if s[0] == "ok":
                    for x, y in zip(g[1:], s[1:]):
                        self.assertIs(type(x), type(y), label)
                        self.assertEqual(np.asarray(x).tobytes(), np.asarray(y).tobytes(), label)
                else:
                    self.assertEqual(g[1:], s[1:], label)
            with self.assertRaises(TypeError):
                np.polydiv([1.0], [1.0], [1.0])
            with self.assertRaises(TypeError):
                np.polydiv([1.0], w=[1.0])
            st = core.active()[PID]
        self.assertEqual(st, {"replaced": 0, "fallback": len(calls) + 2, "unbound": 2})

    def test_guard_never_raises(self):
        from unittest import mock
        import numpy as np
        p = core.get(PID)

        def boom(*a, **k):
            raise RuntimeError("boom")
        with mock.patch.object(np, "isfinite", boom):
            ok, why = p.guard(np.array([1.0, 2.0]), np.array([1.0, 3.0]))
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error"), why)
        for args, kw in [((), {}), ((1,), {}), ((object(), object()), {}), ((), {"u": [1.0]})]:
            ok, why = p.guard(*args, **kw)
            self.assertFalse(ok)

    def test_guard_runs_no_code_of_the_caller(self):
        import numpy as np
        hits = []

        class F(float):
            def __float__(self):
                hits.append("float")
                return 1.0

        class Meta(type):
            def __eq__(cls, other):
                hits.append("eq")
                return type.__eq__(cls, other)

            def __hash__(cls):
                hits.append("hash")
                return type.__hash__(cls)

        class I(int, metaclass=Meta):
            pass
        p = core.get(PID)
        for u in ([F(1e-9), 1e-9, 5e-9], [I(1), 2, 3]):
            hits.clear()
            self.assertFalse(p.guard(u, [1, 0, 0])[0])
            self.assertEqual(hits, [])

    def test_shadow_returns_stock_and_writes_one_line(self):
        import json
        import numpy as np
        from knownwrong.shadow import shadow
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            u, v = [1e-9, 1e-9, 5e-9], [1, 0, 0]
            s = np.polydiv(u, v)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                with shadow([PID], led):
                    out = np.polydiv(u, v)
                    out2 = np.polydiv([3.0, 5.0, 2.0], [2.0, 1.0])
            self.assertEqual(len(w), 0)
            self.assertSameArray(out[1], s[1])
            self.assertEqual(out[1].tolist(), [5e-9])                               # stock's answer
            with open(led, encoding="utf-8") as f:
                lines = [json.loads(x) for x in f]
            self.assertEqual([x["same"] for x in lines], [False, True])
            self.assertEqual(out2[1].tolist(), [0.25])
        finally:
            os.remove(led)

    def test_bench_workloads_take_the_route_their_names_say(self):
        import numpy as np
        p = core.get(PID)
        wl = p.bench()
        names = [w[0] for w in wl]
        for prefix in ("tiny:", "ordinary:", "large:", "falls back:"):
            self.assertTrue(any(n.startswith(prefix) for n in names), (prefix, names))
        want = [np.polydiv(*a, **k) for _, a, k in wl]
        with knownwrong.enabled(PID):
            for (name, a, k), s in zip(wl, want):
                before = dict(core.active()[PID])
                r = np.polydiv(*a, **k)
                after = core.active()[PID]
                route = "fallback" if name.startswith("falls back:") else "replaced"
                self.assertEqual(after[route], before[route] + 1, name)
                if route == "replaced":
                    self.assertTrue(p.equal(s, r, a, k), name)

    def test_text_has_no_cost_figures(self):
        import inspect
        import re
        from knownwrong.patches import numpy_polydiv_remainder as mod
        p = core.get(PID)
        text = " ".join((p.claim, p.limits, p.notes, inspect.getsource(mod)))
        cost = re.compile(r"\b\d+(\.\d+)?\s*x\b|\d\s*(us|µs|ms)\b|microsecond|\btimes (faster|slower)\b|"
                          r"\babout \d+(\.\d+)? times\b", re.I)
        self.assertIsNone(cost.search(text), cost.search(text) and cost.search(text).group(0))
        self.assertIsInstance(p.verify_quote, str)      # filled from the hostile check at the merge
        self.assertIn("knownwrong bench", p.limits)

    def test_exact_restore_after_disable(self):
        import numpy as np
        import numpy.lib._polynomial_impl as impl
        s1, s2 = np.polydiv, impl.polydiv
        self.assertIs(s1, s2)
        knownwrong.enable(PID)
        self.assertIs(np.polydiv, impl.polydiv)
        self.assertIsNot(np.polydiv, s1)
        self.assertEqual(getattr(np.polydiv, "__forge_layer__", None), PID)
        self.assertIs(np.polydiv._implementation, s1._implementation)
        knownwrong.disable(PID)
        self.assertIs(np.polydiv, s1)
        self.assertIs(impl.polydiv, s2)
        self.assertEqual(np.polydiv([1e-9, 1e-9, 5e-9], [1, 0, 0])[1].tolist(), [5e-9])   # stock behaviour back


if __name__ == "__main__":
    unittest.main()
