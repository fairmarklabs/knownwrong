"""Certificate of the numpy-strings-partition patch (and of its rpartition twin), plus guard fall-backs and restore."""
import unittest

import _path  # noqa: F401
import knownwrong
from knownwrong import core
from knownwrong.patches import numpy_strings_partition as M


def _vals(res):
    return [x.tolist() for x in res]


class TestNumpyStringsPartition(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get("numpy-strings-partition").certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_certificate_rpartition(self):
        cr = M.RPARTITION_PATCH.certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        a = np.array(["b"])
        self.assertEqual(_vals(np.strings.partition(a, "bc")), [[""], ["b"], [""]])          # stock: wrong
        self.assertEqual(_vals(np.strings.rpartition(np.array(["ab"]), "aba")), [[""], ["ab"], [""]])
        with knownwrong.enabled("numpy-strings-partition", "numpy-strings-rpartition"):
            r = np.strings.partition(a, "bc")
            self.assertEqual(_vals(r), [list(x) for x in zip("b".partition("bc"))])
            self.assertEqual([x.dtype for x in r], [np.dtype("U1"), np.dtype("U1"), np.dtype("U0")])
            self.assertEqual(_vals(np.strings.partition(["b"], "bc")), [["b"], [""], [""]])     # list input
            self.assertEqual(np.char.partition(a, "bc").tolist(), [["b", "", ""]])              # numpy.char too
            self.assertEqual(_vals(np.strings.partition(np.array([b"ab", b"x"]), b"abc")),
                             [[b"ab", b"x"], [b"", b""], [b"", b""]])                         # bytes_
            self.assertEqual(_vals(np.strings.rpartition(np.array(["ab"]), "aba")), [[""], [""], ["ab"]])
            self.assertEqual(np.char.rpartition(np.array(["ab"]), "aba").tolist(), [["", "", "ab"]])
            st = core.active()
        self.assertEqual(st["numpy-strings-partition"], {"replaced": 4, "fallback": 0})
        self.assertEqual(st["numpy-strings-rpartition"], {"replaced": 2, "fallback": 0})

    def test_identical_to_stock_where_stock_is_right(self):
        import numpy as np
        rng = np.random.default_rng(11)
        calls = []
        for _ in range(300):
            a, sep = M._case(rng)
            calls.append((a, sep))
        calls += [(np.array(["Numpy is nice!"]), " "), (np.array(["aAaAaA", "  aA  ", "abBABba"]), "A"),
                  (np.array([["ab", "cd"], ["e", "abcd"]]), "zzzzzz"), (np.array("abc"), "abcdz")]
        for name in ("partition", "rpartition"):
            stock = getattr(np.strings, name)
            right = name == "rpartition"
            want = [(stock(a, s), M._matches(stock(a, s), M.oracle(a, s, right))) for a, s in calls]
            self.assertTrue(sum(ok for _, ok in want) > 200)
            with knownwrong.enabled("numpy-strings-" + name):
                got = [getattr(np.strings, name)(a, s) for a, s in calls]
                n_repl = core.active()["numpy-strings-" + name]["replaced"]
            self.assertGreater(n_repl, 50)
            for (s_out, s_ok), n_out, (a, sep) in zip(want, got, calls):
                self.assertTrue(M._matches(n_out, M.oracle(a, sep, right)), (name, a, sep))
                if s_ok:
                    self.assertTrue(M._identical(s_out, n_out), (name, a, sep))

    def test_guard_fallbacks(self):
        import numpy as np
        g = M.guard
        a = np.array(["b"])
        self.assertEqual(g(a, "bc"), (True, ""))
        cases = {
            "fits": (a, "b"),
            "array sep": (a, np.array("bc")),
            "numpy scalar sep": (a, np.str_("bc")),
            "bytes sep on str_": (a, b"bc"),
            "str sep on bytes_": (np.array([b"b"]), "bc"),
            "StringDType": (np.array(["b"], dtype=np.dtypes.StringDType()), "bc"),
            "subclass": (np.ndarray.view(np.array(["b"]), np.char.chararray), "bc"),
            "masked": (np.ma.array(["b"]), "bc"),
            "byte order": (np.array(["b"], dtype=">U1"), "bc"),
            "empty": (np.array([], dtype="U1"), "bc"),
            "NUL": (a, "b\x00"),
            "nested list": ([["b"]], "bc"),
            "mixed list": (["b", 1], "bc"),
            "empty list": ([], "bc"),
            "str a": ("b", "bc"),
        }
        for label, (x, sep) in cases.items():
            ok, why = g(x, sep)
            self.assertFalse(ok, label)
            self.assertTrue(why, label)
        self.assertEqual(g(a, "bc", 0)[0], False)
        self.assertEqual(g(a, "bc", like=None)[0], False)
        self.assertEqual(g(a, sep="bc"), (True, ""))       # sep by keyword is the same call (same signature)
        # through the enabled path, fall-backs return exactly what stock returns (or raise what stock raises)
        stock = np.strings.partition
        with knownwrong.enabled("numpy-strings-partition"):
            for label in ("fits", "array sep", "byte order", "nested list"):
                x, sep = cases[label]
                self.assertTrue(M._identical(stock(x, sep), np.strings.partition(x, sep)), label)
            for label in ("empty", "empty list", "StringDType"):     # stock raises; so does the enabled call
                x, sep = cases[label]
                with self.assertRaises(Exception) as c1:
                    stock(x, sep)
                with self.assertRaises(type(c1.exception)):
                    np.strings.partition(x, sep)
            with self.assertRaises(ValueError):
                np.strings.partition(a, "")                   # stock's own 'empty separator'
            st = core.active()["numpy-strings-partition"]
        self.assertEqual(st, {"replaced": 0, "fallback": 8})

    def test_exact_restore_after_disable(self):
        import numpy as np
        import numpy._core.defchararray as D
        import numpy._core.strings as S
        names = [(S, "partition"), (np.strings, "partition"), (D, "strings_partition"), (np.char, "strings_partition"),
                 (S, "rpartition"), (np.strings, "rpartition"), (D, "strings_rpartition"),
                 (np.char, "strings_rpartition")]
        before = [getattr(m, n) for m, n in names]
        with knownwrong.enabled("numpy-strings-partition", "numpy-strings-rpartition"):
            during = [getattr(m, n) for m, n in names]
            self.assertTrue(all(getattr(x, "__forge_layer__", None) for x in during))
            self.assertIs(during[0], during[1])
            self.assertIs(during[0], during[2])
        after = [getattr(m, n) for m, n in names]
        for b, x in zip(before, after):
            self.assertIs(b, x)
        self.assertEqual(_vals(np.strings.partition(np.array(["b"]), "bc")), [[""], ["b"], [""]])   # stock again

    def test_restore_when_numpy_char_first_imported_inside_enable(self):
        """Fresh process, numpy.char / defchararray not yet imported: after disable() every name is stock again."""
        import subprocess
        import sys
        code = "\n".join([
            "import sys; sys.path.insert(0, %r)" % _path.LAYER,
            "import numpy as np, knownwrong",
            "from knownwrong.patches import numpy_strings_partition as M",
            "knownwrong.core.register(M.RPARTITION_PATCH)",
            "with knownwrong.enabled('numpy-strings-partition', 'numpy-strings-rpartition', certify=False):",
            "    assert np.char.partition(np.array(['b']), 'bc').tolist() == [['b', '', '']]",
            "import numpy._core.defchararray as D, numpy._core.strings as S",
            "assert D.strings_partition is S.partition and D.strings_rpartition is S.rpartition",
            "assert np.strings.partition is S.partition and np.char.strings_partition is S.partition",
            "assert not hasattr(S.partition, '__forge_layer__') and not hasattr(S.rpartition, '__forge_layer__')",
            "assert 'strings_partition' not in vars(np.char)",
            "print('restored')"])
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("restored", r.stdout)

    # ---------------------------------------------------------------- call shapes, guard safety, documented limits
    def test_wrong_arity_raises_stock_error(self):
        """Wrong-arity calls raise exactly stock's exception (type and message), naming partition()."""
        import numpy as np
        a, s = np.array(["b"]), "bc"
        forms = [((a,), {}), ((), {}), ((), {"a": a}), ((), {"sep": s}), ((a, s), {"a": a}), ((a, s, 0), {}),
                 ((a, s), {"like": None}), ((), {"a": a, "sep": s, "x": 1}), ((s,), {"a": a})]
        for name in ("partition", "rpartition"):
            stock = getattr(np.strings, name)
            want = []
            for args, kw in forms:
                with self.assertRaises(TypeError) as c:
                    stock(*args, **kw)
                want.append(str(c.exception))
            with knownwrong.enabled("numpy-strings-" + name):
                f = getattr(np.strings, name)
                self.assertIsNot(f, stock)
                for (args, kw), msg in zip(forms, want):
                    with self.assertRaises(TypeError) as c:
                        f(*args, **kw)
                    self.assertEqual(str(c.exception), msg, (name, args, kw))
                    self.assertNotIn("guard", str(c.exception))
                    ok, why = M.guard(*args, **kw)               # the guard itself says no, never raises
                    self.assertFalse(ok)
                    self.assertTrue(why)
                st = core.active()["numpy-strings-" + name]
            # none of these calls binds to stock's signature: the core sends each straight to stock (counter "unbound")
            self.assertEqual(st, {"replaced": 0, "fallback": len(forms), "unbound": len(forms)})

    def test_keyword_call_forms_are_fixed(self):
        """(a, sep=) and (a=, sep=) bind like (a, sep): in the guard, and the answer is str.partition's."""
        import numpy as np
        a = np.array(["b", "xb"])
        with knownwrong.enabled("numpy-strings-partition", "numpy-strings-rpartition"):
            for args, kw in (((a,), {"sep": "bcd"}), ((), {"a": a, "sep": "bcd"}), ((), {"sep": "bcd", "a": a})):
                self.assertEqual(_vals(np.strings.partition(*args, **kw)), [["b", "xb"], ["", ""], ["", ""]])
                self.assertEqual(_vals(np.strings.rpartition(*args, **kw)), [["", ""], ["", ""], ["b", "xb"]])
            st = core.active()
        self.assertEqual(st["numpy-strings-partition"], {"replaced": 3, "fallback": 0})

    def test_guard_never_raises(self):
        """A crash inside the guard body returns (False, 'guard error: ...'): the call goes to stock."""
        import numpy as np
        real = M._guard

        def boom(a, sep):
            raise RuntimeError("boom")
        M._guard = boom
        try:
            ok, why = M.guard(np.array(["b"]), "bc")
            self.assertFalse(ok)
            self.assertTrue(why.startswith("guard error: RuntimeError"), why)
            with knownwrong.enabled("numpy-strings-partition", certify=False):
                self.assertEqual(_vals(np.strings.partition(np.array(["b"]), "bc")), [[""], ["b"], [""]])  # stock
        finally:
            M._guard = real

    def test_nep18_difference_is_documented(self):
        """Documented: the wrapper is a plain function, not a dispatcher. It keeps stock's _implementation; a handler keyed on the stock dispatcher still works, one keyed on the
        enabled name is not found."""
        import numpy as np
        stock = np.strings.partition
        self.assertEqual(type(stock).__name__, "_ArrayFunctionDispatcher")
        handled = {}

        class Duck:
            def __array_function__(self, func, types, args, kwargs):
                return handled[func](*args, **kwargs) if func in handled else NotImplemented

        handled[stock] = lambda a, sep: "stock key"
        with knownwrong.enabled("numpy-strings-partition", certify=False):
            w = np.strings.partition
            self.assertIs(w._implementation, stock._implementation)   # kept by the core; it is stock's own code
            self.assertIs(w.__forge_stock__, stock)
            self.assertEqual(w(Duck(), "x"), "stock key")            # handler keyed on the stock object works
            handled.clear()
            handled[np.strings.partition] = lambda a, sep: "wrapper key"
            with self.assertRaises(TypeError):                         # keyed on the wrapper: not found
                w(Duck(), "x")
        for word in ("NEP-18", "_implementation", "_ArrayFunctionDispatcher"):
            self.assertIn(word, M.PATCH.limits)

    def test_rpartition_is_its_own_registered_patch(self):
        """numpy-strings-rpartition is registered by its one-line file; each patch leaves the other function stock."""
        import numpy as np
        ps = core.patches()
        self.assertIs(ps.get("numpy-strings-rpartition"), M.RPARTITION_PATCH)
        self.assertIs(ps.get("numpy-strings-partition"), M.PATCH)
        self.assertFalse(M.RPARTITION_PATCH.opt_in)
        self.assertNotIn("rpartition", M.PATCH.claim)
        self.assertIn("numpy.strings.rpartition and numpy.char.rpartition are not changed by this patch",
                      M.PATCH.limits)
        self.assertIn("numpy.strings.partition and numpy.char.partition are not changed by this patch",
                      M.RPARTITION_PATCH.limits)
        p, r = np.strings.partition, np.strings.rpartition
        with knownwrong.enabled("numpy-strings-partition", certify=False):
            self.assertIs(np.strings.rpartition, r)
            self.assertEqual(_vals(np.strings.rpartition(np.array(["ab"]), "aba")), [[""], ["ab"], [""]])  # stock
        with knownwrong.enabled("numpy-strings-rpartition", certify=False):
            self.assertIs(np.strings.partition, p)
            self.assertEqual(_vals(np.strings.rpartition(np.array(["ab"]), "aba")), [[""], [""], ["ab"]])
            self.assertEqual(np.char.rpartition(np.array(["ab"]), "aba").tolist(), [["", "", "ab"]])
        self.assertIs(np.strings.rpartition, r)

    def test_c_dtype_goes_to_stock(self):
        """numpy's 'c' dtype has kind 'S' and item size 1. The guard says no (dtype char is not 'S'), and the
        enabled call raises exactly stock's exception (type and message) on 1-d, 0-d and 2-d arrays, both routes."""
        import numpy as np
        inputs = M._c_dtype_inputs(np)
        self.assertEqual([x.ndim for x, _ in inputs], [1, 0, 2])
        self.assertTrue(all(x.dtype.char == "c" and x.dtype.kind == "S" for x, _ in inputs))
        for x, sep in inputs:
            ok, why = M.guard(x, sep)
            self.assertFalse(ok, x.shape)
            self.assertTrue(why)
        for name in ("partition", "rpartition"):
            routes = ("strings", "char")
            want = [[M._outcome(getattr(getattr(np, r), name), (x, sep), {}) for r in routes] for x, sep in inputs]
            with knownwrong.enabled("numpy-strings-" + name):
                got = [[M._outcome(getattr(getattr(np, r), name), (x, sep), {}) for r in routes] for x, sep in inputs]
                st = core.stats("numpy-strings-" + name)
            self.assertEqual(got, want, name)
            self.assertTrue(all(o[0] == "raise" for row in want for o in row))
            self.assertEqual((st["replaced"], st["replacement_raised_like_stock"], st["replacement_failed"]), (0, 0, 0))
            self.assertEqual(st["fallback"], 2 * len(inputs))
        self.assertIn("'c' dtype", M.PATCH.limits)
        self.assertIn("'c' dtype", M.RPARTITION_PATCH.limits)

    def test_guard_tests_types_by_identity(self):
        """Arguments whose classes run code on hashing, comparing or instance checks: the guard says no and runs
        none of that code (no warning while it decides)."""
        import warnings
        import numpy as np

        class Meta(type):
            def __hash__(cls):
                warnings.warn("metaclass hash ran", UserWarning)
                return type.__hash__(cls)

            def __eq__(cls, other):
                warnings.warn("metaclass eq ran", UserWarning)
                return type.__eq__(cls, other)

            def __instancecheck__(cls, obj):
                warnings.warn("metaclass instancecheck ran", UserWarning)
                return type.__instancecheck__(cls, obj)

        SepS = Meta("SepS", (str,), {})
        SepB = Meta("SepB", (bytes,), {})
        L = Meta("L", (list,), {})
        T = Meta("T", (tuple,), {})
        A = Meta("A", (np.ndarray,), {})
        arr = np.array(["b"])
        calls = [(arr, SepS("bc")), ([b"b"], SepB(b"bc")), (L(["b"]), "bc"), (T(("b",)), "bc"),
                 (arr.view(A), "bc"), (["b", SepS("b")], "bc")]
        for a, sep in calls:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                ok, why = M.guard(a, sep)
            self.assertFalse(ok, type(a))
            self.assertEqual(len(w), 0, [str(x.message) for x in w])

    def test_certificate_covers_broken_cases(self):
        """The certificate runs through the real enabled wrapper: wrong-arity calls, keyword call forms, tuples and
        the metaclass-hash lists; the core counts its replaced calls."""
        import numpy as np
        stock = np.strings.partition
        cr = core.get("numpy-strings-partition").certificate()
        self.assertTrue(cr.ok, cr.detail)
        self.assertIs(np.strings.partition, stock)                    # the certificate switched its wrapper off
        self.assertNotIn("numpy-strings-partition", core.active())
        for part in ("through the enabled wrapper", "wrong-arity calls", "exception not identical to stock 0",
                     "called with keywords", "metaclass-hash lists", "warnings or result not stock's 0",
                     "core guard errors and replacement failures 0"):
            self.assertIn(part, cr.detail)
        with knownwrong.enabled("numpy-strings-partition"):          # also certifies through an active wrapper
            n0 = core.stats("numpy-strings-partition")["replaced"]
            cr = core.get("numpy-strings-partition").certificate()
            self.assertTrue(cr.ok, cr.detail)
            self.assertGreater(core.stats("numpy-strings-partition")["replaced"], n0)
        from knownwrong.shadow import shadow
        import os
        import tempfile
        d = tempfile.mkdtemp()
        led = os.path.join(d, "l.jsonl")
        with shadow(["numpy-strings-partition"], led, certify=False):  # shadowed: refuses, does not fake a pass
            self.assertFalse(core.get("numpy-strings-partition").certificate().ok)
        if os.path.exists(led):
            os.remove(led)
        os.rmdir(d)

    def test_guard_runs_no_caller_code_metaclass_hash(self):
        """A list/tuple of str subclasses whose metaclass __hash__ warns: the enabled call gives exactly stock's
        warnings (the guard must not hash the items' classes), and the same result."""
        import warnings
        import numpy as np

        for base, s1, s2, seps in ((str, "ab", "cd", ("b", "abcd")), (bytes, b"ab", b"cd", (b"b", b"abcd"))):
            class Meta(type):
                def __hash__(cls):
                    warnings.warn("metaclass hash ran", UserWarning)
                    return type.__hash__(cls)
            MS = Meta("MS", (base,), {})
            inputs = [[MS(s1), MS(s2)], (MS(s1),), [s1, MS(s2)], [MS(s1)] * 5]
            for a in inputs:
                for sep in seps:
                    for route in ("strings", "char"):
                        def call():
                            f = getattr(getattr(np, route), "partition")
                            with warnings.catch_warnings(record=True) as w:
                                warnings.simplefilter("always")
                                out = M._outcome(f, (a, sep), {})    # stock raises ValueError on some bytes lists
                            return out, len(w)
                        s_out, s_n = call()
                        with knownwrong.enabled("numpy-strings-partition"):
                            n_out, n_n = call()
                            st = core.stats("numpy-strings-partition")
                        self.assertEqual(n_n, s_n, (base, a, sep, route))
                        self.assertEqual(s_out[0], n_out[0])
                        if s_out[0] == "raise":
                            self.assertEqual(s_out, n_out)
                        elif route == "strings":
                            self.assertTrue(M._identical(s_out[1], n_out[1]), (a, sep))
                        else:
                            self.assertEqual(s_out[1].tolist(), n_out[1].tolist())
                            self.assertEqual(s_out[1].dtype, n_out[1].dtype)
                        self.assertEqual((st["replaced"], st["guard_raised"]), (0, 0))

    def test_pins_match_installed(self):
        ok, msg, _ = core.check(core.get("numpy-strings-partition"), run_certificate=False)
        self.assertTrue(ok, msg)
        ok, msg, _ = core.check(M.RPARTITION_PATCH, run_certificate=False)
        self.assertTrue(ok, msg)


if __name__ == "__main__":
    unittest.main()
