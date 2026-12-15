"""Certificate of the numpy-strings-case patch, enabled calls, identity with stock where stock is right, guard
fall-backs and exact restore."""
import unittest
import warnings

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "numpy-strings-case"
METHODS = ("upper", "lower", "capitalize", "swapcase", "title")


def _same(x, y):
    from knownwrong.patches.numpy_strings_case import _identical
    return _identical(x, y)


def _interleaved(a, rounds=11):
    """(best stock time, best enabled time) of numpy.strings.upper(a), measured alternately inside one enabled
    block (stock = core.stock_callable, called as numpy.strings.upper calls it), so drift on a shared PC hits both."""
    import time
    import numpy as np
    ts = tp = 1e9
    with knownwrong.enabled(PID):
        stock = core.stock_callable(PID)
        for _ in range(rounds):
            t = time.perf_counter()
            stock(np.asarray(a), a.dtype, "upper")
            ts = min(ts, time.perf_counter() - t)
            t = time.perf_counter()
            np.strings.upper(a)
            tp = min(tp, time.perf_counter() - t)
        assert core.active()[PID]["replaced"] == rounds
    return ts, tp


def _cost_ratio(a, bound, tries=3):
    """(lowest enabled/stock time ratio seen, text). Measures again, up to `tries` times, while the ratio is not
    below bound: other work on the PC can spoil one measurement (seen on 11 Dec 2026: 1.407 against a bound of 1.4
    while another long job ran), and the two calls are timed alternately, so a quiet measurement is the one that
    says what the patch costs."""
    best = None
    for _ in range(tries):
        ts, tp = _interleaved(a)
        if best is None or tp / ts < best[0]:
            best = (tp / ts, f"stock {ts*1e3:.1f} ms, patched {tp*1e3:.1f} ms")
        if best[0] < bound:
            break
    return best


class TestNumpyStringsCase(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)
        self.assertIn("12500 calls", cr.detail)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        import numpy as np
        self.assertEqual(np.strings.upper(np.array(["ß"])).tolist(), ["S"])            # stock cuts
        self.assertEqual(np.strings.upper(["ß", "aß"]).tolist(), ["SS", "AS"])
        data = ["ß", "aß", "ŉ", "ﬁx", "ΐ", "İ", "ǅ"]
        with knownwrong.enabled(PID):
            r = np.strings.upper(np.array(["ß"]))
            self.assertEqual(r.tolist(), ["SS"])
            self.assertEqual(r.dtype, np.dtype("<U2"))
            self.assertEqual(np.strings.upper(["ß", "aß"]).tolist(), ["SS", "ASS"])
            self.assertEqual(np.char.upper(np.array(["aß"])).tolist(), ["ASS"])        # numpy.char: same objects
            for m in METHODS:
                for mod in (np.strings, np.char):
                    got = getattr(mod, m)(np.array(data)).tolist()
                    self.assertEqual(got, [getattr(s, m)() for s in data], (mod.__name__, m))
            self.assertEqual(np.strings.lower(np.array(["İ"])).tolist(), ["i̇"])
            self.assertEqual(np.strings.title(np.array([["ßa", "b"], ["c", "ﬂ"]])).tolist(), [["Ssa", "B"], ["C", "Fl"]])
            z = np.strings.upper(np.array("ß"))                                          # 0-d
            self.assertEqual((z.shape, z[()]), ((), "SS"))
            be = np.strings.swapcase(np.array(["ß"], dtype=">U1"))                       # big-endian keeps order
            self.assertEqual((be.tolist(), be.dtype.str), (["SS"], ">U2"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                ca = np.char.array(["ß", "ab"])
                self.assertEqual(ca.upper().tolist(), ["SS", "AB"])                     # chararray method too
            self.assertGreater(core.active()[PID]["replaced"], 0)

    def test_identical_to_stock_where_stock_is_right(self):
        import numpy as np
        rng = np.random.default_rng(11)
        letters = np.array(list("abcXYZ019 _"))
        samples = [
            np.array(["".join(rng.choice(letters, 6)) for _ in range(500)]),
            np.array(["straße", "ŉx", "ﬁne"], dtype="U9"),         # non-ASCII, wide enough: stock right
            np.array(["Ölçü", "ÉCOLE", "ﬀ"], dtype="U4"),
            np.asfortranarray(np.array([["aé", "b"], ["c", "D"]])),
            np.array(["ab", "cd", "ef", "gh"])[::2],
            np.array(["ab", "cd"], dtype=">U3"),
            np.array("hello"),
            np.array([], dtype="U3"),
            np.empty((0, 2), dtype="U1"),
            np.array(["a\x00b", "\ud800x"]),
        ]
        stock = {(i, m): getattr(np.strings, m)(a) for i, a in enumerate(samples) for m in METHODS}
        with knownwrong.enabled(PID):
            for i, a in enumerate(samples):
                for m in METHODS:
                    self.assertTrue(_same(stock[(i, m)], getattr(np.strings, m)(a)), (i, m))
                    self.assertTrue(_same(stock[(i, m)], getattr(np.char, m)(a)), (i, m))
        # replacement called directly returns stock's own object type and bytes (no copy semantics change)
        from knownwrong.patches.numpy_strings_case import replacement
        a = samples[1]
        self.assertTrue(_same(replacement(a, a.dtype, "upper"), stock[(1, "upper")]))

    def test_guard_fallbacks(self):
        import numpy as np
        from knownwrong.patches.numpy_strings_case import guard
        a = np.array(["ß"])
        self.assertEqual(guard(a, a.dtype, "upper"), (True, ""))
        b = np.array([b"ab"])
        t = np.array(["ß"], dtype=np.dtypes.StringDType())
        o = np.array(["ß"], dtype=object)
        cases = {
            "extra arg": guard(a, a.dtype, "upper", ()),
            "kwarg": guard(a, a.dtype, "upper", x=1),
            "two args": guard(a, a.dtype),
            "other method": guard(a, a.dtype, "encode"),
            "method not str": guard(a, a.dtype, b"upper"),
            "subclass": guard(a.view(np.ma.MaskedArray), a.dtype, "upper"),
            "bytes": guard(b, b.dtype, "upper"),
            "StringDType": guard(t, t.dtype, "upper"),
            "object": guard(o, o.dtype, "upper"),
            "other out dtype": guard(a, np.dtype("U5"), "upper"),
            "metadata": guard(a.astype(np.dtype("U1", metadata={"k": 1})),
                              np.dtype("U1", metadata={"k": 1}), "upper"),
        }
        for k, (ok, why) in cases.items():
            self.assertFalse(ok, k)
            self.assertTrue(why, k)
        # end to end: these calls go to stock and give stock's answers / exceptions
        s_b = np.strings.upper(b)
        s_t = np.strings.upper(t)
        s_enc = np.strings.encode(np.array(["ß"]), "utf-8")
        with self.assertRaises(TypeError) as stock_err:
            np.strings.upper(o)
        with knownwrong.enabled(PID):
            self.assertTrue(_same(np.strings.upper(b), s_b))
            self.assertEqual(np.strings.upper(t).tolist(), s_t.tolist())
            self.assertTrue(_same(np.strings.encode(np.array(["ß"]), "utf-8"), s_enc))
            with self.assertRaises(TypeError) as err:
                np.strings.upper(o)
            st = core.active()[PID]
        self.assertEqual(str(err.exception), str(stock_err.exception))
        self.assertEqual(st, {"replaced": 0, "fallback": 4})   # bytes, StringDType, encode, object: all to stock

    def test_non_ascii_text_that_cannot_grow_is_not_rerun(self):
        """Only elements holding one of the 103 growing code points are picked, not every non-ASCII element."""
        import numpy as np
        from knownwrong.patches import numpy_strings_case as P
        for strs in (["привет", "МИР", "ёлка"], ["λόγος", "ΣΟΦΙΑ", "ς"], ["的一是不了", "日本語", "한국어"],
                     ["blåbær", "ØL"]):
            for bo in ("<", ">"):
                a = np.array(strs, dtype=f"{bo}U12")
                self.assertEqual(P._grow_rows(a)[1].size, 0, strs)
        a = np.array(["abc", "straße", "ЖЖ", "ﬁ", "ΐ"])
        self.assertEqual(P._grow_rows(a)[1].tolist(), [1, 3, 4])
        b = np.array(["abc", "straße", "ЖЖ", "ﬁ", "ΐ"], dtype=">U8")[::-1]
        self.assertEqual(P._grow_rows(b)[1].tolist(), [0, 1, 3])
        self.assertEqual(P.scan_grow_set(), P.table_grow_set())

    def test_cost_on_non_ascii_text_below_1_6x(self):
        import time
        import numpy as np
        rng = np.random.default_rng(5)
        al = np.array(list("абвгдежзийклмнопрстуфхцчшщ"))
        a = np.array(["".join(rng.choice(al, int(rng.integers(3, 10)))) for _ in range(60_000)])
        ratio, text = _cost_ratio(a, 1.6)
        self.assertLess(ratio, 1.6, text)

    def test_padded_columns_are_not_looked_up(self):
        """The table lookup reads only the columns that can hold a growing code point when the last column is
        padding. Deterministic: record the shape the table is indexed with."""
        from unittest import mock
        import numpy as np
        from knownwrong.patches import numpy_strings_case as P
        gmin, tab = P._lookup()
        seen = []

        class Rec(np.ndarray):
            def __getitem__(self, key):
                seen.append(getattr(key, "shape", None))
                return np.asarray(self)[key]
        words = ["привет", "мир", "ёлка", "straße", "abc"] * 1000
        for bo in ("<", ">"):
            for w in (32, 64):
                a = np.array(words, dtype=f"{bo}U{w}")
                seen.clear()
                with mock.patch.object(P, "_LOOKUP", (gmin, tab.view(Rec))):
                    rows = P._grow_rows(a)[1]
                self.assertEqual(rows.tolist(), list(range(3, 5000, 5)), (bo, w))
                self.assertEqual(seen, [(5000, 6)], (bo, w))         # 6 columns read, not w
        # trimming from the left too, and the result is still right end to end
        a = np.array(["ab" + "ß", "cdЖ"], dtype="U40")
        self.assertEqual(P._scan_columns(a.view(np.uint32).reshape(2, 40), gmin), (2, 3))
        with knownwrong.enabled(PID):
            self.assertEqual(np.strings.upper(a).tolist(), ["ABSS", "CDЖ"])

    def test_cost_on_padded_non_ascii_below_1_4x(self):
        """Padded non-ASCII text: the skipped padding keeps the cost near the natural-width cost."""
        import time
        import numpy as np
        rng = np.random.default_rng(6)
        al = np.array(list("абвгдежзийклмнопрстуфхцчшщ"))
        a = np.array(["".join(rng.choice(al, int(rng.integers(3, 10)))) for _ in range(100_000)], dtype="U64")
        ratio, text = _cost_ratio(a, 1.4)
        self.assertLess(ratio, 1.4, text)

    def test_replacement_uses_the_captured_stock(self):
        """Hardened core, point c: while active the replacement calls core.stock_callable(PID), never a name looked
        up at call time. Spies put later on the compiled function's module names, or on top of the patched slot,
        must not be called back by the replacement."""
        import numpy as np
        import numpy._core.strings as ns
        import numpy._core.multiarray as ma
        import numpy._core._multiarray_umath as mu
        from knownwrong.patches import numpy_strings_case as P
        compiled = mu._vec_string
        calls = {"ma": 0, "mu": 0, "top": 0}

        def spy(tag, f):
            def s(*a, **k):
                calls[tag] += 1
                return f(*a, **k)
            return s
        with knownwrong.enabled(PID):
            self.assertIs(core.stock_callable(PID), compiled)
            self.assertIs(P._stock_vec_string(), compiled)
            wrapper = ns.__dict__["_vec_string"]
            ma._vec_string, mu._vec_string = spy("ma", compiled), spy("mu", compiled)
            ns._vec_string = spy("top", wrapper)
            try:
                r = np.strings.upper(np.array(["ß", "aß"]))
            finally:
                ma._vec_string = compiled
                mu._vec_string = compiled
                ns._vec_string = wrapper
            self.assertEqual(r.tolist(), ["SS", "ASS"])
            self.assertEqual(calls, {"ma": 0, "mu": 0, "top": 1})
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": 0})
        self.assertIsNone(core.stock_callable(PID))
        self.assertIs(ma._vec_string, compiled)
        self.assertIs(mu._vec_string, compiled)

    def test_guard_never_raises(self):
        from unittest import mock
        import numpy as np
        from knownwrong.patches.numpy_strings_case import guard
        a = np.array(["a"])
        with mock.patch.object(np, "dtypes", object()):          # in memory: makes the guard body fail
            ok, why = guard(a, a.dtype, "upper")
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error: AttributeError"), why)
        self.assertEqual(guard(a, a.dtype, "upper"), (True, ""))

    def test_invalid_code_point_raises_like_stock(self):
        import numpy as np
        bad = np.array([0x110000], dtype=np.uint32).view("U1")
        with self.assertRaises(SystemError) as e1:
            np.strings.upper(bad)
        with knownwrong.enabled(PID):
            with self.assertRaises(SystemError) as e2:
                np.strings.upper(bad)
            # hardened core: stock raised inside the replacement, the core re-ran stock, same type -> propagated
            st = core.active()[PID]
        self.assertEqual(str(e1.exception), str(e2.exception))
        self.assertEqual(st, {"replaced": 0, "fallback": 0, "replacement_raised_like_stock": 1})

    def test_certificate_runs_the_enabled_wrapper(self):
        """The certificate's replaced calls go through core.enabled (the real wrapper and its counters), and it runs
        the inputs the third hostile check reported: a 3-element array where stock cuts and natural-width text with
        one long non-ASCII element (the untrimmed lookup)."""
        from unittest import mock
        from knownwrong.patches import numpy_strings_case as P
        with mock.patch.object(core, "enable", wraps=core.enable) as en:
            cr = core.get(PID).certificate(n_cases=40, n_big=20)
        self.assertTrue(cr.ok, cr.detail)
        self.assertIn(mock.call(PID, certify=False), en.call_args_list)
        self.assertIn("through the enabled wrapper", cr.detail)
        self.assertIn("hostile checks reported", cr.detail)
        self.assertNotIn(PID, core.active())                      # the certificate switched it off again
        names = set(P._checked_cases())
        self.assertIn("3 elements, stock cuts", names)
        self.assertIn("Cyrillic + one 64-letter word, natural width", names)
        with knownwrong.enabled(PID):                            # installed: the certificate refuses to nest
            self.assertFalse(core.get(PID).certificate(n_cases=1, n_big=1).ok)

    def test_one_long_non_ascii_element_takes_the_untrimmed_lookup(self):
        """The limits say the padding skip applies only when no element's last column holds a code point >= U+00DF.
        One long Cyrillic word at natural width: every column is looked up, and the result is still stock's own."""
        import numpy as np
        from knownwrong.patches import numpy_strings_case as P
        gmin, _ = P._lookup()
        words = ["привет", "мир", "ёлка"] * 2000 + ["ж" * 40]
        a = np.array(words)
        self.assertEqual(P._scan_columns(a.view(np.uint32).reshape(a.size, 40), gmin), (0, 40))
        b = np.array(words[:-1] + ["ж" * 39 + "."])                # long element ends in ASCII: trimmed
        self.assertEqual(P._scan_columns(b.view(np.uint32).reshape(b.size, 40), gmin), (0, 39))
        s = np.strings.upper(a)
        with knownwrong.enabled(PID):
            r = np.strings.upper(a)
        self.assertTrue(_same(s, r))

    def test_bench_covers_tiny_ordinary_large_and_fallback(self):
        """Cost is measured by knownwrong bench, not written in the text: the workloads must include a tiny call inside
        the guard, an ordinary one, a large one, the untrimmed natural-width case and calls that fall back."""
        import numpy as np
        from knownwrong.patches.numpy_strings_case import guard
        wl = core.get(PID).bench()
        self.assertTrue(all(len(w) == 3 and isinstance(w[0], str) and isinstance(w[2], dict) for w in wl))
        inside = [(n, a) for n, a, _ in wl if not n.startswith("falls back:")]
        back = [(n, a) for n, a, _ in wl if n.startswith("falls back:")]
        self.assertTrue(back)
        for n, a in inside:
            self.assertEqual(guard(*a), (True, ""), n)
        for n, a in back:
            self.assertFalse(guard(*a)[0], n)
        sizes = [a[0].size for _, a in inside]
        self.assertLessEqual(min(sizes), 3)
        self.assertTrue(any(100 <= s <= 10_000 for s in sizes))
        self.assertGreaterEqual(max(sizes), 100_000)
        self.assertTrue(any("one 64-letter word" in n for n, _ in inside))
        tiny = min(inside, key=lambda x: x[1][0].size)[1]
        stock = np.strings.upper(tiny[0])
        with knownwrong.enabled(PID):
            self.assertNotEqual(np.strings.upper(tiny[0]).tolist(), stock.tolist())   # stock cuts the tiny one

    def test_text_carries_no_cost_figures_or_history(self):
        """Text rule: no ratio, no time figure, no history in the claim, limits, notes or docstrings."""
        import re
        import inspect
        from knownwrong.patches import numpy_strings_case as P
        p = core.get(PID)
        texts = {"claim": p.claim, "limits": p.limits, "notes": p.notes, "module": P.__doc__ or ""}
        for name, obj in vars(P).items():
            if inspect.isfunction(obj) and obj.__module__ == P.__name__ and obj.__doc__:
                texts[name] = obj.__doc__
        cost = re.compile(r"(?<![A-Za-z0-9+])x\s?\d|\d\s*(us|µs|ms|ns|s|sec|seconds?)\b|\d\s*(times|×)|\babout \d|"
                          r"\d\s*%|faster|per 100k", re.I)
        history = re.compile(r"\bround \d|fix round|hostile check's|left to the core|\b\d+ Dec\b|measured", re.I)
        for k, t in texts.items():
            self.assertIsNone(cost.search(t), (k, cost.search(t)))
            self.assertIsNone(history.search(t), (k, history.search(t)))
        self.assertIsInstance(p.verify_quote, str)      # filled from the hostile check at the merge
        self.assertIn("knownwrong bench", p.limits)

    def test_guard_tests_types_by_identity(self):
        """Point d: the guard decides from exact types through core.exact_type, first, and a method name of a str
        subclass (its own __hash__/__eq__) goes to stock without its code being run."""
        from unittest import mock
        import numpy as np
        from knownwrong.patches.numpy_strings_case import guard
        a = np.array(["ß"])
        with mock.patch.object(core, "exact_type", wraps=core.exact_type) as spy:
            self.assertEqual(guard(a, a.dtype, "upper"), (True, ""))
        seen = [(c.args[0] is x, c.args[1:]) for c, x in zip(spy.call_args_list, ("upper", a, a.dtype))]
        self.assertEqual(seen, [(True, (str,)), (True, (np.ndarray,)), (True, (np.dtypes.StrDType,))])
        ran = []

        class Name(str):
            def __hash__(self):
                ran.append("hash")
                return str.__hash__(self)

            def __eq__(self, other):
                ran.append("eq")
                return str.__eq__(self, other)
        self.assertFalse(guard(a, a.dtype, Name("upper"))[0])
        self.assertEqual(ran, [])

    def test_limits_name_the_greek_growing_letters_exactly(self):
        """The limits and the module docstring describe the Greek members of the growing set by rules that select
        exactly the Greek letters in GROW_RANGES (checked against every Greek letter's Unicode name)."""
        import re
        import unicodedata
        from knownwrong.patches import numpy_strings_case as P
        rules = (
            lambda n: "YPOGEGRAMMENI" in n or "PROSGEGRAMMENI" in n,
            lambda n: re.fullmatch(r"GREEK SMALL LETTER (ALPHA|ETA|IOTA|UPSILON|OMEGA) WITH PERISPOMENI", n),
            lambda n: re.fullmatch(r"GREEK SMALL LETTER (IOTA|UPSILON) WITH DIALYTIKA AND (TONOS|OXIA|VARIA|"
                                   r"PERISPOMENI)", n),
            lambda n: n.startswith("GREEK SMALL LETTER UPSILON WITH PSILI"),
            lambda n: n == "GREEK SMALL LETTER RHO WITH PSILI",
        )
        described = set()
        for cp in range(0x110000):
            n = unicodedata.name(chr(cp), "")
            if n.startswith("GREEK ") and " LETTER " in n and any(r(n) for r in rules):
                described.add(cp)
        greek_in_table = {cp for cp in P.table_grow_set() if unicodedata.name(chr(cp)).startswith("GREEK ")}
        self.assertEqual(described, greek_in_table)
        phrases = ("ypogegrammeni or prosgegrammeni (iota subscript or adscript)",
                   "small alpha, eta, iota, upsilon and omega with perispomeni alone",
                   "small iota and upsilon with dialytika and an accent, ΐ and ΰ included",
                   "small upsilon with psili, alone or with an accent", "small rho with psili")
        flat_doc = " ".join(P.__doc__.split())
        for text in (core.get(PID).limits, flat_doc):
            for ph in phrases:
                self.assertIn(ph, text)
            self.assertNotIn("breathing", text)
            self.assertNotIn("Greek with iota subscript", text)

    def test_exact_restore_after_disable(self):
        import numpy as np
        import numpy._core.strings as ns
        import numpy._core.multiarray as ma
        before = ns.__dict__["_vec_string"]
        self.assertIs(before, ma._vec_string)
        knownwrong.enable(PID)
        self.assertIsNot(ns._vec_string, before)
        self.assertEqual(getattr(ns._vec_string, "__forge_layer__", None), PID)
        self.assertIs(ma._vec_string, before)                     # the compiled function's own name is untouched
        knownwrong.disable(PID)
        self.assertIs(ns.__dict__["_vec_string"], before)
        self.assertEqual(np.strings.upper(np.array(["ß"])).tolist(), ["S"])   # stock behaviour is back
        self.assertNotIn(PID, core.active())


if __name__ == "__main__":
    unittest.main()
