"""Certificate of the sympy-partitions-bound patch, plus identity with stock, its guard fall-backs and exact restore."""
import os
import tempfile
import unittest

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "sympy-partitions-bound"


def _run(f, a, kw):
    """Items, or the exception the generator raises (type and message)."""
    try:
        return list(f(*a, **kw))
    except Exception as e:
        return ("raised", type(e).__name__, str(e))


class TestSympyPartitionsBound(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)

    def test_hashes_match_and_opt_in(self):
        p = core.get(PID)
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertTrue(ok, msg)
        self.assertTrue(p.opt_in)
        self.assertNotIn(PID, [k for k, q in core.patches().items() if not q.opt_in])   # enable-all leaves it out

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        from sympy.utilities import iterables as I
        from knownwrong.patches.sympy_partitions_bound import oracle
        self.assertEqual(list(I.partitions(3, m=1, k=2)), [{}])                 # stock
        self.assertEqual(list(I.partitions(3, m=1, k=2, size=True)), [(0, {})])
        with knownwrong.enabled(PID):
            self.assertEqual(list(I.partitions(3, m=1, k=2)), [])
            self.assertEqual(list(I.partitions(3, m=1, k=2, size=True)), [])
            self.assertEqual(list(I.partitions(6, 2, 2)), oracle(6, 2, 2))     # sympy's own test expects [{}]
            self.assertEqual(list(I.partitions(100, 3, 30)), [])
            g = I.partitions(3, 1, 2)
            self.assertEqual(type(g).__name__, "generator")
            self.assertEqual(g.__name__, "partitions")
            self.assertEqual(core.active()[PID], {"replaced": 5, "fallback": 0})

    def test_identity_with_stock_where_stock_is_right(self):
        import random
        from sympy.utilities import iterables as I
        stock = I.partitions
        rng = random.Random(7)
        cases = [(n, m, k, s) for n in range(0, 16) for m in (None, 1, 2, 3, n, n + 1)
                 for k in (None, 1, 2, 5, n) for s in (False, True)]
        cases += [(rng.randint(-2, 30), rng.choice([None, -1, 0, 1, 4, 9]), rng.choice([None, -1, 0, 1, 4, 9]),
                   rng.random() < 0.5) for _ in range(300)]
        internal = (list(I.ordered_partitions(7, 3)), list(I.kbins([1, 2, 3, 4], 2, ordered=1)))
        want = {}
        for c in cases:
            n, m, k, _ = c
            if m and k and m >= 1 and k >= 1 and n >= 1 and m * k < n:
                continue                                 # stock is wrong there
            want[c] = list(stock(*c))
        with knownwrong.enabled(PID):
            for c, w in want.items():
                got = list(I.partitions(*c))
                self.assertEqual(got, w, c)
                self.assertEqual([type(x) for x in got], [type(x) for x in w], c)
                if got:
                    ds = [x[1] if c[3] else x for x in got]
                    self.assertEqual(len({id(d) for d in ds}), len(ds))   # fresh dict per yield, like stock
            # keyword forms
            self.assertEqual(list(I.partitions(8, k=4, m=3)), [{4: 2}, {1: 1, 3: 1, 4: 1}, {2: 2, 4: 1}, {2: 1, 3: 2}])
            self.assertEqual(list(I.partitions(0)), [{}])                       # nT(0) == 1 convention kept
            self.assertEqual(list(I.partitions(1, 0)), [{}])                    # degenerate input: stock sentinel
            self.assertEqual(list(I.partitions(6, 2, 0)), [{}])
            # internal callers of partitions are unaffected
            self.assertEqual(len(internal[0]), 4)
            self.assertEqual((list(I.ordered_partitions(7, 3)), list(I.kbins([1, 2, 3, 4], 2, ordered=1))), internal)

    def test_guard_fallbacks(self):
        from sympy import S
        import numpy as np
        from sympy.utilities import iterables as I
        stock = I.partitions
        expected = {
            "sympy Integer": ((S(3),), {"m": 1, "k": 2}),
            "numpy int": ((np.int64(3),), {"m": 1, "k": 2}),
            "bool n (stock raises ValueError)": ((True,), {}),
            "float n (stock raises ValueError)": ((3.5,), {"m": 2}),
            "size not bool": ((3, 1, 2, 1), {}),
            "m numpy": ((3, np.int64(1), 2), {}),
            "k sympy Integer": ((7, 2, S(3)), {}),
        }
        expected = {label: (_run(stock, a, kw), a, kw) for label, (a, kw) in expected.items()}
        bad_calls = (((3, 1, 2, False, 9), {}), ((3,), {"bad": 1}), ((), {"m": 1}), ((3,), {"n": 3}))
        stock_errors = []
        for a, kw in bad_calls:                     # invalid calls: stock raises TypeError at call time
            with self.assertRaises(TypeError) as cm:
                stock(*a, **kw)
            stock_errors.append(str(cm.exception))
        p = core.get(PID)
        with knownwrong.enabled(PID):
            for label, (w, a, kw) in expected.items():
                ok, why = p.guard(*a, **kw)
                self.assertFalse(ok, label)
                self.assertTrue(why)
                self.assertEqual(_run(I.partitions, a, kw), w, label)
            for (a, kw), msg in zip(bad_calls, stock_errors):
                self.assertFalse(p.guard(*a, **kw)[0])
                with self.assertRaises(TypeError) as cm:
                    I.partitions(*a, **kw)
                self.assertEqual(str(cm.exception), msg)    # the very same error, raised by stock
            st = core.active()[PID]
        # hardened core: calls that do not bind go to stock before the guard and are also counted as unbound
        self.assertEqual(st, {"replaced": 0, "fallback": len(expected) + len(bad_calls), "unbound": len(bad_calls)})

    def test_fix1_degenerate_ints_go_to_stock(self):
        """Fix round (1): n < 0, m < 1, k < 1 are outside the proof, so the guard sends them to stock."""
        from sympy.utilities import iterables as I
        p = core.get(PID)
        degenerate = [((5, 0, 1), {}), ((1, 3, -1), {}), ((-2,), {}), ((5,), {"m": 0}), ((5,), {"k": 0}),
                      ((0, -1), {}), ((-1, 2, 2, True), {}), ((7,), {"m": -3, "k": 2, "size": True})]
        for a, kw in degenerate:
            ok, why = p.guard(*a, **kw)
            self.assertFalse(ok, (a, kw))
            self.assertTrue(why)
        for a, kw in [((5, 1, 1), {}), ((0,), {}), ((0, 1, 1), {}), ((6, 2, 2), {}), ((4,), {"m": 2})]:
            self.assertEqual(p.guard(*a, **kw), (True, ""), (a, kw))
        want = {(a, tuple(kw.items())): list(I.partitions(*a, **kw)) for a, kw in degenerate}
        with knownwrong.enabled(PID):
            for a, kw in degenerate:
                self.assertEqual(list(I.partitions(*a, **kw)), want[(a, tuple(kw.items()))], (a, kw))
            self.assertEqual(list(I.partitions(5, 1, 1)), [])
            self.assertEqual(core.active()[PID], {"replaced": 1, "fallback": len(degenerate)})

    def test_fix1_guard_never_raises(self):
        from unittest import mock
        from knownwrong.patches import sympy_partitions_bound as M

        def boom(*a):
            raise RuntimeError("boom")
        with mock.patch.object(core, "exact_type", boom):
            ok, why = M.guard(3, 1, 2)
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error: "), why)

    def test_round4_text_rule_no_cost_figures(self):
        """Round 4 text rule: no cost figure anywhere in the text (claim, limits, notes, docstrings); cost is measured
        by knownwrong bench. The two notes sentences the third check found too strong are corrected."""
        import inspect
        import re
        from knownwrong.patches import sympy_partitions_bound as M
        p = core.get(PID)
        texts = {"claim": p.claim, "limits": p.limits, "notes": p.notes, "module docstring": M.__doc__ or ""}
        for name in ("_stock", "guard", "replacement", "oracle", "equal", "certificate", "bench_workloads",
                     "_report"):
            texts[name + " docstring"] = inspect.getdoc(getattr(M, name)) or ""
        figure = re.compile(r"\d+(\.\d+)?\s*[x×](?![a-z0-9_])|\d\s*(us|µs|ms|microseconds?)\b|"
                            r"\btimes (slower|faster)\b|\bslower than stock by\b|\babout \d", re.I)
        history = re.compile(r"fix round|round \d|left to the core|hostile check|2026", re.I)
        for where, t in texts.items():
            self.assertIsNone(figure.search(t), (where, figure.search(t)))
            self.assertIsNone(history.search(t), (where, history.search(t)))
        self.assertIn("knownwrong bench", p.limits)
        self.assertIsInstance(p.verify_quote, str)      # filled from the hostile check at the merge
        self.assertIn("except RecursionError near the stack limit", p.notes)
        self.assertIn("up to three stock generators per call", p.notes)
        self.assertNotIn("runs stock twice", p.notes)

    def test_round4_bench_workloads_cover_the_call_forms(self):
        """bench covers a tiny, an ordinary and a large call in the guard, the bound case, and calls that fall back
        (named "falls back: ..."); each routes as its name says through the real enabled wrapper."""
        from sympy.utilities import iterables as I
        wl = core.get(PID).bench()
        names = [w[0] for w in wl]
        for word in ("tiny", "ordinary", "large", "bound case"):
            self.assertTrue(any(n.startswith(word) for n in names), (word, names))
        fb = [w for w in wl if w[0].startswith("falls back: ")]
        self.assertTrue(fb, names)
        self.assertTrue(any(w[2] for w in fb), "a keyword call that falls back")
        self.assertTrue(any(w[2] for w in wl if not w[0].startswith("falls back")), "a keyword call in the guard")
        with knownwrong.enabled(PID):
            for name, a, kw in wl:
                before = core.stats(PID)
                I.partitions(*a, **kw)
                after = core.stats(PID)
                if name.startswith("falls back: "):
                    self.assertEqual((after["fallback"] - before["fallback"], after["replaced"] - before["replaced"]),
                                     (1, 0), name)
                else:
                    self.assertEqual((after["fallback"] - before["fallback"], after["replaced"] - before["replaced"]),
                                     (0, 1), name)

    def test_round4_bench_report_counts_from_fresh_calls(self):
        """bench calls equal() before report(); equal() spends the enabled generator, so report() must not count it
        (the round-3 report printed 'enabled 0' for every ordinary workload)."""
        from sympy.utilities import iterables as I
        p = core.get(PID)
        stock = I.partitions
        with knownwrong.enabled(PID):
            wrapped = I.partitions
            for a, kw, n_stock, n_enabled in (((20, 5, 8), {}, len(list(stock(20, 5, 8))), len(list(stock(20, 5, 8)))),
                                             ((30,), {"m": 2, "k": 5}, 1, 0),
                                             ((5, 0, 1), {}, 1, 1)):
                so, no = stock(*a, **kw), wrapped(*a, **kw)
                self.assertEqual(p.equal(so, no, a, kw), n_stock == n_enabled)   # bound case: stock differs
                line = p.report(so, no, a, kw)
                self.assertIn(f"stock {n_stock}, enabled {n_enabled}", line)

    def test_round4_recursion_limit(self):
        """Notes: the replacement can raise RecursionError near the stack limit; the core then runs stock. Through
        the real enabled wrapper at every depth up to the limit: an ordinary call that returns gives stock's items
        (and the window where the core ran stock exists); the bound case never returns stock's {}."""
        from sympy.utilities import iterables as I
        from knownwrong.patches import sympy_partitions_bound as M
        stock = I.partitions
        with knownwrong.enabled(PID):
            for a, kw in (((20, 5, 8), {}), ((30, 2, 5), {}), ((30,), {"m": 2, "k": 5}), ((3, 1, 2, True), {})):
                bound = a[0] in (3, 30)
                want = [] if bound else list(stock(*a, **kw))
                levels = M._depth_probe(I.partitions, a, kw, PID)
                returned = [x for x in levels if x[0] == "ok"]
                self.assertTrue(returned)
                for _, g, delta in returned:
                    self.assertEqual(list(g), want, (a, kw, delta))
                failed = sum(d.get("replacement_failed", 0) for _, _, d in levels)
                if bound:
                    self.assertEqual(failed, 0, (a, kw))
                elif not kw:
                    self.assertGreater(failed, 0)       # the documented window: the core ran stock
        self.assertIn("RecursionError", core.get(PID).notes)

    def test_round4_shadow_stock_generators_per_call(self):
        """Notes: shadow mode creates up to three stock generators per call: the caller's (the shadow wrapper's own
        stock call), the replacement's and the fresh one equal() compares with; both of the last two go through
        core.stock_callable, which is counted here."""
        from unittest import mock
        from sympy.utilities import iterables as I
        from knownwrong.shadow import shadow
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        real = core.stock_callable
        seen = []

        def spy_sc(pid):
            seen.append(pid)
            return real(pid)
        counts = {}
        try:
            with shadow([PID], led):
                with mock.patch.object(core, "stock_callable", spy_sc):
                    for label, a in (("ordinary", (6, 3, 4)), ("bound", (3, 1, 2)), ("falls back", (5, 0, 1))):
                        del seen[:]
                        list(I.partitions(*a))
                        counts[label] = 1 + len(seen)
        finally:
            os.remove(led)
        self.assertEqual(counts, {"ordinary": 3, "bound": 2, "falls back": 1})

    def test_round4_notes_facts(self):
        """The two facts the notes state: a name imported before enable() keeps stock; isgeneratorfunction is False
        while enabled."""
        import inspect
        from sympy.utilities import iterables as I
        from sympy.utilities.iterables import partitions as early
        with knownwrong.enabled(PID):
            self.assertEqual(list(early(3, 1, 2)), [{}])
            self.assertEqual(list(I.partitions(3, 1, 2)), [])
            self.assertFalse(inspect.isgeneratorfunction(I.partitions))
        self.assertTrue(inspect.isgeneratorfunction(I.partitions))

    def test_round4_certificate_runs_through_the_enabled_wrapper(self):
        """The certificate routes its cases through the real enabled wrapper (core.enabled), and leaves the target
        and the core's events as they were."""
        from sympy.utilities import iterables as I
        stock = I.partitions
        seen = []
        real_enable = core.enable

        def spy_enable(*pids, **kw):
            seen.append((pids, kw))
            return real_enable(*pids, **kw)
        from unittest import mock
        ev = len(core.events(PID))
        with mock.patch.object(core, "enable", spy_enable):
            cr = core.get(PID).certificate()
        self.assertTrue(cr.ok, cr.detail)
        self.assertEqual(seen, [((PID,), {"certify": False})])
        self.assertIs(I.partitions, stock)
        self.assertNotIn(PID, core.active())
        self.assertEqual(len(core.events(PID)), ev)

    def test_round5_keyword_names_of_a_str_subclass_go_to_stock_unread(self):
        """Point d: a keyword name that is not exactly str goes to stock before the guard tests it with `in`, hashes
        it or looks it up: the guard's own code never runs the name's __eq__ / __hash__."""
        from sympy.utilities import iterables as I
        from knownwrong.patches import sympy_partitions_bound as M

        class WKey(str):
            runs = 0

            def __eq__(self, other):
                WKey.runs += 1
                return str.__eq__(self, other)

            def __hash__(self):
                WKey.runs += 1
                return str.__hash__(self)

        def noop(*a, **kw):
            return None
        for kw in ({WKey("m"): 5, WKey("k"): 8}, {"m": 1, WKey("k"): 2}, {WKey("size"): True},
                   {WKey("n"): 30, "m": 2, "k": 5}):
            a = () if any(str.__eq__(k, "n") for k in kw) else (20,)
            WKey.runs = 0
            noop(*a, **kw)
            entry = WKey.runs                                   # what passing **kw to any function costs
            WKey.runs = 0
            self.assertFalse(M.guard(*a, **kw)[0], kw)
            self.assertEqual(WKey.runs, entry, kw)              # the guard's own code runs none of the name's code
        kw = {WKey("m"): 2, WKey("k"): 5}
        want = list(I.partitions(30, **kw))                    # stock's [{}]
        with knownwrong.enabled(PID):
            before = core.stats(PID)
            got = list(I.partitions(30, **kw))
            after = core.stats(PID)
        self.assertEqual((got, want), ([{}], [{}]))
        self.assertEqual({c: after[c] - before[c] for c in after if after[c] != before[c]},
                         {"unbound": 1, "fallback": 1})

    def test_round5_guard_tests_types_by_identity(self):
        """Point d: values whose type has its own metaclass __eq__/__hash__/__instancecheck__, or int subclasses
        with their own comparison and __index__, go to stock without the guard running any of that code."""
        from knownwrong.patches import sympy_partitions_bound as M
        runs = []

        class Meta(type):
            def __eq__(cls, other):
                runs.append("meta eq")
                return type.__eq__(cls, other)

            def __hash__(cls):
                runs.append("meta hash")
                return type.__hash__(cls)

            def __instancecheck__(cls, inst):
                runs.append("instancecheck")
                return type.__instancecheck__(cls, inst)

        class Odd(metaclass=Meta):
            pass

        class LoudInt(int):
            def __lt__(self, o):
                runs.append("lt")
                return int.__lt__(self, o)

            def __index__(self):
                runs.append("index")
                return int(self)

            def __bool__(self):
                runs.append("bool")
                return True
        for a, kw in (((Odd(),), {}), ((LoudInt(3), 1, 2), {}), ((3, LoudInt(1), 2), {}), ((3,), {"k": LoudInt(2)}),
                      ((3, 1, 2, Odd()), {}), ((3,), {"m": 1, "k": 2, "size": LoudInt(1)})):
            del runs[:]
            self.assertFalse(M.guard(*a, **kw)[0], (a, kw))
            self.assertEqual(runs, [], (a, kw))

    def test_round5_text_size_and_sympy_test(self):
        """Limits: a non-bool size goes to stock and keeps {} (partitions(3, 1, 2, size=1) gives [(0, {})]); sympy's
        own test is quoted exactly and still passes with the patch on (its calls pass size=0/1, which go to stock).
        The guard docstring does not say that no code of the caller runs."""
        from sympy.utilities import iterables as I
        from knownwrong.patches import sympy_partitions_bound as M
        p = core.get(PID)
        self.assertIn("partitions(3, 1, 2, size=1)", p.limits)
        self.assertIn("list(partitions(6, 2, 2, size=i)) == ans[i]", p.limits)
        self.assertNotIn("list(partitions(6, 2, 2)) == [{}]", p.limits + (M.__doc__ or ""))
        self.assertNotIn("no code of the caller runs", (M.guard.__doc__ or "") + p.limits + p.notes)
        with knownwrong.enabled(PID):
            self.assertEqual(list(I.partitions(3, 1, 2, size=1)), [(0, {})])
            ans = [[{}], [(0, {})]]
            for i in range(2):                                 # sympy 1.14.0 test_iterables.py test_partitions
                self.assertEqual(list(I.partitions(0, size=i)), ans[i])
                self.assertEqual(list(I.partitions(1, 0, size=i)), ans[i])
                self.assertEqual(list(I.partitions(6, 2, 2, size=i)), ans[i])
                self.assertNotEqual(list(I.partitions(6, 2, None, size=i)), ans[i])
                self.assertNotEqual(list(I.partitions(6, None, 2, size=i)), ans[i])
                self.assertEqual(list(I.partitions(6, 2, 0, size=i)), ans[i])
            st = core.active()[PID]
            self.assertEqual(list(I.partitions(6, 2, 2, size=False)), [])     # a bool size is in the guard
        self.assertEqual(st, {"replaced": 0, "fallback": 13})

    def test_round3_core_pins_recorded(self):
        """Round 3: the recorded pins cover the core's target pins (source text AND code object) and match."""
        from sympy.utilities import iterables as I
        p = core.get(PID)
        kind, want = core.target_pins(I.partitions, p.module, "partitions")
        self.assertEqual(kind, "function")
        for k, h in want.items():
            self.assertEqual(p.pins["1.14.0"].get(k), h, k)
        self.assertIn("python function partitions (inspect.getsource)", p.pins["1.14.0"])   # own pin kept
        ok, msg, facts = core.check(p, run_certificate=False)
        self.assertTrue(ok, msg)
        self.assertEqual(facts["target_kind"], "function")

    def test_round3_replacement_uses_core_stock_callable(self):
        """Round 3 (core point c): while active, the replacement hands work to core.stock_callable(PID), never to a
        name lookup, so a spy put on top of the enabled wrapper is not called back."""
        from unittest import mock
        from sympy.utilities import iterables as I
        from knownwrong.patches import sympy_partitions_bound as M
        stock = I.partitions
        with knownwrong.enabled(PID):
            self.assertIs(core.stock_callable(PID), stock)
            seen = []
            real = core.stock_callable

            def spy_sc(pid):
                seen.append(pid)
                return real(pid)
            with mock.patch.object(core, "stock_callable", spy_sc):
                self.assertEqual(list(M.replacement(4, 2, 3)), list(stock(4, 2, 3)))
            self.assertEqual(seen, [PID])
            wrapper = I.partitions
            spy_calls = []

            def spy(*a, **kw):                      # e.g. a mock spy or tracer put on top after enable()
                spy_calls.append(a)
                return wrapper(*a, **kw)
            I.partitions = spy
            try:
                self.assertEqual(list(I.partitions(6, 2, 3)), list(stock(6, 2, 3)))
                self.assertEqual(list(I.partitions(7, 2, 3)), [])
            finally:
                I.partitions = wrapper
            self.assertEqual(len(spy_calls), 2)     # the spy saw only the caller's calls, no call-backs
            self.assertEqual(core.active()[PID], {"replaced": 2, "fallback": 0})

    def test_round3_wraps_impostor_refused_by_core(self):
        """Round 3: the functools.wraps impostor that the hostile checks saw ACCEPTED is now refused by the core."""
        import functools
        from sympy.utilities import iterables as I
        stock = I.partitions
        impostor = functools.wraps(stock)(lambda n, m=None, k=None, size=False:
                                          stock(26 if n == 25 else n, m, k, size))
        self.assertEqual(core.sha256_source(impostor), core.sha256_source(stock))   # the source pin alone is fooled
        I.partitions = impostor
        try:
            ok, msg, _ = core.check(core.get(PID), run_certificate=False)
            self.assertFalse(ok)
            self.assertIn("__wrapped__", msg)
            with self.assertRaises(core.PatchRefused):
                knownwrong.enable(PID)
            self.assertIs(I.partitions, impostor)
        finally:
            I.partitions = stock
        self.assertTrue(core.check(core.get(PID), run_certificate=False)[0])

    def test_exact_restore(self):
        from sympy.utilities import iterables as I
        stock = I.partitions
        with knownwrong.enabled(PID):
            self.assertIsNot(I.partitions, stock)
            self.assertIs(I.partitions.__forge_stock__, stock)
        self.assertIs(I.partitions, stock)
        self.assertIs(I.__dict__["partitions"], stock)
        self.assertEqual(list(I.partitions(3, m=1, k=2)), [{}])       # stock behaviour is back

    def test_shadow_never_consumes_the_callers_generator(self):
        from sympy.utilities import iterables as I
        from knownwrong.shadow import shadow, summarize
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                a = list(I.partitions(6, m=3, k=4))
                b = list(I.partitions(3, m=1, k=2))
            s = summarize(led)[PID]
        finally:
            os.remove(led)
        self.assertEqual(a, list(I.partitions(6, m=3, k=4)))
        self.assertEqual(b, [{}])                       # shadow always hands back the stock answer
        self.assertEqual((s["calls"], s["compared"], s["differences"]), (2, 2, 1))


if __name__ == "__main__":
    unittest.main()
