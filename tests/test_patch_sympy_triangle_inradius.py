"""Certificates of sympy-triangle-inradius (target Triangle.inradius, also fixes incircle) and sympy-triangle-exradii
(target Triangle.exradii): enabled fix, identity with stock, guard fall-backs, every read path, restore."""
import os
import random
import tempfile
import unittest

import _path  # noqa: F401
import knownwrong
from knownwrong import core

PID = "sympy-triangle-inradius"
PEX = "sympy-triangle-exradii"


def outcome(f):
    try:
        return ("value", repr(f()))
    except Exception as e:                                    # noqa: BLE001 - compare type and message
        return (type(e).__name__, str(e))


class TestSympyTriangleInradius(unittest.TestCase):
    def tearDown(self):
        core.disable()

    def test_certificate(self):
        for pid in (PID, PEX):
            cr = core.get(pid).certificate()
            self.assertTrue(cr.ok, cr.detail)

    def test_check_accepts_installed_sympy(self):
        for pid in (PID, PEX):
            ok, msg, facts = core.check(pid, run_certificate=False)
            self.assertTrue(ok, msg)
            self.assertEqual(facts["target_kind"], "property")

    def test_both_patches_registered(self):
        ps = core.patches()
        self.assertIn(PID, ps)
        self.assertIn(PEX, ps)
        self.assertEqual(ps[PID].qualname, "Triangle.inradius")
        self.assertEqual(ps[PEX].qualname, "Triangle.exradii")
        reg = os.path.join(core.layer_root(), "knownwrong", "patches", "sympy_triangle_exradii.py")
        with open(reg, encoding="utf-8") as f:
            self.assertEqual(len(f.read().strip().splitlines()), 1)

    def test_enabled_call_is_right_where_stock_is_wrong(self):
        from sympy import Circle, Point, Rational, Triangle, pi
        t = Triangle((0, 0), (0, 3), (4, 0))                 # clockwise
        self.assertEqual(t.inradius, -1)                      # stock
        self.assertEqual(t.incircle.area, -pi)
        self.assertEqual(sorted(t.exradii.values()), [-6, -3, -2])
        with knownwrong.enabled(PID, PEX):
            self.assertEqual(t.inradius, 1)
            self.assertEqual(t.incircle, Circle(Point(1, 1), 1))     # via stock incircle's own inradius read
            self.assertEqual(t.incircle.area, pi)
            ex = t.exradii
            self.assertEqual(list(ex), list(t.sides))          # same keys, same order as stock
            self.assertEqual([ex[s] for s in t.sides], [2, 6, 3])
            # a float / fraction triangle: Point turns floats into Rationals, so it is in the domain
            u = Triangle(Point(0.5, 0), Point(0, Rational(3, 2)), Point(0, 0))   # clockwise, legs 1/2, 3/2
            self.assertTrue(u.inradius.is_positive)
            st = core.active()
        self.assertEqual(st[PID], {"replaced": 4, "fallback": 0})   # t.inradius, 2 incircle reads, u.inradius
        self.assertEqual(st[PEX], {"replaced": 1, "fallback": 0})
        self.assertEqual(t.inradius, -1)                      # stock again after disable
        self.assertEqual(t.incircle.area, -pi)

    def test_incircle_needs_only_the_inradius_patch(self):
        from sympy import Triangle, pi
        t = Triangle((0, 0), (0, 3), (4, 0))
        with knownwrong.enabled(PID):
            self.assertEqual(t.incircle.area, pi)
            self.assertEqual(sorted(t.exradii.values()), [-6, -3, -2])   # exradii is the other patch: stock here
        with knownwrong.enabled(PEX):
            self.assertEqual(t.incircle.area, -pi)
            self.assertEqual(sorted(t.exradii.values()), [2, 3, 6])

    def test_identity_with_stock_on_counter_clockwise_sample(self):
        from sympy import Point, Triangle
        from knownwrong.patches.sympy_triangle_inradius import _cross, _same
        from fractions import Fraction
        rng = random.Random(7)
        tris = []
        while len(tris) < 40:
            c = [rng.randint(-30, 30) for _ in range(6)]
            if _cross([Fraction(v) for v in c]) > 0:
                tris.append(Triangle(Point(c[0], c[1]), Point(c[2], c[3]), Point(c[4], c[5])))
        names = ("inradius", "incircle", "exradii")
        stock = [[getattr(t, n) for n in names] for t in tris]
        with knownwrong.enabled(PID, PEX):
            new = [[getattr(t, n) for n in names] for t in tris]
        for s_row, n_row in zip(stock, new):
            for s, n in zip(s_row, n_row):
                self.assertTrue(_same(s, n), (s, n))

    def test_guard_falls_back(self):
        from sympy import Point, Symbol, Triangle, sqrt
        from sympy.geometry.polygon import Triangle as T
        from knownwrong.patches.sympy_triangle_inradius import guard

        class MyTriangle(T):
            pass

        a, b = Symbol("a", positive=True), Symbol("b", positive=True)
        sym = Triangle(Point(0, 0), Point(0, a), Point(b, 0))           # symbolic, clockwise
        irr = Triangle(Point(0, 0), Point(0, sqrt(2)), Point(3, 0))     # irrational coordinate, clockwise
        sub = MyTriangle(Point(0, 0), Point(0, 3), Point(4, 0))
        plain = Triangle((0, 0), (0, 3), (4, 0))
        self.assertFalse(guard(sym)[0])
        self.assertFalse(guard(irr)[0])
        self.assertFalse(guard(sub)[0])
        self.assertFalse(guard(plain, 1)[0])
        self.assertFalse(guard(self=plain)[0])
        self.assertTrue(guard(plain)[0])
        names = ("inradius", "incircle", "exradii")
        before = [getattr(x, n) for x in (sym, irr, sub) for n in names] + [plain.area, plain.sides, plain.vertices]
        with knownwrong.enabled(PID, PEX):
            after = [getattr(x, n) for x in (sym, irr, sub) for n in names] + [plain.area, plain.sides,
                                                                              plain.vertices]
            with self.assertRaises(AttributeError):
                plain.no_such_attribute                                 # same exception as stock
            st = core.active()
        self.assertEqual(before, after)                                 # stock answers, untouched
        self.assertEqual(st[PID]["replaced"], 0)
        self.assertEqual(st[PID]["fallback"], 6)                        # 3 inradius + 3 incircle->inradius reads
        self.assertEqual(st[PEX], {"replaced": 0, "fallback": 3})
        self.assertTrue(sym.inradius.is_negative)    # documented limit: symbolic clockwise stays stock (signed)

    def test_invalid_direct_calls_behave_as_stock(self):
        """Direct calls of the getter: shapes that do not bind give stock's own TypeError (same text), fget(self=t)
        binds and runs stock (guard refuses keywords); fget(t) is fixed."""
        from sympy.geometry.polygon import Triangle as T
        t = T((0, 0), (0, 3), (4, 0))                         # clockwise: the replacement would return 1

        def calls():
            fi, fe = T.inradius.fget, T.exradii.fget
            return [lambda: fi(t, 1), lambda: fi(), lambda: fi(t, name="x"), lambda: fe(t, t),
                    lambda: fe(), lambda: fi(self=t), lambda: fe(self=t)]
        stock = [outcome(f) for f in calls()]
        self.assertTrue(all(s[0] == "TypeError" for s in stock[:5]), stock)
        with knownwrong.enabled(PID, PEX):
            new = [outcome(f) for f in calls()]
            self.assertEqual(T.inradius.fget(t), 1)           # the valid direct call is fixed
            self.assertEqual(sorted(T.exradii.fget(t).values()), [2, 3, 6])
            st = core.active()
        self.assertEqual(stock, new)                          # same exception type AND message / same stock value
        self.assertEqual(st[PID], {"replaced": 1, "fallback": 4, "unbound": 3})
        self.assertEqual(st[PEX], {"replaced": 1, "fallback": 3, "unbound": 2})

    def test_every_read_path_is_patched(self):
        """Every read path gives the fixed value, incircle included. An inradius or exradii getter taken from
        Triangle.__dict__ before enable() is stock; an incircle one reads the patched inradius."""
        from sympy.geometry.polygon import Triangle as T
        t = T((0, 0), (0, 3), (4, 0))

        class S(str):
            pass
        old = {n: T.__dict__[n].fget for n in ("inradius", "incircle", "exradii")}

        def reads(n):
            return [getattr(t, n), getattr(t, S(n)), T.__getattribute__(t, n), super(T, t).__getattribute__(n),
                    object.__getattribute__(t, n), getattr(T, n).fget(t), t.__getattribute__(n)]

        def value(n, v):
            return v if n == "inradius" else (v.radius if n == "incircle" else sorted(v.values()))
        with knownwrong.enabled(PID, PEX):
            for n, want in (("inradius", 1), ("incircle", 1), ("exradii", [2, 3, 6])):
                for k, v in enumerate(reads(n)):
                    self.assertEqual(value(n, v), want, (n, k))
            self.assertEqual(old["inradius"](t), -1)          # captured before enable: the stock getter
            self.assertEqual(sorted(old["exradii"](t).values()), [-6, -3, -2])
            self.assertEqual(old["incircle"](t).radius, 1)    # stock incircle reads the (patched) inradius

    def test_evaluate_false_goes_to_stock(self):
        """Inside evaluate(False) stock raises for every Triangle read; the guard refuses there, so stock runs and
        raises its own error."""
        from sympy import evaluate
        from sympy.geometry.polygon import Triangle as T
        from knownwrong.patches.sympy_triangle_inradius import guard
        t = T((0, 0), (0, 3), (4, 0))
        with evaluate(False):
            s = [outcome(lambda: t.inradius)[0], outcome(lambda: t.exradii)[0]]
            self.assertFalse(guard(t)[0])
        self.assertEqual(s, ["RecursionError", "RecursionError"])
        with knownwrong.enabled(PID, PEX):
            with evaluate(False):
                n = [outcome(lambda: t.inradius)[0], outcome(lambda: t.exradii)[0]]
            st = core.active()
        self.assertEqual(n, s)
        self.assertEqual(st[PID], {"replaced": 0, "fallback": 1})
        self.assertEqual(st[PEX], {"replaced": 0, "fallback": 1})

    def test_coordinates_of_a_rational_subclass_go_to_stock(self):
        """Coordinates whose type is not exactly one of sympy's own Rational classes go to stock: a user Rational
        subclass that warns and then raises gives stock's value or error and stock's warnings, once."""
        import warnings
        from sympy import Point, Rational, Triangle
        from sympy.core.cache import clear_cache
        from knownwrong.patches.sympy_triangle_inradius import guard
        state = {"raise": False}

        class WR(Rational):
            def __mul__(self, other):
                warnings.warn("WR mul", UserWarning)
                return Rational.__mul__(self, other)

            def __sub__(self, other):
                if state["raise"]:
                    raise ValueError("WR sub refused")
                return Rational.__sub__(self, other)

        t = Triangle(Point(WR(1, 3), WR(1, 3)), Point(WR(1, 3), WR(10, 3)), Point(WR(13, 3), WR(1, 3)))  # clockwise
        self.assertIn(WR, {type(c) for p in t.args for c in p.args})
        self.assertFalse(guard(t)[0])

        def read(name):
            clear_cache()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                out = outcome(lambda: getattr(t, name))
            return out, [(x.category, str(x.message)) for x in w]
        for mode in (False, True):
            state["raise"] = mode
            stock = [read(n) for n in ("inradius", "incircle", "exradii")]
            with knownwrong.enabled(PID, PEX):
                new = [read(n) for n in ("inradius", "incircle", "exradii")]
                st = core.active()
            self.assertEqual(stock, new, mode)                # same value or error, same warnings, same count
            self.assertEqual(st[PID]["replaced"], 0)
            self.assertEqual(st[PEX]["replaced"], 0)
        self.assertTrue(any(w for _, w in stock))             # the case does warn

    def test_bench_workloads(self):
        from knownwrong.patches.sympy_triangle_inradius import guard
        for pid in (PID, PEX):
            ws = core.get(pid).bench()
            self.assertGreaterEqual(len(ws), 4)
            for name, args, kwargs in ws:
                self.assertEqual(kwargs, {})
                self.assertEqual(guard(*args)[0], not name.startswith("falls back: "), name)
            self.assertTrue(any(n.startswith("falls back: ") for n, _, _ in ws))

    def test_guard_shape_and_never_raises(self):
        from unittest import mock
        from sympy.geometry.polygon import Triangle as T
        from knownwrong.patches import sympy_triangle_inradius as m
        t = T((0, 0), (0, 3), (4, 0))
        for args, kwargs in (((t,), {"name": "inradius"}), ((), {}), ((t, "inradius"), {}), ((), {"self": t}),
                             ((t,), {"x": 1}), ((object(),), {}), ((None,), {}), ((T,), {})):
            ok, why = m.guard(*args, **kwargs)
            self.assertFalse(ok, (args, kwargs))
        self.assertTrue(m.guard(t)[0])
        with mock.patch.object(m, "_coords", side_effect=RuntimeError("boom")):
            ok, why = m.guard(t)
        self.assertFalse(ok)
        self.assertTrue(why.startswith("guard error: "), why)

    def test_shadow_returns_stock_and_logs_only_property_reads(self):
        from knownwrong.shadow import shadow, summarize
        from sympy.geometry.polygon import Triangle as T
        t = T((0, 0), (0, 3), (4, 0))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([PID], led):
                self.assertEqual(t.inradius, -1)              # shadow never changes the answer
                t.vertices, t.area, t.sides                   # not hooked: no ledger lines
            s = summarize(led)
        finally:
            os.remove(led)
        self.assertEqual(s[PID]["calls"], 1)
        self.assertEqual(s[PID]["differences"], 1)

    def test_exact_restore_after_disable(self):
        from sympy.geometry.polygon import Polygon, Triangle
        props = {n: Triangle.__dict__[n] for n in ("inradius", "incircle", "exradii")}
        area = Polygon.__dict__["area"]
        knownwrong.enable(PID, PEX)
        self.assertEqual(Triangle.__dict__["inradius"].fget.__forge_layer__, PID)
        self.assertEqual(Triangle.__dict__["exradii"].fget.__forge_layer__, PEX)
        self.assertIs(Triangle.__dict__["incircle"], props["incircle"])
        self.assertNotIn("__getattribute__", Triangle.__dict__)
        core.disable(PID, PEX)
        for n, p in props.items():
            self.assertIs(Triangle.__dict__[n], p)
        self.assertIs(Polygon.__dict__["area"], area)
        self.assertIs(Triangle.__getattribute__, object.__getattribute__)
        self.assertEqual(core.active(), {})
        with self.assertRaises(ZeroDivisionError):
            with knownwrong.enabled(PID):
                1 / 0
        self.assertIs(Triangle.__dict__["inradius"], props["inradius"])


if __name__ == "__main__":
    unittest.main()
