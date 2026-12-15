"""Patch: sympy.geometry.Triangle.inradius, incircle and exradii are negative for clockwise vertices.

Kind WRONG_ANSWER_FIXED. Triangle((0,0),(0,3),(4,0)) has inradius -1 (right: 1), an incircle of radius -1 with
area -pi, and exradii -2, -6, -3 (right: 2, 6, 3).

Cause (stock source of sympy 1.14.0, sympy/geometry/polygon.py). Polygon.area is the SIGNED shoelace area, negative
for clockwise vertices. Triangle.inradius returns simplify(2*self.area/self.perimeter) and
Triangle.exradii returns simplify(area/(s - a)) with that signed area. Triangle.incircle is
Circle(self.incenter, self.inradius), and Circle accepts a negative radius.

Two patches in this file, both on properties (the core wraps the getter inside a new property and puts the original
property object back on disable()):
  * PATCH, "sympy-triangle-inradius", target Triangle.inradius. incircle is fixed through stock incircle's own
    self.inradius read (source pinned below), which reaches the patched property.
  * PATCH_EXRADII, "sympy-triangle-exradii", target Triangle.exradii, registered by the one-line file
    sympy_triangle_exradii.py.

Guard (shared): only fget(self) with one positional argument and no keywords; type(self) is exactly Triangle; its
vertices are exactly Point2D; each of the six coordinates is of exactly one of sympy's own Rational types (Integer,
Rational, Zero, One, NegativeOne, Half), tested by identity (core.exact_type); non-zero area; evaluation on (outside
evaluate(False)). Everything else runs the stock getter.

Replacements: stock's own formula text with the unsigned area (the sign is decided exactly, in rational arithmetic).
For counter-clockwise vertices that is the very expression stock evaluates. They never hand work to stock and change
no argument.
"""
from __future__ import annotations

import functools
from fractions import Fraction
from math import isqrt

from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, exact_type, sha256_source, sha256_text

NAMES = ("inradius", "incircle", "exradii")
PID = "sympy-triangle-inradius"
PEX = "sympy-triangle-exradii"


def _sympy():
    from sympy.geometry import polygon as P
    return P


def _provider_text() -> str:
    P = _sympy()
    return ",".join(f"{c.__module__}.{c.__qualname__}" for c in P.Triangle.__mro__ if "__getattribute__" in c.__dict__)


def _stock_fget(name):
    """The getter of Triangle.<name> as installed now; when a knownwrong wrapper sits there, the stock getter it
    holds (used for pins and for the certificate's stock answers)."""
    f = _sympy().Triangle.__dict__[name].fget
    return getattr(f, "__forge_stock__", f)


def pin_values(stock) -> dict:
    """The patch's own pins (the core adds the target's: source text and code object of the target getter)."""
    P = _sympy()
    Pg = P.Polygon
    return {
        "attribute lookup of Triangle (classes in its MRO that define __getattribute__)": sha256_text(_provider_text()),
        "Triangle.inradius getter (inspect.getsource)": sha256_source(_stock_fget("inradius")),
        "Triangle.incircle getter (inspect.getsource)": sha256_source(_stock_fget("incircle")),
        "Triangle.exradii getter (inspect.getsource)": sha256_source(_stock_fget("exradii")),
        "Triangle.incenter getter (inspect.getsource)": sha256_source(_stock_fget("incenter")),
        "Polygon.area getter (inspect.getsource)": sha256_source(Pg.__dict__["area"].fget),
        "Polygon.perimeter getter (inspect.getsource)": sha256_source(Pg.__dict__["perimeter"].fget),
        "Polygon.sides getter (inspect.getsource)": sha256_source(Pg.__dict__["sides"].fget),
    }


# proven on sympy 1.14.0 (pure Python; CPython 3.13, Windows): the patch's own pins, shared by both patches
_OWN_PINS = {
    "attribute lookup of Triangle (classes in its MRO that define __getattribute__)":
        "f2b18fc1a27b690ed2833d204a41126cdcd005b9533bc3b3e81d77967970a047",
    "Triangle.inradius getter (inspect.getsource)": "485f26ae4d15e9bb5225fb583b1fd39e871216050108ddf7af28d9b0bf4468e7",
    "Triangle.incircle getter (inspect.getsource)": "ce31de8dfd9be4b6474e7bdb95e17dc59457ae10befa88a2daca8252f4dc2e9a",
    "Triangle.exradii getter (inspect.getsource)": "d9d465f3cd05c295c843ed72b6bbbb7eb9ec1adc9cd648ab58633f711bd136ab",
    "Triangle.incenter getter (inspect.getsource)": "a4e598fea2535117481e05a412bfe7bb3ee6eadbdd42ab617a6120721af79432",
    "Polygon.area getter (inspect.getsource)": "42b4bede615e77e3fdd48f8e1c360a60d79869e0086ad87998e4f87d4bd9f8bb",
    "Polygon.perimeter getter (inspect.getsource)": "0fe4fe2bdddf8c831e186c3f639354d8b6b1ed9bffced876c579243f8cecbf17",
    "Polygon.sides getter (inspect.getsource)": "a84851d2adf83337bd392bdd54376c6c05e3af73a3140d65e9805b3ba9476063",
}
PINS = {"1.14.0": dict(_OWN_PINS)}
PINS_EXRADII = {"1.14.0": dict(_OWN_PINS)}

_T = None          # sympy objects, looked up once on the first guarded call
_POINT2D = None
_RATS = ()         # sympy's own Rational types whose instances exist (exact types)
_GP = None


def _load():
    global _T, _POINT2D, _RATS, _GP
    P = _sympy()
    from sympy.core import numbers as N
    from sympy.core.parameters import global_parameters
    from sympy.geometry.point import Point2D
    _POINT2D, _GP = Point2D, global_parameters
    _RATS = (N.Integer, N.Rational, N.Zero, N.One, N.NegativeOne, N.Half)
    _T = P.Triangle


_ga = object.__getattribute__


def _coords(self):
    """The six vertex coordinates as Fractions, or None when a vertex is not exactly a Point2D or a coordinate is
    not of exactly one of sympy's own Rational types (identity tests only; no Triangle property is read)."""
    vs = _ga(self, "_args")
    if type(vs) is not tuple or len(vs) != 3:
        return None
    out = []
    for v in vs:
        if type(v) is not _POINT2D:
            return None
        cs = _ga(v, "_args")
        if type(cs) is not tuple or len(cs) != 2:
            return None
        for c in cs:
            if not exact_type(c, *_RATS):
                return None
            p, q = _ga(c, "p"), _ga(c, "q")
            if type(p) is not int or type(q) is not int:
                return None
            out.append(Fraction(p, q))
    return out


def _cross(c) -> Fraction:
    x0, y0, x1, y1, x2, y2 = c
    return (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)


_SHAPE = "not exactly one positional argument (self) and no keywords: stock runs"
_EVAL = "inside sympy evaluate(False): stock runs (and raises there, as without the patch)"


def guard(*args, **kwargs):
    """Admit only fget(self) on an exact Triangle with six coordinates of sympy's own Rational types, non-zero area,
    evaluation on. Any other call goes to stock. Never raises."""
    try:
        if kwargs or len(args) != 1:
            return False, _SHAPE
        self = args[0]
        if _T is None:
            _load()
        if type(self) is not _T:
            return False, "not exactly sympy Triangle (subclasses and other types go to stock)"
        if not _GP.evaluate:
            return False, _EVAL
        c = _coords(self)
        if c is None:
            return False, ("a vertex is not exactly Point2D or a coordinate is not of exactly one of sympy's own "
                           "Rational types (symbolic, irrational, Float, unevaluated or a subclass): stock runs")
        if _cross(c) == 0:
            return False, "zero area (not a proper triangle)"
        return True, ""
    except Exception as e:  # noqa: BLE001 - a guard never raises; the call goes to stock
        return False, f"guard error: {type(e).__name__}: {e}"


def _unsigned_area(self):
    area = self.area
    return -area if area.is_negative else area


def replacement_inradius(self):
    """Stock's formula simplify(2 * self.area / self.perimeter) with the unsigned area."""
    P = _sympy()
    return P.simplify(2 * _unsigned_area(self) / self.perimeter)


def replacement_exradii(self):
    """Stock's exradii text, line for line, with the unsigned area."""
    P = _sympy()
    side = self.sides
    a = side[0].length
    b = side[1].length
    c = side[2].length
    s = (a + b + c) / 2
    area = _unsigned_area(self)
    exradii = {self.sides[0]: P.simplify(area / (s - a)),
               self.sides[1]: P.simplify(area / (s - b)),
               self.sides[2]: P.simplify(area / (s - c))}
    return exradii


def _same(a, b) -> bool:
    """Same value and same types (dicts: same keys in the same order)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(type(a[k]) is type(b[k]) and a[k] == b[k] for k in a)
    return a == b


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: identical value and types (on clockwise triangles stock is wrong, so they differ)."""
    return _same(stock_out, new_out)


# ------------------------------------------------------------------------------------------- oracle
def _qsqrt(q: Fraction) -> Fraction:
    n, d = q.numerator, q.denominator
    rn, rd = isqrt(n), isqrt(d)
    if rn * rn != n or rd * rd != d:
        raise ValueError("not a rational square")
    return Fraction(rn, rd)


def _d2(p, q) -> Fraction:
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2


def oracle(pts):
    """Exact answers for a triangle whose side lengths are rational, from Fractions alone (no sympy):
    inradius 2K/(a+b+c), incenter (a A + b B + c C)/(a+b+c) with a opposite A, exradius of a side of length L
    K/(s - L); K is the unsigned area |cross|/2."""
    A, B, C = pts
    K = abs((B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])) / 2
    la, lb, lc = _qsqrt(_d2(B, C)), _qsqrt(_d2(C, A)), _qsqrt(_d2(A, B))
    per = la + lb + lc
    r = 2 * K / per
    cen = ((la * A[0] + lb * B[0] + lc * C[0]) / per, (la * A[1] + lb * B[1] + lc * C[1]) / per)
    s = per / 2

    def exr(p, q):
        return K / (s - _qsqrt(_d2(p, q)))
    return r, cen, exr


def _frac_point(p):
    return (Fraction(int(p.x.p), int(p.x.q)), Fraction(int(p.y.p), int(p.y.q)))


def _matches_oracle(name, out, pts) -> bool:
    from sympy import Rational
    r, cen, exr = oracle(pts)
    R = Rational(r.numerator, r.denominator)
    if name == "inradius":
        return out == R
    if name == "incircle":
        P = _sympy()
        return (type(out) is P.Circle and out.radius == R and _frac_point(out.center) == cen)
    if not isinstance(out, dict) or len(out) != 3:
        return False
    for seg, v in out.items():       # each exradius must be the one of the side it is keyed to
        p, q = seg.points
        e = exr(_frac_point(p), _frac_point(q))
        if v != Rational(e.numerator, e.denominator):
            return False
    return True


def rational_distance_triangle(rng):
    """A random triangle with rational coordinates AND rational side lengths: two rational right triangles with a
    common height h, turned by a rational rotation, shifted, vertices in random order (about half clockwise)."""
    h = Fraction(rng.randint(1, 12), rng.randint(1, 4))

    def leg():
        t = Fraction(rng.randint(1, 9), rng.randint(1, 9))
        return h * (1 - t * t) / (2 * t)      # hypotenuse of (leg, h) is h (1 + t^2) / (2 t)
    x1 = leg()
    x2 = leg()
    while x2 == x1:
        x2 = leg()
    pts = [(x1, Fraction(0)), (x2, Fraction(0)), (Fraction(0), h)]
    u = Fraction(rng.randint(-6, 6), rng.randint(1, 5))
    cr, sr = (1 - u * u) / (1 + u * u), 2 * u / (1 + u * u)
    tx, ty = Fraction(rng.randint(-30, 30), rng.randint(1, 4)), Fraction(rng.randint(-30, 30), rng.randint(1, 4))
    pts = [(cr * x - sr * y + tx, sr * x + cr * y + ty) for x, y in pts]
    rng.shuffle(pts)
    return pts


def _sym_triangle(pts):
    from sympy import Point, Rational
    P = _sympy()
    return P.Triangle(*[Point(Rational(x.numerator, x.denominator), Rational(y.numerator, y.denominator))
                        for x, y in pts])


MINIMAL_EXAMPLE = [(0, 0), (0, 3), (4, 0)]


def _shape_cases(t):
    """Every call shape other than fget(self) must be refused by the guard, which must not raise. Returns the number
    of shapes, or a failure text."""
    calls = [((t,), {"x": 1}), ((), {"self": t}), ((t, "inradius"), {}), ((), {}), ((t, 1, 2), {}),
             ((t,), {"self": t}), ((object(),), {}), ((None,), {})]
    for a, k in calls:
        try:
            res = guard(*a, **k)
        except Exception as e:  # noqa: BLE001
            return f"guard raised {type(e).__name__} on args {len(a)}, keywords {sorted(k)}"
        if not (isinstance(res, tuple) and len(res) == 2) or res[0]:
            return f"guard admits an invalid call shape: args {len(a)}, keywords {sorted(k)}"
    return len(calls)


def certificate(pid=PID, names=NAMES, n_exact: int = 1200, n_general: int = 45, seed: int = 20261207) -> CertResult:
    """Through the real enabled wrapper (core.enabled(pid), no nested certificate), for the properties in `names`:
    (1) minimal example Triangle((0,0),(0,3),(4,0)): exact oracle (Fractions) says inradius 1, exradii 2, 6, 3;
    stock gives the negatives, the enabled read the oracle's values; the guard refuses every other call shape.
    (2) n_exact seeded random triangles with rational sides (exact oracle): enabled == oracle; stock == oracle exactly
    on the counter-clockwise ones and wrong on the clockwise ones; where stock == oracle the enabled read is identical
    to stock (value and types, dict key order).
    (3) n_general seeded integer-coordinate triangles (irrational sides): counter-clockwise -> identical to stock;
    clockwise -> identical to stock on the same triangle with two vertices swapped, positive.
    Every enabled read must go through the replacement (the patch's 'replaced' counter)."""
    import inspect
    import random
    from sympy import Point
    from .. import core
    P = _sympy()
    names = tuple(names)
    # stock answers come from the stock getters; stock incircle reads Triangle.inradius, so that must be stock too
    for n in {("inradius" if n == "incircle" else n) for n in names}:
        if getattr(P.Triangle.__dict__[n].fget, "__forge_layer__", None):
            return CertResult(False, f"Triangle.{n} is already replaced; run the certificate with that patch disabled")
    if "incircle" in names and "return Circle(self.incenter, self.inradius)" not in inspect.getsource(
            _stock_fget("incircle")):
        return CertResult(False, "stock incircle does not read self.inradius: the inradius patch would not fix it")
    _load()
    stock = {n: _stock_fget(n) for n in names}

    # build every case and its stock answers first (patch off), then read them all through the enabled wrapper
    rng = random.Random(seed)
    mini_pts = [(Fraction(x), Fraction(y)) for x, y in MINIMAL_EXAMPLE]
    mini = _sym_triangle(mini_pts)
    exact = []
    for k in range(n_exact):
        pts = rational_distance_triangle(rng)
        t = _sym_triangle(pts)
        name = names[k % len(names)]
        exact.append((pts, t, name, stock[name](t)))
    general = []
    for k in range(n_general):
        while True:
            c = [rng.randint(-25, 25) for _ in range(6)]
            if _cross([Fraction(v) for v in c]) != 0:
                break
        t = P.Triangle(Point(c[0], c[1]), Point(c[2], c[3]), Point(c[4], c[5]))
        name = names[k % len(names)]
        ccw = _cross([Fraction(v) for v in c]) > 0
        ref = stock[name](t if ccw else P.Triangle(Point(c[0], c[1]), Point(c[4], c[5]), Point(c[2], c[3])))
        general.append((t, name, ccw, stock[name](t), ref))
    mini_stock = {n: stock[n](mini) for n in names}
    s_in = _stock_fget("inradius")(mini)
    s_ex = sorted(_stock_fget("exradii")(mini).values())

    ok, why = guard(mini)
    if not ok:
        return CertResult(False, "minimal example is outside the guard: " + why)
    r = oracle(mini_pts)[0]
    exr_orc = sorted(oracle(mini_pts)[2](p, q) for p, q in
                     ((mini_pts[0], mini_pts[1]), (mini_pts[1], mini_pts[2]), (mini_pts[2], mini_pts[0])))
    if not (r == 1 and exr_orc == [2, 3, 6] and s_in == -1 and [int(v) for v in s_ex] == [-6, -3, -2]):
        return CertResult(False, f"minimal example not reproduced: oracle r={r} exradii={exr_orc}; "
                                 f"stock r={s_in} exradii={s_ex}")
    n_shape = _shape_cases(mini)
    if isinstance(n_shape, str):
        return CertResult(False, n_shape)

    with core.enabled(pid, certify=False):
        before = core.stats(pid)["replaced"]
        mini_new = {n: getattr(mini, n) for n in names}
        exact_new = [getattr(t, name) for _, t, name, _ in exact]
        general_new = [getattr(t, name) for t, name, _, _, _ in general]
        replaced = core.stats(pid)["replaced"] - before
    want = sum(1 for n in names) + len(exact) + len(general)
    if replaced != want:
        return CertResult(False, f"{replaced} of {want} enabled reads went through the replacement")

    for name in names:
        if _matches_oracle(name, mini_stock[name], mini_pts) or not _matches_oracle(name, mini_new[name], mini_pts):
            return CertResult(False, f"minimal example: {name} stock {mini_stock[name]}, enabled {mini_new[name]}, "
                                     f"oracle r={r}")
    if "incircle" in names and mini_new["incircle"].area != P.pi:
        return CertResult(False, "minimal example: incircle area not pi")

    bad_new = []
    stock_right = stock_wrong = stock_odd = differ = cw = 0
    for k, ((pts, t, name, so), no) in enumerate(zip(exact, exact_new)):
        if type(t) is not P.Triangle:
            bad_new.append(("not a Triangle", k))
            continue
        clockwise = _cross([v for p in pts for v in p]) < 0
        cw += clockwise
        if not _matches_oracle(name, no, pts):
            bad_new.append((name, k))
        if _matches_oracle(name, so, pts):
            stock_right += 1
            stock_odd += clockwise
            differ += not _same(so, no)
        else:
            stock_wrong += 1
            stock_odd += not clockwise
    if bad_new or differ or stock_odd or stock_wrong == 0:
        return CertResult(False, f"exact fuzz: enabled != oracle on {len(bad_new)} (first {bad_new[:1]}); "
                                 f"enabled != stock where stock is right on {differ}; stock right/wrong not "
                                 f"matching orientation on {stock_odd}")

    gen_bad = gen_same = gen_swapped = 0
    for (t, name, ccw, so, ref), no in zip(general, general_new):
        if ccw:
            gen_same += 1
            gen_bad += not _same(so, no)
            continue
        gen_swapped += 1
        if name == "inradius":
            gen_bad += not (_same(ref, no) and no.is_positive)
        elif name == "incircle":
            gen_bad += not (_same(ref, no) and no.radius.is_positive)
        else:   # same radii per side (the swapped triangle's sides run the other way)
            key = {frozenset(seg.points): v for seg, v in ref.items()}
            gen_bad += not (len(no) == 3 and all(type(v) is type(key[frozenset(seg.points)]) and
                                                 v == key[frozenset(seg.points)] and v.is_positive
                                                 for seg, v in no.items()))
    if gen_bad:
        return CertResult(False, f"integer triangles: {gen_bad}/{n_general} differ from stock (ccw) or from stock "
                                 f"on the swapped triangle (cw)")
    return CertResult(True, (
        f"{'/'.join(names)} through the enabled wrapper: minimal example: oracle inradius 1, exradii 2,6,3; stock -1 "
        f"and -2,-6,-3; enabled = oracle. Guard refuses {n_shape}/{n_shape} other call shapes. "
        f"Exact fuzz {n_exact} rational-side triangles ({cw} clockwise): enabled = oracle {n_exact}/{n_exact}; "
        f"stock = oracle on {stock_right} (all counter-clockwise), wrong on {stock_wrong} (all clockwise); "
        f"enabled identical to stock on all {stock_right}. Integer triangles {n_general}: identical to stock on "
        f"{gen_same} ccw, equal to stock on the swapped (ccw) triangle on {gen_swapped} cw"))


def _report(so, no, args, kwargs):
    if isinstance(so, dict):
        return f"stock {list(so.values())}, enabled {list(no.values())}"
    return f"stock {so}, enabled {no}"


def bench_workloads():
    """(name, args, kwargs) for bench.py; a property workload has the instance as its only argument."""
    from sympy import Point, Rational, Symbol
    P = _sympy()
    big, shift = Rational(10 ** 40 + 1, 7), Rational(10 ** 39, 3)
    a, b = Symbol("a", positive=True), Symbol("b", positive=True)
    return [
        ("tiny: clockwise 3-4-5 triangle", (P.Triangle((0, 0), (0, 3), (4, 0)),), {}),
        ("ordinary: clockwise integer triangle, irrational sides", (P.Triangle((0, 0), (2, 9), (7, -3)),), {}),
        ("large: clockwise 3-4-5 triangle with 40-digit fractions",
         (P.Triangle(*[Point(x * big + shift, y * big - shift) for x, y in MINIMAL_EXAMPLE]),), {}),
        ("falls back: symbolic triangle", (P.Triangle(Point(0, 0), Point(0, a), Point(b, 0)),), {}),
    ]


VERIFY_QUOTE = ""

# Target pins required by the core's identity rule (the target getter's source text AND its code object),
# recorded with core.target_pins() on CPython 3.13. The patch's own pins are above.
PINS["1.14.0"].update({   # sympy-triangle-inradius: sympy 1.14.0, target kind: property (Triangle.inradius)
    "target property fget source text (inspect.getsource)":
        "485f26ae4d15e9bb5225fb583b1fd39e871216050108ddf7af28d9b0bf4468e7",
    "target property fget code object, defaults, closure (cpython-313)":
        "a1f8e69e5b9e7dc5ee5998d5f28c01686d6d5a84fea471717a11bf9b8d4e497d",
})
PINS_EXRADII["1.14.0"].update({   # sympy-triangle-exradii: sympy 1.14.0, target kind: property (Triangle.exradii)
    "target property fget source text (inspect.getsource)":
        "d9d465f3cd05c295c843ed72b6bbbb7eb9ec1adc9cd648ab58633f711bd136ab",
    "target property fget code object, defaults, closure (cpython-313)":
        "d1c96f49d3656ba36ddfbbbb93f99546b4d6f22111713c7a4c663fac05ff8fe6",
})

_NOTES = ("Opt-in: knownwrong.enable('sympy-triangle-inradius') fixes inradius and incircle; "
          "'sympy-triangle-exradii' fixes exradii. Polygon.area stays signed. "
          "Cost on your machine: knownwrong bench <patch id>.")

_DOMAIN = ("Replaced only: a read of the property on an object whose type is exactly sympy's Triangle, whose "
           "vertices are exactly Point2D and whose six coordinates are each of exactly one of sympy's own Rational "
           "types (Integer, Rational, Zero, One, NegativeOne, Half; Point makes these from Python ints, floats and "
           "fractions), with non-zero area, outside evaluate(False). A direct call of the getter is replaced only as "
           "fget(t). Everything else runs stock: inputs that are not of exact plain types (subclasses of Triangle, "
           "Point or Rational), symbolic, irrational or Float coordinates, zero area, reads inside evaluate(False), "
           "and fget(self=t); for clockwise vertices stock stays negative there. ")
_COMMON_LIMITS = (
    "An inradius or exradii getter taken from Triangle.__dict__ before enable(), and values read before enable(), "
    "stay stock. "
    "Near Python's recursion limit the wrapper's extra frames can raise RecursionError where stock still returns.")

PATCH = Patch(
    id=PID,
    kind=WRONG_ANSWER_FIXED,
    module="sympy.geometry.polygon",
    qualname="Triangle.inradius",
    distribution="sympy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement_inradius,
    certificate=functools.partial(certificate, PID, ("inradius", "incircle")),
    equal=equal,
    claim=("sympy Triangle.inradius and Triangle.incircle are negative for clockwise vertices "
           "(Triangle((0,0),(0,3),(4,0)): inradius -1, incircle radius -1, area -pi). For a Triangle with six "
           "integer or fraction coordinates and non-zero area, the patch returns the exact positive inradius and "
           "incircle radius; for counter-clockwise vertices the result is identical to stock."),
    limits=(_DOMAIN + "incircle is fixed only through stock incircle's own self.inradius read (source pinned), so "
            "every incircle getter, also one taken before enable(), gets the fixed radius for such a triangle; with "
            "this patch off it is stock. " + _COMMON_LIMITS),
    cert_test="tests/test_patch_sympy_triangle_inradius.py",
    verify_quote="With sympy-triangle-inradius on, Triangle.inradius and incircle are fixed; sympy-triangle-exradii fixes exradii. For an exact sympy Triangle with six integer or fraction coordinates and non-zero area, both return the exact positive values, with exradii keyed and ordered as stock. Counter-clockwise results are identical to stock. Every other input, fget(self=t) and reads inside evaluate(False) run stock unchanged.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026, verdict HOLDS)",
    opt_in=True,
    notes=_NOTES,
    bench=bench_workloads,
    report=_report,
)

PATCH_EXRADII = Patch(
    id=PEX,
    kind=WRONG_ANSWER_FIXED,
    module="sympy.geometry.polygon",
    qualname="Triangle.exradii",
    distribution="sympy",
    pins=PINS_EXRADII,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement_exradii,
    certificate=functools.partial(certificate, PEX, ("exradii",)),
    equal=equal,
    claim=("sympy Triangle.exradii are negative for clockwise vertices (Triangle((0,0),(0,3),(4,0)): -2, -6, -3). "
           "For a Triangle with six integer or fraction coordinates and non-zero area, the patch returns the exact "
           "positive exradii (2, 6, 3), same keys in the same order; for counter-clockwise vertices the result is "
           "identical to stock."),
    limits=_DOMAIN + _COMMON_LIMITS,
    cert_test="tests/test_patch_sympy_triangle_inradius.py",
    opt_in=True,
    notes=_NOTES,
    bench=bench_workloads,
    report=_report,
    verify_quote="With sympy-triangle-inradius on, Triangle.inradius and incircle are fixed; sympy-triangle-exradii fixes exradii. For an exact sympy Triangle with six integer or fraction coordinates and non-zero area, both return the exact positive values, with exradii keyed and ordered as stock. Counter-clockwise results are identical to stock. Every other input, fget(self=t) and reads inside evaluate(False) run stock unchanged.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026, verdict HOLDS)",
)
