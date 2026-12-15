"""Patch: numpy.isclose (and numpy.allclose, numpy.testing.assert_allclose) merges neighbouring integers above 2**53.

Kind WRONG_ANSWER_FIXED. Cause, read in numpy 2.5.3 numpy/_core/numeric.py, isclose(): stock turns the reference
value y into an inexact array (``dt = multiarray.result_type(y, 1.)``, float64 for every integer dtype; a Python int
becomes ``float(y)``), so ``abs(x - y)`` is evaluated in float64, and ``x == y`` too unless a and b are
both Python ints. Integers above 2**53 in size, and
differences x - y above 2**53, are then rounded to the nearest float64, so distinct integers can compare as equal or
close (isclose(int64(2**62+1), int64(2**62), rtol=0, atol=0) is True).

What is right: the documentation defines isclose by ``absolute(a - b) <= (atol + rtol * absolute(b))`` for finite
values. |a - b| of two integers is an exact integer and is not open to doubt. The right-hand side is not: stock
evaluates it in float64 (from b rounded to float64), and the documentation does not say whether that rounding is
meant. So the replacement decides an element only when the exact integer |a - b| lies on the same side of BOTH the
exact threshold (atol + rtol*|b| in exact rational arithmetic of the values passed) and stock's own float64
threshold; where |a - b| lies between the two, it keeps stock's answer.

How: the replacement first calls stock (core.stock_callable) on the same arguments and then changes only the
elements that the exact test decides against stock's answer. |a - b| is computed exactly in uint64 (or with Python
ints when one operand is a negative signed and the other an unsigned value above 2**63-1) and compared exactly with
stock's threshold widened by a relative 2**-46 on each side (stock's threshold comes from at most five correctly
rounded operations on non-negative values, so the exact threshold lies within a relative 2**-50 of it); the elements
inside the margin are settled with fractions.Fraction.
When every value of both operands is within 2**52 in size, stock computes |a - b| and a == b exactly in float64, so
it gives the answer the replacement would give, and the guard sends the call to stock.

The guard tests the types of its arguments first, by identity (type(x) is T, as core.exact_type does), and only then
looks at values: a and b must each be a plain
numpy.ndarray of a signed or unsigned integer dtype, a numpy integer scalar, or a Python int in [-2**63, 2**64);
rtol and atol each a Python int below 2**64, a Python float or numpy.float64 that is 0 or in [2**-900, 2**200];
equal_nan a Python bool.
In that domain stock's arithmetic meets none of the conditions numpy reports (overflow, underflow, invalid operation,
division by zero) and stock gives no warning under any errstate, so calling it from the replacement shows the caller nothing extra, in
shadow mode included.
"""
from __future__ import annotations

import fractions
import time

from .. import core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source

PID = "numpy-isclose-int64"
MODULE = "numpy._core.numeric"
_NAMES = ("a", "b", "rtol", "atol", "equal_nan")
_DEFAULTS = {"rtol": 1e-5, "atol": 1e-8, "equal_nan": False}
_SMALL = 2 ** 52                   # every value within this size: stock computes |a - b| exactly
_TOL_MIN = 2.0 ** -900
_TOL_MAX = 2.0 ** 200
_TOL_INT_END = 2 ** 64             # a Python int tolerance must lie below this
_MARGIN = 2.0 ** -46               # relative width of the margin around stock's threshold settled with fractions


# ------------------------------------------------------------------------------------------------ pins
def pin_values(stock) -> dict:
    import numpy as np
    import numpy._core.numeric as N
    import numpy.testing._private.utils as U
    return {
        # the relevant-argument extractor of the dispatcher (the core cannot pin it inside the C object)
        "numpy._core.numeric._isclose_dispatcher (inspect.getsource)": sha256_source(N._isclose_dispatcher),
        # the callers this patch claims to reach: they look isclose up by name at call time
        "numpy.allclose _implementation (inspect.getsource)": sha256_source(np.allclose._implementation),
        "numpy.testing.assert_allclose (inspect.getsource)": sha256_source(U.assert_allclose),
    }


# proven on numpy 2.5.3 (CPython 3.13, win-amd64). The compiled ufuncs and casts that stock and the replacement
# both run are not pinned; the certificate exercises them on every machine.
PINS = {"2.5.3": {
    "numpy._core.numeric._isclose_dispatcher (inspect.getsource)":
        "856aef86365bc8adc60496faacfc5bb128edd5891b9e91d886efd4ac6ac0bc2e",
    "numpy.allclose _implementation (inspect.getsource)":
        "b465040f50ce22cd18f0fbbea2640bf0227a0420464ee87693d386a2dab373f3",
    "numpy.testing.assert_allclose (inspect.getsource)":
        "d1ddf39387906f1b4ee917967d1414be95554476f22ebaf9464df07c3cf0db36",
}}


# ------------------------------------------------------------------------------------------------ guard
# Every type test in the guard is by identity ("is" on type objects, as core.exact_type does), so these tests run no
# code of the caller and a subclass never passes for its base. numpy is looked up once, on the first call.
_np = None
_ND = None
_F64 = None
_INT_SCALARS = ()


def _load():
    global _np, _ND, _F64, _INT_SCALARS
    import numpy as np
    seen = []
    for t in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64, np.byte,
              np.ubyte, np.short, np.ushort, np.intc, np.uintc, np.int_, np.uint, np.long, np.ulong,
              np.longlong, np.ulonglong, np.intp, np.uintp):
        if not any(t is s for s in seen):
            seen.append(t)
    _INT_SCALARS = tuple(seen)
    _ND, _F64 = np.ndarray, np.float64
    _np = np
    return np


def _bind(args, kwargs):
    """Stock's signature (a, b, rtol=1e-5, atol=1e-8, equal_nan=False) bound by hand; None for anything else."""
    if len(args) > 5:
        return None
    v = dict(zip(_NAMES, args))
    for k in kwargs:                 # keyword names are plain str (the core sends any other call to stock)
        if k not in _NAMES or k in v:
            return None
        v[k] = kwargs[k]
    if "a" not in v or "b" not in v:
        return None
    for k, d in _DEFAULTS.items():
        v.setdefault(k, d)
    return v


_NOT_PLAIN = ("not a plain integer ndarray, numpy integer scalar or Python int (bool, float, list, tuple, "
              "subclasses and other types go to stock)")


def _operand(x):
    """(shape, scan, "") for an operand in the domain, else (None, "", why). scan is "big" for a scalar above 2**52
    in size, "array" for a 64-bit integer array whose values the guard still has to look at, else ""."""
    t = type(x)
    if t is _ND:
        dt = x.dtype
        k = dt.kind
        if k != "i" and k != "u":
            return None, "", "an array whose dtype is not a signed or unsigned integer dtype"
        if x.size == 0:
            return None, "", "an empty array (nothing to fix)"
        return x.shape, ("array" if dt.itemsize >= 8 else ""), ""
    if t is int:
        if not (-2 ** 63 <= x < 2 ** 64):
            return None, "", "a Python int outside [-2**63, 2**64)"
        return (), ("big" if (x > _SMALL or x < -_SMALL) else ""), ""
    for s in _INT_SCALARS:
        if t is s:
            v = int(x)
            return (), ("big" if (v > _SMALL or v < -_SMALL) else ""), ""
    return None, "", _NOT_PLAIN


def _has_big(x) -> bool:
    """Some value of the 64-bit integer array x is above 2**52 in size (two reductions, no temporary array)."""
    np = _np
    if int(np.maximum.reduce(x, axis=None)) > _SMALL:
        return True
    return x.dtype.kind == "i" and int(np.minimum.reduce(x, axis=None)) < -_SMALL


def _tolerance(t) -> bool:
    tt = type(t)
    if tt is not float and tt is not int and tt is not _F64:
        return False
    if tt is int and t >= _TOL_INT_END:         # stock raises TypeError on such an int (an object array)
        return False
    return t == 0 or (_TOL_MIN <= t <= _TOL_MAX)


def _guard(*args, **kwargs):
    if _np is None:
        _load()
    if kwargs or len(args) != 2:
        v = _bind(args, kwargs)
        if v is None:
            return False, "the call does not match isclose(a, b, rtol, atol, equal_nan)"
        a, b, rtol, atol, eq = v["a"], v["b"], v["rtol"], v["atol"], v["equal_nan"]
    else:
        a, b = args
        rtol, atol, eq = _DEFAULTS["rtol"], _DEFAULTS["atol"], _DEFAULTS["equal_nan"]
    sa, ka, why = _operand(a)
    if sa is None:
        return False, "a: " + why
    sb, kb, why = _operand(b)
    if sb is None:
        return False, "b: " + why
    if type(eq) is not bool:
        return False, "equal_nan is not a plain bool"
    if not (_tolerance(rtol) and _tolerance(atol)):
        return False, ("rtol or atol is not a Python int below 2**64, a Python float or numpy.float64 that is 0 or "
                       "in [2**-900, 2**200] (negative, non-finite, tiny, huge, array and other tolerances go to "
                       "stock)")
    if sa != sb:
        try:
            _np.broadcast_shapes(sa, sb)
        except ValueError:
            return False, "a and b do not broadcast (stock raises its own error)"
    if not (ka == "big" or kb == "big" or (ka == "array" and _has_big(a)) or (kb == "array" and _has_big(b))):
        return False, "every value is within 2**52 in size: stock computes |a - b| exactly there"
    return True, ""


def guard(*args, **kwargs):
    """Never raises: any error inside the checks sends the call to stock."""
    try:
        return _guard(*args, **kwargs)
    except Exception as e:
        return False, f"guard error: {type(e).__name__}"


# ------------------------------------------------------------------------------------------------ replacement
def _stock():
    """The stock isclose: the captured one while the patch is active (core.stock_callable), else the installed
    one (unwrapped if another forge wrapper sits in the slot)."""
    s = core.stock_callable(PID)
    if s is not None:
        return s
    import numpy._core.numeric as N
    return getattr(N.isclose, "__forge_stock__", N.isclose)


def _stock_threshold(b, rtol, atol):
    """atol + rtol * abs(y) exactly as stock computes it (same conversions, same operations, same operand types)."""
    import numpy as np
    from numpy._core import multiarray
    if type(b) is int:
        y = float(b)
    else:
        y = np.asanyarray(b)
        y = np.asanyarray(y, dtype=multiarray.result_type(y, 1.))
    return atol + rtol * abs(y)


def _absdiff(A, B):
    """|A - B| exactly, elementwise, for flat integer arrays of equal length: a uint64 array, or an object array of
    Python ints when one is a negative signed and the other an unsigned value above 2**63-1."""
    import numpy as np
    ka, kb = A.dtype.kind, B.dtype.kind
    if ka != kb:
        s, u = (A, B) if ka == "i" else (B, A)
        if int(s.min()) >= 0:
            s = s.astype(np.uint64)
        elif int(u.max()) <= 2 ** 63 - 1:
            u = u.astype(np.int64)
        else:
            return np.abs(A.astype(object) - B.astype(object))
        A, B = (s, u) if ka == "i" else (u, s)
        ka = kb = A.dtype.kind
    if ka == "i":
        a = A.astype(np.int64)
        b = B.astype(np.int64)
        ua, ub = a.view(np.uint64), b.view(np.uint64)
        return np.where(a >= b, ua - ub, ub - ua)       # exact: a - b lies in [0, 2**64) where a >= b
    a = A.astype(np.uint64)
    b = B.astype(np.uint64)
    return np.where(a >= b, a - b, b - a)


def _le(d, X):
    """d <= X exactly, elementwise, for d exact non-negative integers (uint64 or Python ints) and X float64 >= 0."""
    import numpy as np
    if d.dtype == object:
        return np.array([di <= xi for di, xi in zip(d.tolist(), X.tolist())], dtype=bool)
    big = X >= 2.0 ** 64
    fl = np.floor(np.where(big, 0.0, X)).astype(np.uint64)     # an integer below 2**64: exact in uint64
    return big | (d <= fl)


def _frac(t):
    return fractions.Fraction(float(t)) if type(t) is not int else fractions.Fraction(t)


def _decide(a, b, rtol, atol, shape):
    """(want_true, want_false) flat bool masks over the broadcast shape: the elements the exact test decides."""
    import numpy as np
    A = np.broadcast_to(np.asarray(a), shape).ravel()
    B = np.broadcast_to(np.asarray(b), shape).ravel()
    Ts = np.broadcast_to(np.asarray(_stock_threshold(b, rtol, atol), dtype=np.float64), shape).ravel()
    d = _absdiff(A, B)
    lo = Ts - Ts * _MARGIN          # the exact threshold lies within Ts * 2**-50 of Ts (at most 5 roundings)
    hi = Ts + Ts * _MARGIN
    want_true = _le(d, lo)
    want_false = ~_le(d, hi)
    rest = np.flatnonzero(~(want_true | want_false))
    if rest.size:
        FA, FR = _frac(atol), _frac(rtol)
        Al, Bl, Tl = A[rest].tolist(), B[rest].tolist(), Ts[rest].tolist()
        for j, i in enumerate(rest.tolist()):
            di = abs(Al[j] - Bl[j])
            te = FA + FR * abs(Bl[j])
            ts = fractions.Fraction(Tl[j])
            if di <= min(te, ts):
                want_true[i] = True
            elif di > max(te, ts):
                want_false[i] = True
    return want_true, want_false


def replacement(*args, **kwargs):
    import numpy as np
    v = _bind(args, kwargs)
    S = _stock()(*args, **kwargs)              # stock first: its result, its type, its errors
    a, b = v["a"], v["b"]
    with np.errstate(all="ignore"):
        shape = np.broadcast_shapes(np.shape(a), np.shape(b))
        want_true, want_false = _decide(a, b, v["rtol"], v["atol"], shape)
    if type(S) is np.bool_:
        if shape != () and want_true.size != 1:
            raise RuntimeError("stock returned a scalar for a non-scalar call")
        if want_true[0] and not S:
            return np.True_
        if want_false[0] and S:
            return np.False_
        return S
    if type(S) is not np.ndarray or S.dtype != np.bool_ or S.shape != shape:
        raise RuntimeError("stock's result is not a bool array of the broadcast shape")
    flip_t = want_true.reshape(shape) & ~S
    flip_f = want_false.reshape(shape) & S
    if flip_t.any():
        S[flip_t] = True
    if flip_f.any():
        S[flip_f] = False
    return S


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: same type, and for arrays the same dtype, shape and values. A difference marks a call where
    stock merged integers that differ (or the reverse)."""
    import numpy as np
    if type(stock_out) is not type(new_out):
        return False
    if type(stock_out) is np.ndarray:
        return (stock_out.dtype == new_out.dtype and stock_out.shape == new_out.shape
                and bool((stock_out == new_out).all()))
    return bool(stock_out == new_out)


# ------------------------------------------------------------------------------------------------ oracle
def oracle(a, b, rtol=1e-5, atol=1e-8):
    """Exact, element by element, independent of the replacement: (exact, band) as nested lists / scalars.
    exact: |a-b| <= atol + rtol*|b| in exact rational arithmetic of the values passed.
    band: True where |a-b| lies between that exact threshold and the float64 threshold computed with Python floats
    (float(atol) + float(rtol) * abs(float(b))), so the documentation does not decide the element."""
    import numpy as np
    A, B = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    FA, FR = fractions.Fraction(atol), fractions.Fraction(rtol)

    def one(x, y):
        d = abs(x - y)
        te = FA + FR * abs(y)
        ts = fractions.Fraction(float(atol) + float(rtol) * abs(float(y)))
        return d <= te, (min(te, ts) < d <= max(te, ts))

    al, bl = A.tolist(), B.tolist()
    if A.ndim == 0:
        return one(al, bl)
    fa, fb = A.ravel().tolist(), B.ravel().tolist()
    pairs = [one(x, y) for x, y in zip(fa, fb)]
    return (np.array([p[0] for p in pairs], dtype=bool).reshape(A.shape),
            np.array([p[1] for p in pairs], dtype=bool).reshape(A.shape))


MINIMAL_EXAMPLE = (2 ** 62 + 1, 2 ** 62)      # with rtol=0, atol=0


def _fuzz_case(rng, t):
    """One seeded call inside the guard: (a, b, kwargs). Integer arrays (int64, uint64, int32 next to int64, mixed
    signed/unsigned), numpy integer scalars and Python ints; values near 2**53 to 2**64; b = a + small offset or
    random; tolerances 0, the defaults, integer atol, small and moderate rtol."""
    import numpy as np
    n = int(rng.integers(1, 12))
    form = t % 6
    top = (2 ** 53, 2 ** 55, 2 ** 60, 2 ** 62, 2 ** 63 - 1)[int(rng.integers(0, 5))]
    base = rng.integers(-top, top, n, dtype=np.int64) if t % 3 else rng.integers(0, top, n, dtype=np.int64)
    off = rng.integers(-3, 4, n, dtype=np.int64) * (1 if t % 2 else int(rng.integers(1, 5000)))
    with np.errstate(all="ignore"):
        other = np.where(rng.random(n) < 0.7, base + off, rng.integers(-top, top, n, dtype=np.int64))
    tol = int(rng.integers(0, 6))
    kw = [dict(rtol=0, atol=0), {}, dict(rtol=0, atol=int(rng.integers(0, 10))),
          dict(rtol=float(rng.choice([1e-15, 1e-17, 3e-16])), atol=0.0),
          dict(rtol=1e-9, atol=float(rng.integers(0, 4000))), dict(rtol=0.0, atol=np.float64(2.0))][tol]
    if form == 0:
        a, b = base, other
    elif form == 1:                         # uint64 values above 2**63
        a = base.view(np.uint64) | np.uint64(2 ** 63)
        with np.errstate(all="ignore"):
            b = a + off.astype(np.uint64) if t % 2 else a
        b = np.where(rng.random(n) < 0.3, rng.integers(0, 2 ** 63, n, dtype=np.int64).view(np.uint64), b)
    elif form == 2:                         # scalars: Python ints, numpy int64 / uint64
        x, y = int(base[0]), int(other[0])
        a = x if t % 4 < 2 else np.int64(x)
        b = y if t % 4 in (0, 2) else np.int64(y)
    elif form == 3:                         # int32 next to int64 and broadcasting
        a = rng.integers(-2 ** 31, 2 ** 31, (n, 1), dtype=np.int64).astype(np.int32)
        b = other.reshape(1, n)
    elif form == 4:                         # mixed signed/unsigned, negatives next to values above 2**63
        a = base
        b = (other.view(np.uint64) | np.uint64(2 ** 63)) if t % 2 else np.abs(other).astype(np.uint64)
    else:                                   # byte-swapped and strided views
        a = base.astype(">i8")[::-1]
        b = other[::-1].copy()
    return a, b, kw


def _same(s, r) -> bool:
    import numpy as np
    if type(s) is not type(r):
        return False
    if type(s) is np.ndarray:
        return s.dtype == r.dtype and s.shape == r.shape and bool((s == r).all())
    return bool(s == r)


def certificate(n_fuzz: int = 2500, seed: int = 20261207) -> CertResult:
    """(1) the minimal example as Python ints, numpy int64 scalars and int64 arrays: stock True, oracle False,
    replacement False; Python int tolerances of 2**64 or more are outside the guard, 2**64-1 inside;
    isclose(4, 3, rtol=0.3333333333333333, atol=0), where stock (True) rounds the threshold and the exact test says
    False, goes to stock as a call with every value within 2**52, and lies in the band, where stock decides; (2) n_fuzz
    seeded calls inside the guard: every element of the replacement's answer equals
    the exact oracle where the oracle's band does not hold, and stock's answer where it does; type, dtype and shape
    equal stock's; (3) the whole answer is identical to stock's on every fuzz call where stock agrees with the
    oracle; stock is wrong on some fuzz calls."""
    import numpy as np
    t0 = time.perf_counter()
    stock = _stock()
    x, y = MINIMAL_EXAMPLE
    for a, b in ((x, y), (np.int64(x), np.int64(y)), (np.array([x, 3], dtype=np.int64), np.array([y, 3]))):
        kw = dict(rtol=0, atol=0)
        if not guard(a, b, **kw)[0]:
            return CertResult(False, f"minimal example {type(a).__name__} is outside the guard")
        s, r = stock(a, b, **kw), replacement(a, b, **kw)
        o, _ = oracle(a, b, rtol=0, atol=0)
        if not (bool(np.ravel(s)[0]) is True and not bool(np.ravel(o)[0]) and not bool(np.ravel(r)[0])):
            return CertResult(False, f"minimal example ({type(a).__name__}): stock {s}, replacement {r}, oracle {o}")
        if type(r) is not type(s):
            return CertResult(False, "minimal example: the replacement's type differs from stock's")
    # Python int tolerances of 2**64 or more: stock raises TypeError, so the guard must send them to stock
    for kw in (dict(rtol=0, atol=2 ** 64), dict(rtol=2 ** 64, atol=0), dict(rtol=0, atol=2 ** 100)):
        if guard(x, y, **kw)[0] or guard(np.array([x]), np.array([y]), **kw)[0]:
            return CertResult(False, f"an int tolerance of 2**64 or more is inside the guard: {kw}")
    if not guard(x, y, rtol=0, atol=2 ** 64 - 1)[0]:
        return CertResult(False, "the int tolerance 2**64-1 fell outside the guard")
    # check 2's case: within 2**52 stock computes |a - b| exactly but rounds the threshold; that element is in the band
    for a, b in ((4, 3), (np.array([4], dtype=np.int64), np.array([3], dtype=np.int64))):
        kw = dict(rtol=0.3333333333333333, atol=0)
        ok, why = guard(a, b, **kw)
        ex, band = oracle(a, b, **kw)
        if ok or not why.startswith("every value is within 2**52"):
            return CertResult(False, f"isclose(4, 3, rtol=1/3) ({type(a).__name__}) did not go to stock ({why})")
        if not (bool(np.ravel(stock(a, b, **kw))[0]) and not bool(np.ravel(ex)[0]) and bool(np.ravel(band)[0])):
            return CertResult(False, "isclose(4, 3, rtol=1/3): expected stock True, exact False, in the band")
    rng = np.random.default_rng(seed)
    c = dict(calls=0, elements=0, stock_wrong_calls=0, stock_wrong_elements=0, band_elements=0, identical=0)
    # calls whose |a-b| lies between the two thresholds (a Python int atol that float64 rounds), then the fuzz
    k = 2 ** 53 + 1
    band_calls = [(k, 0, dict(rtol=0, atol=k)), (np.array([k, k + 2, 2 ** 60]), np.array([0, 0, 2 ** 60 + k]),
                                                 dict(rtol=0, atol=k))]
    for t in range(-len(band_calls), n_fuzz):
        a, b, kw = band_calls[t] if t < 0 else _fuzz_case(rng, t)
        ok, why = guard(a, b, **kw)
        if not ok:
            if why.startswith("every value is within 2**52"):
                continue
            return CertResult(False, f"fuzz call {t} fell outside the guard ({why})")
        c["calls"] += 1
        s = stock(a, b, **kw)
        r = replacement(a, b, **kw)
        ex, band = oracle(a, b, rtol=kw.get("rtol", 1e-5), atol=kw.get("atol", 1e-8))
        if type(r) is not type(s) or np.shape(r) != np.shape(s):
            return CertResult(False, f"fuzz call {t}: type or shape differs from stock")
        rs, ss, es, bs = (np.asarray(z, dtype=bool) for z in (r, s, ex, band))
        want = np.where(bs, ss, es)
        if not (rs == want).all():
            return CertResult(False, f"fuzz call {t}: the replacement differs from the oracle")
        wrong = (ss != es) & ~bs
        c["elements"] += rs.size
        c["band_elements"] += int(bs.sum())
        if wrong.any():
            c["stock_wrong_calls"] += 1
            c["stock_wrong_elements"] += int(wrong.sum())
        else:
            if not _same(s, r):
                return CertResult(False, f"fuzz call {t}: not identical to stock where stock is right")
            c["identical"] += 1
    if c["calls"] < 2000 or c["stock_wrong_calls"] == 0 or c["identical"] == 0:
        return CertResult(False, f"the fuzz did not exercise both sides: {c}")
    return CertResult(True, f"minimal example isclose(2**62+1, 2**62, rtol=0, atol=0) as Python ints, int64 scalars "
                            f"and arrays: stock True, oracle False, replacement False; {c['calls']} seeded calls "
                            f"inside the guard ({c['elements']} elements): replacement == exact oracle on every "
                            f"element outside the rounding band and == stock on the {c['band_elements']} inside it; "
                            f"stock wrong on {c['stock_wrong_elements']} elements in {c['stock_wrong_calls']} calls; "
                            f"identical to stock (type, dtype, shape, values) on the other {c['identical']} calls "
                            f"({time.perf_counter() - t0:.1f} s)")


# ------------------------------------------------------------------------------------------------ bench
def bench_workloads():
    """(name, args, kwargs) for bench.py. The replaced workloads use answers stock gets right, so both agree."""
    import numpy as np
    rng = np.random.default_rng(5)
    out = [("tiny: two int64 scalars above 2**53, rtol=0, atol=0",
            (np.int64(2 ** 60 + 4096), np.int64(2 ** 60)), dict(rtol=0, atol=0))]
    a = rng.integers(2 ** 60, 2 ** 61, 1000, dtype=np.int64)
    out.append(("ordinary: 1000 int64 values near 2**60, default tolerances", (a, a + 10 ** 6), {}))
    A = rng.integers(-2 ** 62, 2 ** 62, 1_000_000, dtype=np.int64)
    out.append(("large: 1000000 int64 values up to 2**62, rtol=0, atol=0", (A, A.copy()), dict(rtol=0, atol=0)))
    s = rng.integers(-2 ** 40, 2 ** 40, 1000, dtype=np.int64)
    out.append(("falls back: 1000 int64 values within 2**52", (s, s + 1), {}))
    f = rng.standard_normal(1000)
    out.append(("falls back: 1000 float64 values", (f, f + 1e-9), {}))
    out.append(("falls back: lists of Python ints", (a[:100].tolist(), (a[:100] + 10 ** 6).tolist()), {}))
    return out


VERIFY_QUOTE = ""

# Target pins required by the core's identity rule (the target's source text AND its code object), recorded with
# core.target_pins() on CPython 3.13.
PINS["2.5.3"].update({   # numpy-isclose-int64: numpy 2.5.3, target kind: numpy dispatcher
    "target numpy dispatcher _implementation source text (inspect.getsource)":
        "8ff754327a8adcec72c463de6ed1d4d9f7093bb1df5579edd5b8bad724f4b257",
    "target numpy dispatcher _implementation code object, defaults, closure (cpython-313)":
        "b201c105c4bd06d61ab66fe456bcf06d96f37432d512a98659e2b4e572565946",
})

PATCH = Patch(
    id=PID,
    kind=WRONG_ANSWER_FIXED,
    module=MODULE,
    qualname="isclose",
    distribution="numpy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("numpy.isclose, numpy.allclose and numpy.testing.assert_allclose round integers above 2**53 in size, "
           "and differences above 2**53, to float64 before comparing, so distinct integers can count as equal (isclose(2**62+1, 2**62, rtol=0, "
           "atol=0) is True). When a and b are both plain integer arrays, numpy integer scalars or Python ints in "
           "[-2**63, 2**64), with rtol, atol and equal_nan as listed under Covered, and some value is above 2**52 "
           "in size, the enabled call compares the exact integer "
           "|a - b| with atol + rtol*|b|; where it lies between the exact threshold and stock's float64 threshold, "
           "stock's answer is kept."),
    limits=("Covered: a and b each a numpy.ndarray of exactly that type with a signed or unsigned integer dtype "
            "(any byte order, not empty), a numpy integer scalar or a Python int in [-2**63, 2**64), broadcastable; "
            "rtol and atol each a Python int below 2**64, a Python float or numpy.float64 that is 0 or in "
            "[2**-900, 2**200]; "
            "equal_nan a Python bool. Where the exact |a - b| lies between the exact threshold and stock's float64 "
            "threshold (stock computes the threshold in float64; the documentation does not say which is meant) the answer "
            "is stock's. Calls in which every value is within 2**52 in size go to stock, which computes |a - b| "
            "exactly there, so its answer differs from the exact test only between the two thresholds, where the "
            "answer is stock's anyway. Also "
            "to stock, where the fault is not fixed: lists and tuples of integers passed to numpy.isclose or "
            "numpy.allclose (numpy.testing.assert_allclose turns them into arrays first and is fixed, except a list or tuple mixing a value of 2**63 or more with smaller values, which numpy makes float64, so it stays unfixed), Python ints "
            "outside [-2**63, 2**64), an integer operand next to a float one, subclasses of ndarray or int (masked "
            "arrays, IntEnum members), and array, negative, non-finite, tiny or huge tolerances. Python int "
            "tolerances of 2**64 or more go to stock, which raises TypeError on them. Bool, float, complex and "
            "other dtypes and every other argument type go to stock too. "
            "numpy.ma.allclose and math.isclose are not touched. "
            "Names bound by 'from numpy import isclose' before enable() keep stock. Run knownwrong bench "
            "numpy-isclose-int64 to measure the cost on your machine, fallbacks included."),
    cert_test="tests/test_patch_numpy_isclose_int64.py",
    verify_quote="With the patch enabled, numpy.isclose, numpy.allclose and numpy.testing.assert_allclose decide plain integer arrays, numpy integer scalars and Python ints in [-2**63, 2**64) by the exact |a - b| when some value is above 2**52 in size and the tolerances are as listed under Covered. Between the exact and float64 thresholds, stock's answer stays. Every other call goes to stock.",
    verify_source="build record VERIFY3.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
    opt_in=False,
    aliases=(("numpy", "isclose"), ("numpy._core", "isclose")),
    notes=("A replaced call runs stock first and then corrects the elements the exact test decides differently; "
           "numpy.allclose and numpy.testing.assert_allclose reach the patch because they look isclose up in "
           "numpy._core.numeric at call time."),
    bench=bench_workloads,
)
