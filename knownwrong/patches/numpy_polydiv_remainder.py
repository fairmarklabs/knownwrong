"""Patch: numpy.polydiv drops remainder terms below 1e-8 (and can keep leading rounding residue).

Kind WRONG_ANSWER_FIXED. Cause, read from the stock source (numpy 2.5.3, numpy/lib/_polynomial_impl.py, polydiv):
after the long division, stock trims the remainder with "while NX.allclose(r[0], 0, rtol=1e-14) and
(r.shape[-1] > 1): r = r[1:]", and allclose keeps its default atol=1e-8, so the test is |r[0]| <= 1e-8, an
absolute tolerance. A true leading remainder coefficient of size 1e-8 or less is therefore removed
(polydiv([1e-9, 1e-9, 5e-9], [1, 0, 0]) gives r = [5e-9]; the remainder is 1e-9*x + 5e-9), and with large
coefficients the rounding residue left in the eliminated leading slots can exceed 1e-8 and stay in r.

The right answer: the docstring defines r as the coefficients of the remainder; stock itself removes leading zeros
and keeps at least one entry. So r must have one entry per coefficient from the exact remainder's leading non-zero
term down (one entry when the exact remainder is zero), the exact remainder being that of the float64 values stock
divides. The documentation says nothing about how accurate the coefficient values must be, so this patch does not
change any value: q and the entries of r are stock's own floating-point values, computed by the same numpy
operations in the same order; only the number of leading entries removed changes. The degree is decided exactly
(integer pseudo-division of the float64 values), and a call is replaced only when every returned remainder entry is
within 2**-40 of the exact coefficient relative to that coefficient (an exactly zero coefficient must come out as
0.0); every other call goes to stock.
"""
from __future__ import annotations

import math
import threading
import time

from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source

PID = "numpy-polydiv-remainder"
MODULE = "numpy.lib._polynomial_impl"

# Inputs the proof covers.
_MAX_LEN = 4000                     # coefficients per argument
_MAX_WORK = 10 ** 9            # (division steps) * (divisor length) * (bits of the exact numbers), see _budget
_INT_BOUND = 2 ** 53                # integers up to this size convert to float64 exactly
_INT_CHARS = "bBhHiIlLqQnNpP"       # fixed-width integer dtypes (not bool)
_TOL_BITS = 40                      # a returned entry must agree with the exact coefficient to 2**-40 relative


# ------------------------------------------------------------------------------------------------ pins
def pin_values(stock) -> dict:
    import numpy as np
    impl = getattr(stock, "_implementation", stock)
    return {
        "polydiv (inspect.getsource)": sha256_source(impl),
        # the replacement repeats stock's float steps; atleast_1d is the only Python helper among them
        "numpy atleast_1d (inspect.getsource)": sha256_source(getattr(np.atleast_1d, "_implementation",
                                                                      np.atleast_1d)),
    }


# proven on numpy 2.5.3 (CPython 3.13). numpy's compiled arithmetic, which stock and the replacement both run, is
# not pinned; the certificate exercises it on every machine.
PINS = {
    "2.5.3": {
        "polydiv (inspect.getsource)":
            "946c39895f29883c04844cfaaa502fcc22e756fec0fc60cbd507e20cd6fd9234",
        "numpy atleast_1d (inspect.getsource)":
            "7502f7300e75cbbf62159e29abd99f37c0302ff36c946ba96fb4bcb6eecac452",
    }
}


# ------------------------------------------------------------------------------------------------ guard
def _bind(args, kwargs):
    """(u, v) for the call forms (u, v), (u, v=), (u=, v=); None otherwise (the core has already checked that the
    call binds, so None does not happen through the wrapper)."""
    if not kwargs:
        return (args[0], args[1]) if len(args) == 2 else None
    if len(args) == 1 and len(kwargs) == 1 and "v" in kwargs:
        return args[0], kwargs["v"]
    if not args and len(kwargs) == 2 and "u" in kwargs and "v" in kwargs:
        return kwargs["u"], kwargs["v"]
    return None


def _coeffs(x, name):
    """(float64 array exactly as stock makes it, "") when x is in the proven domain, else (None, reason).
    Covered: a plain 1-D numpy.ndarray of native float64 (finite) or of a fixed-width integer dtype with every value
    within +-2**53, or a plain list/tuple of exact Python float / int / numpy.float64 items, finite, ints within
    +-2**53. Length 1 to _MAX_LEN. All of these convert to float64 without changing a value."""
    import numpy as np
    from ..core import all_exact, exact_type
    if exact_type(x, np.ndarray):
        d = x.dtype
        if d.fields is not None or not d.isnative or (d.char != "d" and d.char not in _INT_CHARS):
            return None, f"{name}: dtype {d} is outside the proven domain"
        if x.ndim != 1:
            return None, f"{name}: not one-dimensional (0-d and n-d input go to stock)"
        if not 1 <= x.shape[0] <= _MAX_LEN:
            return None, f"{name}: length outside 1..{_MAX_LEN}"
        if d.char == "d":
            if not np.isfinite(x).all():
                return None, f"{name}: NaN or infinity"
        elif int(x.min()) < -_INT_BOUND or int(x.max()) > _INT_BOUND:
            return None, f"{name}: an integer beyond 2**53 (its float64 conversion can round)"
    elif exact_type(x, list, tuple):
        if not 1 <= len(x) <= _MAX_LEN:
            return None, f"{name}: length outside 1..{_MAX_LEN}"
        if not all_exact(x, float, int, np.float64):
            return None, f"{name}: an item that is not an exact Python float, int or numpy.float64"
        for c in x:
            if type(c) is int:
                if not -_INT_BOUND <= c <= _INT_BOUND:
                    return None, f"{name}: an integer beyond 2**53 (its float64 conversion can round)"
            elif not math.isfinite(c):
                return None, f"{name}: NaN or infinity"
    else:
        return None, (f"{name}: not a plain numpy array, list or tuple (poly1d, scalars, subclasses and other "
                      f"inputs go to stock)")
    a = np.atleast_1d(x) + 0.0          # exactly stock's conversion
    if a.dtype.char != "d" or a.ndim != 1:
        return None, f"{name}: does not convert to a 1-D float64 array"
    return a, ""


def _float_division(U, V):
    """Stock's own float steps, unchanged: (q, r) with r untrimmed. Raises FloatingPointError under the caller's
    errstate exactly where stock's steps would flag."""
    import numpy as np
    w = U[0] + V[0]
    m = len(U) - 1
    n = len(V) - 1
    scale = 1. / V[0]
    q = np.zeros((max(m - n + 1, 1),), w.dtype)
    r = U.astype(w.dtype)
    for k in range(m - n + 1):
        d = scale * r[k]
        q[k] = d
        r[k:k + n + 1] -= d * V
    return q, r


def _to_ints(xs):
    """Finite Python floats -> (integers N_i, K) with xs[i] == N_i / 2**K exactly."""
    rs = [x.as_integer_ratio() for x in xs]
    K = max(d.bit_length() - 1 for _, d in rs)
    return [p << (K - (d.bit_length() - 1)) for p, d in rs], K


def _budget(Ui, Vi, m, n):
    steps = m - n + 1
    if steps <= 0:
        return True
    bits = max(abs(x).bit_length() for x in Ui) + steps * (abs(Vi[0]).bit_length()
                                                           + max(abs(x).bit_length() for x in Vi) + 1)
    return steps * (n + 1) * bits <= _MAX_WORK


def _exact(Uf, Vf):
    """Exact remainder of the float64 values Uf / Vf (Vf[0] != 0) by integer pseudo-division.
    Returns (N, a, lc, K, start) or None when over the work budget: the exact remainder coefficient at position t
    (t >= start) of stock's untrimmed r is N[t] / (lc**a[t] * 2**K); positions before start are exactly zero."""
    m, n = len(Uf) - 1, len(Vf) - 1
    Ui, K = _to_ints(Uf)
    Vi, _ = _to_ints(Vf)              # scaling the divisor by a constant does not change the remainder
    if m < n:                         # no division step: the remainder is u itself
        return Ui, [0] * (m + 1), Vi[0], K, 0
    if not _budget(Ui, Vi, m, n):
        return None
    lc = Vi[0]
    N = list(Ui)
    a = [0] * (m + 1)
    for k in range(m - n + 1):
        Nk = N[k]
        if Nk:
            P = a[k] + 1              # the quotient term is Nk / lc**P
            for i in range(1, n + 1):
                t = k + i
                at = a[t]
                if at <= P:
                    N[t] = N[t] * lc ** (P - at) - Nk * Vi[i]
                    a[t] = P
                else:
                    N[t] = N[t] - Nk * Vi[i] * lc ** (at - P)
        N[k] = 0                      # eliminated exactly
    return N, a, lc, K, m - n + 1


def _close(c, Nt, at, lc, K):
    """True when the float c is within 2**-_TOL_BITS of the exact value Nt / (lc**at * 2**K), relative to that value;
    an exact zero needs c == 0."""
    p, qd = c.as_integer_ratio()
    if Nt == 0:
        return p == 0
    D = lc ** at << K
    return abs(p * D - Nt * qd) << _TOL_BITS <= abs(Nt) * qd


def analyse(u, v):
    """(q, r) with r trimmed at the exact degree when the call is in the proven domain, else (None, reason)."""
    import numpy as np
    U, why = _coeffs(u, "u")
    if U is None:
        return None, why
    V, why = _coeffs(v, "v")
    if V is None:
        return None, why
    if V[0] == 0.0:
        return None, "v has a leading zero (stock divides by zero)"
    try:
        with np.errstate(all="raise"):
            q, r = _float_division(U, V)
    except FloatingPointError:
        return None, "an overflow, underflow or invalid step in the float division (stock decides)"
    if not (np.isfinite(q).all() and np.isfinite(r).all()):
        return None, "a non-finite value in the float division"
    ex = _exact(U.tolist(), V.tolist())
    if ex is None:
        return None, "the exact degree check would exceed its work budget (large or wide-ranging coefficients)"
    N, a, lc, K, start = ex
    m = len(N) - 1
    j = next((t for t in range(start, m + 1) if N[t]), m)
    rl = r.tolist()
    for t in range(j, m + 1):
        if not _close(rl[t], N[t], a[t], lc, K):
            return None, ("a returned remainder entry differs from the exact coefficient by more than 2**-40 of it "
                          "(cancellation in the float division)")
    return (q, r if j == 0 else r[j:]), ""


# The guard hands its result to the replacement that the wrapper calls right after it, in the same thread, with the
# same objects, so the division runs once per replaced call.
_HANDOFF = threading.local()


def guard(*args, **kwargs):
    """Never raises: any error inside the checks sends the call to stock."""
    _HANDOFF.last = None
    try:
        b = _bind(args, kwargs)
        if b is None:
            return False, "not the call forms (u, v), (u, v=), (u=, v=)"
        u, v = b
        out, why = analyse(u, v)
        if out is None:
            return False, why
        _HANDOFF.last = (u, v, len(u), len(v), out)
        return True, ""
    except Exception as e:
        _HANDOFF.last = None
        return False, f"guard error: {type(e).__name__}"


def _stock():
    from .. import core
    s = core.stock_callable(PID)
    if s is not None:
        return s
    import numpy.lib._polynomial_impl as impl
    return getattr(impl.polydiv, "__forge_stock__", impl.polydiv)


def replacement(*args, **kwargs):
    u, v = _bind(args, kwargs)
    last = getattr(_HANDOFF, "last", None)
    _HANDOFF.last = None
    if last is not None and last[0] is u and last[1] is v and last[2] == len(u) and last[3] == len(v):
        return last[4]
    out, _ = analyse(u, v)
    if out is None:                     # called directly outside the domain: stock's answer
        return _stock()(u, v)
    return out


# ------------------------------------------------------------------------------------------------ oracle
def oracle(u, v):
    """The exact remainder of the values given, by schoolbook long division in Fractions (independent of the
    replacement's integer pseudo-division): leading exact zeros removed, at least one entry. Values as Fractions."""
    from fractions import Fraction as Fr
    U = [Fr(c) for c in (u.tolist() if hasattr(u, "tolist") else u)]
    Vv = [Fr(c) for c in (v.tolist() if hasattr(v, "tolist") else v)]
    while len(U) >= len(Vv):
        c = U[0] / Vv[0]
        U = [x - c * y for x, y in zip(U, Vv + [Fr(0)] * (len(U) - len(Vv)))][1:]
    if not U:
        U = [Fr(0)]
    while len(U) > 1 and U[0] == 0:
        U = U[1:]
    return U


def agrees(r, exact) -> bool:
    """r has the exact remainder's length and every entry is within 2**-40 of the exact coefficient (relative);
    an exactly zero coefficient must be 0.0."""
    from fractions import Fraction as Fr
    rl = r.tolist()
    if len(rl) != len(exact):
        return False
    for c, e in zip(rl, exact):
        if e == 0:
            if c != 0.0:
                return False
        elif abs(Fr(c) - e) > abs(e) / 2 ** _TOL_BITS:
            return False
    return True


def _same(x, y) -> bool:
    """Identical arrays: type, dtype, shape and bytes (two poly1d results: their coefficient arrays)."""
    import numpy as np
    if type(x) is np.poly1d and type(y) is np.poly1d:
        return _same(x.coeffs, y.coeffs)
    return (type(x) is np.ndarray and type(y) is np.ndarray and x.dtype == y.dtype and x.shape == y.shape
            and x.tobytes() == y.tobytes())


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: both a tuple of two arrays, q identical, r identical (dtype, shape, bytes). A difference marks a
    call where stock's r has a wrong number of entries."""
    return (type(stock_out) is tuple and type(new_out) is tuple and len(stock_out) == 2 and len(new_out) == 2
            and _same(stock_out[0], new_out[0]) and _same(stock_out[1], new_out[1]))


# ------------------------------------------------------------------------------------------------ certificate
MINIMAL_EXAMPLE = ([1e-9, 1e-9, 5e-9], [1, 0, 0])


def _fuzz_case(rng, t):
    """One seeded (u, v): small, ordinary and large coefficient scales, integer-valued and exact-remainder cases,
    divisors with a root of the dividend, lists, tuples and arrays (float64 and int)."""
    import numpy as np
    n = int(rng.integers(0, 6))
    m = int(rng.integers(0, 10))
    kind = t % 6
    scale_u = 10.0 ** float(rng.integers(-14, 12))
    scale_v = 10.0 ** float(rng.integers(-3, 4))
    if kind == 0:                       # small coefficients (the fault's home)
        u = rng.integers(-9, 10, m + 1) * scale_u
        v = rng.integers(-5, 6, n + 1).astype(float)
    elif kind == 1:                     # integer-valued, exact in float64
        u = rng.integers(-50, 51, m + 1).astype(float)
        v = rng.integers(-5, 6, n + 1).astype(float)
    elif kind == 2:                     # random reals at a random scale
        u = rng.standard_normal(m + 1) * scale_u
        v = rng.standard_normal(n + 1) * scale_v
    elif kind == 3:                     # v divides u exactly, then a small remainder added at a random place
        v = rng.integers(-4, 5, n + 1).astype(float)
        qq = rng.integers(-4, 5, max(m - n, 0) + 1).astype(float)
        u = np.convolve(qq, v)
        if rng.random() < 0.7 and n >= 1:
            pos = len(u) - 1 - int(rng.integers(0, n))
            u[pos] += float(rng.integers(1, 9)) * 10.0 ** float(rng.integers(-15, -5))
    elif kind == 4:                     # divisor powers of x (the minimal example's shape)
        v = np.zeros(n + 1)
        v[0] = float(rng.choice([1.0, 2.0, -0.5]))
        u = rng.integers(-9, 10, m + 1) * 10.0 ** float(rng.integers(-12, -6))
    else:                               # large coefficients: residue above 1e-8 in the eliminated slots
        u = rng.standard_normal(m + 1) * 10.0 ** float(rng.integers(6, 12))
        v = rng.integers(1, 9, n + 1).astype(float) / 3.0
    if v[0] == 0:
        v[0] = 1.0
    form = t % 5
    if form == 1:
        u, v = u.tolist(), [int(x) if float(x).is_integer() and abs(x) < 2 ** 53 else float(x) for x in v.tolist()]
    elif form == 2:
        u, v = tuple(u.tolist()), v
    elif form == 3 and kind == 1:
        u, v = u.astype(np.int64), v.astype(np.int32)
    return u, v


def certificate(n_fuzz: int = 3000, seed: int = 20261207) -> CertResult:
    """(1) the minimal example: stock's r disagrees with the exact remainder, the replacement's r agrees, q is stock's;
    (2) n_fuzz seeded calls: every call the guard accepts gives the exact remainder's length with every entry within
        2**-40 of the exact coefficient, q identical to stock's, and r identical to stock's wherever stock's r agrees
        with the exact remainder; stock must disagree on some accepted calls."""
    import numpy as np
    t0 = time.perf_counter()
    stock = _stock()
    u, v = MINIMAL_EXAMPLE
    ok, why = guard(u, v)
    if not ok:
        return CertResult(False, f"the minimal example is outside the guard ({why})")
    qs, rs = stock(u, v)
    q, r = replacement(u, v)
    ex = oracle(u, v)
    if agrees(rs, ex) or not agrees(r, ex) or not _same(q, qs):
        return CertResult(False, f"minimal example: stock r {rs.tolist()}, replacement r {r.tolist()}, "
                                 f"exact {[float(x) for x in ex]}")
    rng = np.random.default_rng(seed)
    acc = stock_bad = same = 0
    for t in range(n_fuzz):
        u, v = _fuzz_case(rng, t)
        ok, why = guard(u, v)
        if not ok:
            continue
        acc += 1
        qs, rs = stock(u, v)
        q, r = replacement(u, v)
        ex = oracle(u, v)
        if not agrees(r, ex):
            return CertResult(False, f"fuzz case {t}: replacement r {r.tolist()} vs exact {[float(x) for x in ex]}")
        if not _same(q, qs):
            return CertResult(False, f"fuzz case {t}: q differs from stock")
        if agrees(rs, ex):
            if not _same(r, rs):
                return CertResult(False, f"fuzz case {t}: differs from stock where stock is right")
            same += 1
        else:
            stock_bad += 1
    if stock_bad == 0 or acc < n_fuzz // 2:
        return CertResult(False, f"fuzz did not exercise the fault: {acc} accepted, stock wrong on {stock_bad}")
    return CertResult(True, f"minimal example {MINIMAL_EXAMPLE}: stock's r misses a term, the replacement's r is the "
                            f"exact remainder; fuzz {n_fuzz} seeded calls, {acc} inside the guard: replacement == "
                            f"exact remainder on all, q identical to stock on all, stock wrong on {stock_bad}, "
                            f"identical to stock on the other {same} ({time.perf_counter() - t0:.1f} s)")


# ------------------------------------------------------------------------------------------------ bench
def bench_workloads():
    """(name, args, kwargs) for bench.py. Inside the guard: a tiny list call, an ordinary and a large array call
    (stock is right on all three, so the answers must match). Outside it ('falls back: ...'): complex arrays and
    poly1d arguments."""
    import numpy as np
    rng = np.random.default_rng(5)
    out = [("tiny: the docstring example [3, 5, 2] by [2, 1], lists", ([3.0, 5.0, 2.0], [2.0, 1.0]), {})]
    u = rng.integers(-9, 10, 21).astype(float)
    v = np.array([2.0, -1.0, 3.0, 0.5, -4.0, 1.0])
    out.append(("ordinary: degree 20 by degree 5, float64 arrays", (u, v), {}))
    out.append(("ordinary, keywords: the same call as u=, v=", (), {"u": u, "v": v}))
    u = rng.standard_normal(2001)
    out.append(("large: degree 2000 by x - 0.5, float64 arrays", (u, np.array([1.0, -0.5])), {}))
    out.append(("falls back: complex arrays, degree 20 by degree 5", (u[:21] + 1j, v + 0j), {}))
    out.append(("falls back: poly1d arguments", (np.poly1d(u[:21]), np.poly1d(v)), {}))
    return out


VERIFY_QUOTE = ""

# Target pins required by the core's identity rule (the target's source text AND its code object), recorded with
# core.target_pins() on CPython 3.13.
PINS["2.5.3"].update({   # numpy-polydiv-remainder: numpy 2.5.3, target kind: numpy dispatcher
    "target numpy dispatcher _implementation source text (inspect.getsource)":
        "946c39895f29883c04844cfaaa502fcc22e756fec0fc60cbd507e20cd6fd9234",
    "target numpy dispatcher _implementation code object, defaults, closure (cpython-313)":
        "3770746c3a071e5831a8f612dbff18a337675e22e7d23f7cd49d073cee723da2",
})

PATCH = Patch(
    id=PID,
    kind=WRONG_ANSWER_FIXED,
    module=MODULE,
    qualname="polydiv",
    distribution="numpy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("numpy.polydiv(u, v) trims its remainder with an absolute tolerance: leading remainder terms of size "
           "1e-8 or less are dropped (polydiv([1e-9, 1e-9, 5e-9], [1, 0, 0]) gives r = [5e-9]; the remainder is "
           "[1e-9, 5e-9]), and with large coefficients leading rounding residue above 1e-8 can stay in r. Enabled, a "
           "call whose u and v are plain 1-D float64 or integer arrays or lists/tuples of Python float, int or "
           "numpy.float64, and which passes the further checks named in the limits, returns an r with exactly as "
           "many entries as the exact remainder (leading exact zeros removed, at least one entry); q and every "
           "entry are stock's own floating-point values."),
    limits=("Covered: u and v each a numpy.ndarray of exactly that type, 1-D, length 1 to 4000, native float64 "
            "without NaN or infinity or a fixed-width integer dtype with every value within +-2**53, or a list/"
            "tuple of exactly that type holding exact Python float, int (within +-2**53) or numpy.float64 items, "
            "finite; v[0] not zero; passed as (u, v), (u, v=) or (u=, v=). Such a call is replaced only when "
            "stock's float steps raise no floating-point flag (overflow, underflow, invalid, divide), the exact "
            "degree check stays within its work budget, and every returned remainder entry is within 2**-40 of the "
            "exact coefficient, relative to it (an exactly zero coefficient must come out as 0.0). Everything else "
            "goes to stock and keeps its fault: inputs that are not of exact plain types (poly1d arguments and "
            "poly1d division, subclasses of ndarray, list, tuple, int or float), scalars and 0-d arrays, complex, "
            "float32, float16, longdouble, bool, object and byte-swapped arrays, integers beyond 2**53, calls where "
            "cancellation makes a remainder entry inaccurate (an exactly zero remainder that comes out as a small "
            "non-zero number included), and large or wide-ranging inputs over the budget. No value is made more "
            "accurate than stock's. Names bound by 'from numpy import polydiv' before enable() keep stock. Run "
            "knownwrong bench numpy-polydiv-remainder to measure the cost on your machine, fallbacks "
            "included."),
    cert_test="tests/test_patch_numpy_polydiv_remainder.py",
    verify_quote="Enabled, numpy.polydiv(u, v) with plain 1-D float64 or integer arrays, or lists/tuples of float, int or numpy.float64, that pass the checks in the limits returns a remainder r with exactly the exact remainder's length. Every entry is within 2**-40 of the exact coefficient, and q and r's values are stock's own floats. Every other call goes to stock unchanged.",
    verify_source="build record VERIFY1.md, not published (hostile check, 7 Dec 2026: holds, nothing to fix)",
    opt_in=False,
    aliases=(("numpy", "polydiv"),),
    notes=("The guard runs stock's float division and an exact integer check of the remainder's degree; a replaced "
           "call returns that result. A call that falls back after the guard has run the division runs it again "
           "in stock. Library functions that call numpy.polydiv get the fix too: scipy.signal.residue and "
           "residuez then work with the full remainder, and their results can differ from stock's by small "
           "amounts."),
    bench=bench_workloads,
)
