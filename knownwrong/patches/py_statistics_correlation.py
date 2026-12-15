"""Patch: statistics.correlation and statistics.linear_regression return wrong values or a spurious error when the
sums of squared deviations overflow or underflow.

Kind WRONG_ANSWER_FIXED. Cause, read in the stock source of Python 3.13.15 (Lib/statistics.py):
(1) Both functions centre the data on the fsum mean and form sxy = sumprod(dx, dy), sxx = sumprod(dx, dx) and
syy = sumprod(dy, dy) in plain binary64 with no scaling, so deviations above about 2**512 make sxx (and syy) inf while
sxy stays finite: correlation returns sxy / _sqrtprod(inf, syy) = 0.0 (nan when both overflow), linear_regression
returns slope sxy / inf = 0.0. (2) At the small end the same squares underflow: deviations below about 2**-511 give
subnormal squares that lose bits, below about 2**-537 squares of 0.0, so sxx can be 0.0 (a spurious "constant"
StatisticsError) and a subnormal sxx*syy makes _sqrtprod lose bits; in linear_regression sxy, the slope, a mean or
slope*xbar can underflow the same way. (3) Values near 1.8e308 make fsum raise OverflowError.

The guard lets through only two plain lists or tuples whose elements are exactly float or int, tested by identity
(core.all_exact); inputs that are not of exact plain types go to stock. The replacement runs the stock arithmetic operation for operation (same fsum, sumprod and _sqrtprod, so the same
floats) and returns that stock value as it is where these conditions hold:
  * correlation: sxx and syy in [2**-900, 2**1000], sxx*syy >= 2**-1000 and r finite.
  * linear_regression: sxx and syy in [2**-900, 2**1000], |sxy| and |slope| at least 2**-900, slope and intercept
    finite; centred, also xbar and ybar each at least 2**-900 in size or 0.0 with an fsum of exactly 0.0, and
    slope*xbar at least 2**-900 in size or 0.0 because xbar is 0.0.
Everywhere else it computes the answer exactly
in integer arithmetic (every float is an integer times a power of two), rounds it once (correlation: correctly
rounded square root of the exact r**2, an exact zero as +0.0; regression: correctly rounded exact quotients), and
returns the stock value whenever stock is within 1e-12 of it (correlation: absolute; regression: relative, slope and
intercept each), the exact value otherwise. Data that are exactly constant, non-finite inputs, ints above 2**53 and
results outside the float range pass the guard and run in the replacement, which returns stock's own answer for
them: where the conditions above hold it has computed that answer itself with stock's operations; otherwise it calls
the stock function the core captured at install (core.stock_callable; never the live statistics.<name>, so a mock spy
or closure put on top after enable is not called back). When that stock call raises (constant data, inf
mixed with -inf, ints beyond the float range), the replacement raises stock's error, called outside any except block
so it carries stock's own __context__, and the core runs stock once more on the same arguments and lets the error
through (counted as replacement_raised_like_stock).

core.Patch replaces one function, so this file defines two patches: PATCH (id "py-statistics-correlation",
statistics.correlation) and PATCH_LINEAR_REGRESSION (id "py-statistics-linear-regression"). core.patches() finds the
second through the one-line file patches/py_statistics_linear_regression.py, which imports it as PATCH.
"""
from __future__ import annotations

import math
import platform
import random
import statistics
import sys
import os
from fractions import Fraction

from .. import core as _core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_file, sha256_source, sha256_text

_PID_CORR, _PID_LR = "py-statistics-correlation", "py-statistics-linear-regression"

_LO = 2.0 ** -900          # below: products may have underflowed (lost bits)
_HI = 2.0 ** 1000          # above: a product or partial sum may have overflowed
_PLO = 2.0 ** -1000        # below: sxx*syy is (near) subnormal and _sqrtprod's sqrt(x*y) loses bits
_TOL = 1e-12               # stock counts as right when within this of the exact answer (see _lr_stock_is_right)
_TOL_F = Fraction(_TOL)
_INT_EXACT = 2 ** 53       # ints above this are rounded by stock (float()); the exact path does not touch them


# ----------------------------------------------------------------------------------------------- pins
class _PythonPins(dict):
    """core.check() looks the pins up under the version of `distribution`. The standard library has no distribution
    metadata, so `distribution` is "python": the core then takes the interpreter's own version. Every lookup is
    answered with the pins proven for the running Python version. The Python version itself is one of the
    pins, so another Python is refused with a plain 'does not match' message."""

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        got = dict.get(self, platform.python_version())
        return got if got is not None else next(iter(self.values()))


def _runtime_binary():
    """The compiled file that holds math.fsum / math.sumprod (python3XY.dll on Windows, math.*.so elsewhere)."""
    f = getattr(math, "__file__", None)
    if f:
        return f
    if os.name == "nt":
        return os.path.join(sys.base_prefix, "python%d%d.dll" % sys.version_info[:2])
    return None


def pin_values(stock) -> dict:
    """Both patches pin the same things: the Python version, the source of both stock functions and of
    statistics._sqrtprod (the replacement calls it), and the compiled file that holds math.fsum / math.sumprod."""
    b = _runtime_binary()
    return {
        "Python version (platform.python_implementation + python_version)":
            sha256_text(platform.python_implementation() + " " + platform.python_version()),
        "statistics.correlation (inspect.getsource)": sha256_source(_stock("correlation")),
        "statistics.linear_regression (inspect.getsource)": sha256_source(_stock("linear_regression")),
        "statistics._sqrtprod (inspect.getsource)": sha256_source(statistics._sqrtprod),
        "math.fsum / math.sumprod binary (file bytes, " + os.path.basename(b or "none") + ")":
            sha256_file(b) if b and os.path.exists(b) else "missing",
        "target being replaced (inspect.getsource)": sha256_source(stock),
    }


# proven on CPython 3.13.15, win-amd64 (python313.dll); measured with pin_values() on 2026-12-07.
_COMMON = {
    "Python version (platform.python_implementation + python_version)":
        "fbd156c615ad7767e3740352577e4f5399be1f19d5e927bec79599c1b2f3de3b",
    "statistics.correlation (inspect.getsource)":
        "2b3672970bf815b979e53f7f4cf707d91bdbf4247ccd5ef868b39a907b37047c",
    "statistics.linear_regression (inspect.getsource)":
        "a4ed9789ca6d3c71756059b16e572075af345f359e7b72c6ebbaa7a45ee5c933",
    "statistics._sqrtprod (inspect.getsource)":
        "17e0e5e3ec1847bb485ee749225c8a36aee4effed311ede0ecee3082f9803d3d",
    "math.fsum / math.sumprod binary (file bytes, python313.dll)":
        "e820bf024efd2b56bb2b82791e6b6ddc7303f070f8e72cba7637482a8a906238",
}
PINS_CORR = _PythonPins({"3.13.15": dict(_COMMON, **{
    "target being replaced (inspect.getsource)": _COMMON["statistics.correlation (inspect.getsource)"]})})
PINS_LR = _PythonPins({"3.13.15": dict(_COMMON, **{
    "target being replaced (inspect.getsource)": _COMMON["statistics.linear_regression (inspect.getsource)"]})})


def _stock(name):
    """The stock function by name (pins, certificate, bench: never called by an active replacement)."""
    f = getattr(statistics, name)
    while getattr(f, "__forge_layer__", None):
        f = f.__forge_stock__
    return f


def _stock_of(pid, name):
    """What the replacement hands work to: the stock callable the core captured when the patch was installed
    (enable or shadow), so a wrapper put on statistics.<name> later (a mock spy, a closure) is never called back.
    Only when the patch is not active (the replacement called directly, e.g. by the certificate) is it looked up."""
    f = _core.stock_callable(pid)
    return f if f is not None else _stock(name)


# ----------------------------------------------------------------------------------------------- guards
def guard_correlation(*args, **kwargs):
    try:
        return _guard_correlation(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - a guard never raises; the call then runs stock
        return False, f"guard error: {type(e).__name__}: {e}"


def guard_linear_regression(*args, **kwargs):
    try:
        return _guard_linear_regression(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        return False, f"guard error: {type(e).__name__}: {e}"


def _guard_data(args):
    """Types first, by identity (core.exact_type / core.all_exact run no code of the caller), then the lengths."""
    if len(args) != 2:
        return False, "not exactly two positional arguments (stock raises its own error)"
    x, y = args
    if not (_core.all_exact(x, float, int) and _core.all_exact(y, float, int)):
        return False, ("inputs are not plain lists or tuples of exactly float or int (iterators, arrays, "
                       "subclasses, bool, Fraction, Decimal, numpy scalars go to stock)")
    n = len(x)
    if n < 2 or len(y) != n:
        return False, "fewer than two points or unequal lengths (stock raises its own error)"
    return True, ""


def _guard_correlation(*args, **kwargs):
    if kwargs:
        m = kwargs.get("method")              # keyword names are plain str (the core sends any other to stock)
        if len(kwargs) != 1 or not _core.exact_type(m, str) or m != "linear":
            return False, "method other than 'linear' (ranked has no overflow) or an extra keyword"
    return _guard_data(args)


def _guard_linear_regression(*args, **kwargs):
    if kwargs:
        p = kwargs.get("proportional")
        if len(kwargs) != 1 or not _core.exact_type(p, bool):
            return False, "proportional is not a plain bool, or an extra keyword"
    return _guard_data(args)


# ----------------------------------------------------------------------------------------------- exact helpers
def _exact_ok(v) -> bool:
    """Every element a finite float or an int that float() keeps exact (the data stock really uses)."""
    for t in v:
        if type(t) is float:
            if not math.isfinite(t):
                return False
        elif not -_INT_EXACT <= t <= _INT_EXACT:
            return False
    return True


def _scaled(v):
    """Integers N_i and K with v_i == N_i / 2**K exactly."""
    pairs = [t.as_integer_ratio() for t in v]
    K = max(d.bit_length() for _, d in pairs) - 1
    return [nm << (K - d.bit_length() + 1) for nm, d in pairs], K


def _moments(x, y, centred: bool):
    """Exact scaled sums: (Sxx, Syy, Sxy, sx, sy, Kx, Ky). Centred: S.. = n*sum(XY) - sum(X)*sum(Y) = n*2**(Kx+Ky)*sxy."""
    X, Kx = _scaled(x)
    Y, Ky = _scaled(y)
    n = len(X)
    sx, sy = sum(X), sum(Y)
    pxx, pyy, pxy = math.sumprod(X, X), math.sumprod(Y, Y), math.sumprod(X, Y)
    if centred:
        return n * pxx - sx * sx, n * pyy - sy * sy, n * pxy - sx * sy, sx, sy, Kx, Ky
    return pxx, pyy, pxy, sx, sy, Kx, Ky


def _sqrt_ratio(p: int, q: int) -> float:
    """Correctly rounded (round-half-even) float of sqrt(p / q), p >= 0, q > 0, result below 2**1024."""
    if p == 0:
        return 0.0
    L = p.bit_length() - q.bit_length()
    if (p << max(-L, 0)) < (q << max(L, 0)):
        L -= 1                                  # now 2**L <= p/q < 2**(L+1)
    E = L // 2                                  # 2**E <= sqrt(p/q) < 2**(E+1)
    g = 52 - max(E, -1022)                      # the float grid near the result is 2**-g
    k = g + 3                                   # three guard bits
    num, den = (p << (2 * k), q) if k >= 0 else (p, q << (-2 * k))
    t, rem = divmod(num, den)
    s = math.isqrt(t)                           # floor(sqrt(p/q) * 2**k)
    inexact = rem != 0 or s * s != t
    m, low = s >> 3, s & 7
    if low > 4 or (low == 4 and (inexact or (m & 1))):
        m += 1
    return math.ldexp(float(m), -g)             # m <= 2**53: exact


def _mean_ok(total: float, mean: float) -> bool:
    """The mean total/n cannot have lost bits to underflow: at least 2**-900 in size, or 0.0 because the fsum
    itself is 0.0 (fsum/n can underflow to 0.0 while the true mean is not 0)."""
    return abs(mean) >= _LO or total == 0.0


def _qfloat(num: int, den: int) -> float:
    """Correctly rounded num/den (int true division); OverflowError when outside the float range."""
    return num / den


# ----------------------------------------------------------------------------------------------- correlation
def correlation_replacement(x, y, /, *, method="linear"):
    S = statistics
    n = len(x)
    failed = False
    try:
        xbar = S.fsum(x) / n
        ybar = S.fsum(y) / n
        dx = [xi - xbar for xi in x]
        dy = [yi - ybar for yi in y]
        sxy = S.sumprod(dx, dy)
        sxx = S.sumprod(dx, dx)
        syy = S.sumprod(dy, dy)
    except Exception:
        failed = True
    if failed:                                   # outside the except block: stock's error gets no chained context
        return _correlation_exact(x, y, None)
    if _LO <= sxx <= _HI and _LO <= syy <= _HI and sxx * syy >= _PLO:
        r = sxy / S._sqrtprod(sxx, syy)          # the stock expression on the stock floats
        if math.isfinite(r):
            return r
    try:
        r = sxy / S._sqrtprod(sxx, syy)
    except ZeroDivisionError:
        r = None                                 # stock raises StatisticsError here
    return _correlation_exact(x, y, r)


def _correlation_exact(x, y, r_stock):
    if not (_exact_ok(x) and _exact_ok(y)):
        return _stock_of(_PID_CORR, "correlation")(x, y)
    Sxx, Syy, Sxy, *_ = _moments(x, y, True)
    if Sxx == 0 or Syy == 0:
        return _stock_of(_PID_CORR, "correlation")(x, y)       # exactly constant: stock's own answer or error
    r = _sqrt_ratio(Sxy * Sxy, Sxx * Syy)
    r = r if Sxy >= 0 else -r                   # exact r == 0 is +0.0 (the correctly rounded zero)
    if r_stock is not None and abs(r_stock - r) <= _TOL:
        return r_stock                          # stock is right here: keep its exact bits
    return r


# ----------------------------------------------------------------------------------------------- linear_regression
def linear_regression_replacement(x, y, /, *, proportional=False):
    S = statistics
    n = len(x)
    failed = False
    try:
        if not proportional:
            fx, fy = S.fsum(x), S.fsum(y)
            xbar = fx / n
            ybar = fy / n
            dx = [xi - xbar for xi in x]
            dy = [yi - ybar for yi in y]
        else:
            dx, dy = x, y
        sxy = S.sumprod(dx, dy) + 0.0
        sxx = S.sumprod(dx, dx)
        syy = S.sumprod(dy, dy)
    except Exception:
        failed = True
    if failed:                                   # outside the except block: stock's error gets no chained context
        return _lr_exact(x, y, proportional, None)
    if _LO <= sxx <= _HI and _LO <= syy <= _HI and _LO <= abs(sxy):
        slope = sxy / sxx
        if proportional:
            if _LO <= abs(slope) and math.isfinite(slope):
                return S.LinearRegression(slope=slope, intercept=0.0)
        else:
            sxb = slope * xbar
            intercept = ybar - sxb
            if (_LO <= abs(slope) and _mean_ok(fx, xbar) and _mean_ok(fy, ybar)
                    and (_LO <= abs(sxb) or xbar == 0.0)          # a product of nonzero floats can underflow to 0
                    and math.isfinite(slope) and math.isfinite(intercept)):
                return S.LinearRegression(slope=slope, intercept=intercept)
    try:
        slope = sxy / sxx
        intercept = 0.0 if proportional else ybar - slope * xbar
        got = (slope, intercept)
    except (ZeroDivisionError, OverflowError):
        got = None
    return _lr_exact(x, y, proportional, got)


def _lr_exact_values(x, y, proportional):
    """Exact slope and intercept as (float, float) plus the exact Fractions; None when x is exactly constant/zero."""
    Sxx, Syy, Sxy, sx, sy, Kx, Ky = _moments(x, y, not proportional)
    if Sxx == 0:
        return None
    n = len(x)
    d = Kx - Ky                                  # slope = Sxy/Sxx * 2**d
    sn, sd = (Sxy << d, Sxx) if d >= 0 else (Sxy, Sxx << -d)
    slope = _qfloat(sn, sd)
    Fs = Fraction(sn, sd)
    V = Fraction(Syy, Sxx) * Fraction(2) ** (2 * d)        # syy/sxx: the natural scale of the slope's rounding
    if proportional:
        return slope, 0.0, Fs, Fraction(0), V, Fraction(0), Fraction(0)
    bn, bd = sy * Sxx - Sxy * sx, n * Sxx << Ky             # intercept = ybar - slope*xbar, exactly
    intercept = _qfloat(bn, bd)
    return slope, intercept, Fs, Fraction(bn, bd), V, Fraction(sx, n << Kx), Fraction(sy, n << Ky)


def _lr_stock_is_right(got, ex) -> bool:
    """Stock's slope AND intercept each within 1e-12 RELATIVE of the exact (unrounded) values, compared exactly with
    Fractions: |s - S| <= 1e-12*|S|. An exact zero therefore needs a stock zero (either sign)."""
    slope_s, icpt_s = got
    if not (math.isfinite(slope_s) and math.isfinite(icpt_s)):
        return False
    fs, fb, Fs, Fb, V, Xb, Yb = ex
    if abs(Fraction(slope_s) - Fs) > _TOL_F * abs(Fs):
        return False
    return abs(Fraction(icpt_s) - Fb) <= _TOL_F * abs(Fb)


def _lr_exact(x, y, proportional, got):
    if not (_exact_ok(x) and _exact_ok(y)):
        return _stock_of(_PID_LR, "linear_regression")(x, y, proportional=proportional)
    try:
        ex = _lr_exact_values(x, y, proportional)
    except OverflowError:                        # the exact slope or intercept is outside the float range
        ex = None
    if ex is None:
        return _stock_of(_PID_LR, "linear_regression")(x, y, proportional=proportional)
    if got is not None and _lr_stock_is_right(got, ex):
        return statistics.LinearRegression(slope=got[0], intercept=got[1])
    return statistics.LinearRegression(slope=ex[0], intercept=ex[1])


# ----------------------------------------------------------------------------------------------- equality (shadow)
def _same(a, b) -> bool:
    if type(a) is float and type(b) is float:
        return a.hex() == b.hex()
    return type(a) is type(b) and a == b


def equal_correlation(stock_out, new_out, args, kwargs) -> bool:
    return _same(stock_out, new_out)


def equal_linear_regression(stock_out, new_out, args, kwargs) -> bool:
    return (type(stock_out) is type(new_out) and _same(stock_out.slope, new_out.slope)
            and _same(stock_out.intercept, new_out.intercept))


# ----------------------------------------------------------------------------------------------- oracle (certificate)
def _oracle(x, y, what, proportional=False):
    """Independent exact oracle with fractions.Fraction (mean-centred as written in textbooks) and decimal for the
    square root. Returns (status, value, zone): status "undefined" for exactly constant data, "range" when the answer
    is not a float, else "ok" with value a float (correlation) or (slope, intercept, slope_F, icpt_F, V, xbar, ybar);
    zone is True when the exact sums lie where binary64 overflows or underflows (the region the patch claims)."""
    import decimal
    X = [Fraction(v) for v in x]
    Y = [Fraction(v) for v in y]
    n = len(X)
    if what == "correlation" or not proportional:
        mx, my = sum(X) / n, sum(Y) / n
    else:
        mx = my = Fraction(0)
    sxx = sum((a - mx) ** 2 for a in X)
    syy = sum((b - my) ** 2 for b in Y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(X, Y))
    hi, lo = Fraction(2) ** 1010, Fraction(2) ** -1010
    zone = (max(abs(v) for v in X + Y) > Fraction(2) ** 1020 or sxx > hi or syy > hi or 0 < sxx < lo or 0 < syy < lo
            or (what == "correlation" and 0 < sxx * syy < Fraction(2) ** -1030))
    if what != "correlation" and not zone and sxx != 0 and (0 < abs(sxy) < lo or 0 < abs(sxy / sxx) < lo):
        # sxy or the slope underflows. Counted in the zone only where stock's means and deviations are exact floats
        # (so underflow is the only thing that can move stock's slope); elsewhere it is rounded-mean cancellation.
        def rep(f):
            try:
                return Fraction(float(f)) == f
            except OverflowError:
                return False
        zone = (rep(sum(X)) and rep(sum(Y)) and rep(mx) and rep(my)
                and all(rep(a - mx) for a in X) and all(rep(b - my) for b in Y))
    if what == "correlation":
        if sxx == 0 or syy == 0:
            return "undefined", None, zone
        r2 = sxy * sxy / (sxx * syy)
        with decimal.localcontext() as c:
            c.prec = 120
            c.Emax, c.Emin = 999999, -999999
            root = (decimal.Decimal(r2.numerator) / decimal.Decimal(r2.denominator)).sqrt()
        v = float(root)                          # decimal -> float is correctly rounded
        return "ok", (v if sxy >= 0 else -v), zone
    if sxx == 0:
        return "undefined", None, zone
    slope = sxy / sxx
    icpt = Fraction(0) if proportional else my - slope * mx
    try:
        fs, fb = float(slope), float(icpt)
    except OverflowError:
        return "range", None, zone
    return "ok", (fs, fb, slope, icpt, syy / sxx, mx, my), zone


def _call(f, *a, **k):
    try:
        return "value", f(*a, **k)
    except Exception as e:  # noqa: BLE001 - the exception itself is the stock behaviour being compared
        return "raise", (type(e), str(e))


def _gen_case(rng: random.Random, i: int):
    """Seeded inputs that cover ordinary data, overflow (spread 1e154..1e305), underflow (spread 1e-305..1e-154),
    values near the float maximum, ints, exact lines and constant columns."""
    n = rng.randint(2, 12) if i % 16 else rng.randint(13, 300)
    kind = i % 10
    if i % 23 == 22:                                  # a mean that underflows: fsum(x)/n == 0.0, fsum(x) != 0.0
        k = rng.randint(1, 4)
        u = [rng.uniform(1, 2) * 10.0 ** rng.uniform(-200, 100) for _ in range(k)]
        v = [rng.uniform(1, 2) * 10.0 ** rng.uniform(-100, 200) * rng.choice((-1, 1)) for _ in range(k)]
        x = u + [-t for t in u] + [5e-324 * rng.randint(1, 2), 0.0]
        y = v + [-t for t in v] + [0.0, 0.0]
        if rng.random() < 0.5:
            y[-1] = rng.uniform(-1, 1) * 10.0 ** rng.uniform(-60, -40)
        if rng.random() < 0.3:
            x, y = y, x
        return x, y
    if i % 17 == 16:                                  # sxy (and the slope) underflow while sxx, syy are ordinary
        k = rng.randint(1, 6)
        u = [rng.uniform(1, 2) * 10.0 ** rng.uniform(-170, -150) * rng.choice((-1, 1)) for _ in range(k)]
        v = [rng.uniform(1, 2) * 10.0 ** rng.uniform(-170, -150) * rng.choice((-1, 1)) for _ in range(k)]
        s = 2.0 ** rng.randint(-60, 60)
        x = [s, -s, 0.0, 0.0] + u + [-t for t in u]                 # sums exactly 0: exact means and deviations
        y = [0.0, 0.0, 1.0, -1.0] + v + [-t for t in v]
        if rng.random() < 0.5:                                       # the hostile check's own shape
            x, y = [1.0, 0.0] + u, [0.0, 1.0] + v
        return x, y

    def col(scale, centre=0.0, ints=False):
        if ints:
            return [rng.randint(-1000, 1000) for _ in range(n)]
        return [centre + scale * rng.uniform(-1, 1) for _ in range(n)]

    if kind == 0:                                     # ordinary
        x, y = col(10 ** rng.uniform(-5, 5)), col(10 ** rng.uniform(-5, 5))
    elif kind == 1:                                   # x spread overflows sxx
        x, y = col(10.0 ** rng.uniform(154, 305)), col(10 ** rng.uniform(-3, 3))
    elif kind == 2:                                   # both overflow; y a noisy line in x
        x = col(10.0 ** rng.uniform(154, 300))
        a = 10.0 ** rng.uniform(-3, 3) * rng.choice((-1, 1))
        y = [a * v * (1 + 1e-3 * rng.uniform(-1, 1)) for v in x]
    elif kind == 3:                                   # underflow: tiny spread
        x, y = col(10.0 ** rng.uniform(-305, -154)), col(10 ** rng.uniform(-3, 3))
    elif kind == 4:                                   # mixed: tiny y spread, huge x spread, off-centre
        x = col(10.0 ** rng.uniform(100, 250), centre=10.0 ** rng.uniform(100, 240))
        y = col(10.0 ** rng.uniform(-300, -100))
    elif kind == 5:                                   # values near the float maximum (fsum overflow)
        x = [rng.choice((-1, 1)) * 10.0 ** rng.uniform(306, 308.2) for _ in range(n)]
        y = col(1.0)
    elif kind == 6:                                   # ints and mixed int/float, ordinary range
        x, y = col(0, ints=True), [v * 0.5 + rng.randint(-3, 3) for v in col(0, ints=True)]
    elif kind == 7:                                   # exact lines and constants at random scales
        s = 10.0 ** rng.uniform(-200, 200)
        x = [s * rng.randint(-50, 50) for _ in range(n)]
        y = [3 * v for v in x] if rng.random() < 0.5 else [s] * n
    elif kind == 8:                                   # exact r == 0 and weakly correlated, at extreme scales
        m = max(1, n // 4)
        s = 10.0 ** rng.choice((rng.uniform(154, 300), rng.uniform(-300, -154), rng.uniform(-3, 3)))
        t = 10.0 ** rng.uniform(-3, 3)
        x = [s * (i + 1) for i in range(4 * m)]
        y = [t * (1, -1, -1, 1)[i % 4] for i in range(4 * m)]
        if rng.random() < 0.6:                        # weak: |r| about 1e-18..1e-5
            y[-1] += t * 2.0 ** -rng.randint(15, 60)
        if rng.random() < 0.5:
            x, y = y, x
    else:                                             # y spread above 1e150 with ordinary x (stock right), constant y
        x = col(10 ** rng.uniform(-3, 3))
        if rng.random() < 0.25:
            y = [10.0 ** rng.uniform(-3, 300)] * n
        else:
            a = 10.0 ** rng.uniform(150, 300)
            y = [a * (v + rng.uniform(-1, 1)) + a * rng.uniform(-3, 3) for v in x]
    return x, y


def _broken_cases(what):
    """Fixed inputs where stock is wrong, plus routing cases. Each is (x, y, kw, expect):
    expect 'exact' = the enabled call must give the correctly rounded exact answer (and differ from stock),
    'stock' = it must give stock's bits, errors included."""
    inf = float("inf")
    big = [1e160, 2e160, 3e160, 4e160]
    a = 1.4142e-162
    tiny_xy = ([1.0, 0.0] + [a] * 100, [0.0, 1.0] + [a] * 100)                       # sxy = 100*a*a underflows
    zero = [([1e-200, 2e-200, 3e-200, 4e-200], [1, -1, -1, 1], {}, "exact"),        # stock raises, exact r = +0.0
            ([1.5e308, 1.5e308, -1.5e308, -1.5e308], [1, -1, -1, 1], {}, "exact")]   # stock OverflowError
    same = [([1.0, 2.0, inf], [1, 2, 3], {}, "stock"),
            ([1.0, 2.0, float("nan")], [1, 2, 3], {}, "stock"),
            ([2 ** 60, 2 ** 60 + 1, 2 ** 61], [1, 2, 3], {}, "stock"),
            ([1.0, inf, -inf], [1, 2, 3], {}, "stock"),                               # stock ValueError (fsum)
            ([2 ** 1100, 1, 2], [1, 2, 3], {}, "stock"),                              # stock OverflowError
            ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [7.5] * 10, {}, "stock")]
    wide_y = ([1.0, 2.0, 3.0, 4.0], [1e200, 3e200, 2e200, 6e200])                  # syy = inf
    if what == "correlation":                                                          # stock 0.0 here
        return zero + same + [(big, [1, -1, -1, 1 + 2 ** -30], {}, "exact"), (*wide_y, {}, "exact"),
                              (*tiny_xy, {}, "stock")]                                 # |error| far below 1e-12
    return zero + same + [(*tiny_xy, {"proportional": True}, "exact"),                # stock slope 0.0, exact 2e-322
                          ([2 ** 600, 1], [2 ** 600, 1], {"proportional": True}, "stock"),   # sumprod + 0.0 raises
                          ([1.0, -1.0, 0.0, 0.0, 1e-159, 7e-159, 7e-162, -1e-159, -7e-159, -7e-162],
                           [0.0, 0.0, 1.0, -1.0, -3e-160, 5e-162, 5e-160, 3e-160, -5e-162, -5e-160], {},
                           "exact"),                                    # centred, sxy underflows: stock -2.61504e-319
                          (*wide_y, {}, "stock"),                                      # stock right, slow path
                          ([1e-100, -1e-100, 5e-324], [1e150, -1e150, 0.0], {}, "exact"),   # fsum(x)/3 == 0.0
                          ([0.0, 1.76e-135, -1.76e-135, 0.0, 5e-324, 0.0],
                           [0.0, 2.41e139, -2.41e139, 1.75e-51, 0.0, 0.0], {}, "exact"),   # intercept sign
                          ([1.0, -1.0, 5 * 2.0 ** -600, 0.0, 0.0],
                           [2.0 ** -600, -2.0 ** -600, 0.0, 2.0 ** -400, -2.0 ** -400], {},
                           "exact"),                                    # slope*xbar underflows to 0.0: -0.0
                          (big, [1, -1, -1, 1 + 2 ** -45], {}, "exact"),             # slope 0.0, intercept sign
                          (big, [1, -1, -1, 1 + 2 ** -45], {"proportional": True}, "exact"),
                          ([1.0, 2.0, 3.0, 4.0], [1e200, 3e200, 2e200, 6e200], {"proportional": True}, "stock")]


def _cert(what: str, n_cases: int, seed: int) -> CertResult:
    """Every replaced call goes through the real enabled wrapper: the certificate switches its own patch on with
    core.enabled(pid, certify=False) (the certificate is what is being run) and calls statistics.<name>; stock is the
    function captured before. Afterwards the core's counters must show no replacement failure and no guard error."""
    pid = _PID_CORR if what == "correlation" else _PID_LR
    if _core.stock_callable(pid) is not None:
        return CertResult(False, "the certificate switches the patch on itself: run it while the patch is off")
    stock = _stock(what)
    with _core.enabled(pid, certify=False):
        wrapped = getattr(statistics, what)
        if getattr(wrapped, "__forge_layer__", None) != pid or wrapped.__forge_stock__ is not stock:
            return CertResult(False, "the enabled wrapper is not the one on statistics." + what)
        res = _cert_body(what, n_cases, seed, stock, wrapped)
        st = _core.active()[pid]
    bad = {k: st.get(k, 0) for k in ("replacement_failed", "guard_raised") if st.get(k, 0)}
    if bad:
        return CertResult(False, f"{res.detail}; core counters show {bad}")
    res.detail += (f"; through the enabled wrapper: replaced {st['replaced']}, raised like stock "
                   f"{st.get('replacement_raised_like_stock', 0)}, replacement_failed 0, guard_raised 0")
    return res


def _cert_body(what: str, n_cases: int, seed: int, stock, repl) -> CertResult:
    guard = guard_correlation if what == "correlation" else guard_linear_regression
    # (1) the minimal failing example, right answer from the exact oracle
    xs, ys = [1e200, 2e200, 3e200], [1, 2, 3]
    st, sv = _call(stock, xs, ys)
    status, ov, _ = _oracle(xs, ys, what)
    rv = repl(xs, ys)
    if what == "correlation":
        if not (status == "ok" and ov == 1.0 and st == "value" and sv == 0.0 and rv == ov):
            return CertResult(False, f"minimal example: stock {sv}, replacement {rv}, oracle {ov}")
        me = f"correlation([1e200,2e200,3e200],[1,2,3]): stock {sv}, oracle {ov}, replacement {rv}"
    else:
        if not (status == "ok" and st == "value" and sv.slope == 0.0 and rv.slope == ov[0] and rv.intercept == ov[1]
                and ov[0] != 0.0):
            return CertResult(False, f"minimal example: stock {sv}, replacement {rv}, oracle {ov}")
        me = f"linear_regression([1e200,2e200,3e200],[1,2,3]): stock slope {sv.slope}, oracle {ov[0]!r}, " \
             f"replacement {rv.slope!r}"
    # (1b) fixed inputs where stock is wrong, and routing cases
    eq = equal_correlation if what == "correlation" else equal_linear_regression
    n_exact = n_same = 0
    for xs, ys, kw, expect in _broken_cases(what):
        if not guard(xs, ys, **kw)[0]:
            return CertResult(False, f"broken case not let through by the guard: {xs!r} {ys!r} {kw}")
        st, sv = _call(stock, xs, ys, **kw)
        rt, rv = _call(repl, xs, ys, **kw)
        same = st == rt and (sv == rv if st == "raise" else eq(sv, rv, (xs, ys), kw))
        if expect == "stock":
            if not same:
                return CertResult(False, f"broken case {xs!r} {ys!r} {kw}: stock {sv!r}, replacement {rv!r}")
            n_same += 1
            continue
        status, ov, _ = _oracle(xs, ys, what, bool(kw.get("proportional")))
        if what == "correlation":
            good = status == "ok" and rt == "value" and type(rv) is float and rv.hex() == ov.hex()
        else:
            good = (status == "ok" and rt == "value" and rv.slope.hex() == ov[0].hex()
                    and rv.intercept.hex() == ov[1].hex())
        if not good or same:
            return CertResult(False, f"broken case {xs!r} {ys!r} {kw}: stock {sv!r}, replacement {rv!r}, "
                                     f"oracle {ov!r}")
        n_exact += 1
    me += f"; {n_exact} fixed inputs where stock is wrong now exact (incl. signed zeros), {n_same} routing cases = stock"
    # (2) seeded fuzz
    rng = random.Random(seed)
    counts = dict(cases=0, fixed=0, identical=0, stock_right=0, undefined=0, bad=0, zone_wrong=0, left=0)
    first_bad = ""
    for i in range(n_cases):
        x, y = _gen_case(rng, i)
        prop = (what == "linear_regression" and i % 3 == 2)
        kw = {"proportional": True} if prop else {}
        ok_g, _ = guard(x, y, **kw)
        if not ok_g:
            continue
        counts["cases"] += 1
        st, sv = _call(stock, x, y, **kw)
        rt, rv = _call(repl, x, y, **kw)
        status, ov, zone = _oracle(x, y, what, prop)
        same_as_stock = (st == rt and (sv == rv if st == "raise" else
                                       (equal_correlation if what == "correlation" else equal_linear_regression)
                                       (sv, rv, (x, y), kw)))
        bad = ""
        if status != "ok":
            counts["undefined"] += 1
            if not same_as_stock:
                bad = f"oracle {status} but replacement differs from stock"
        else:
            if what == "correlation":
                stock_right = st == "value" and math.isfinite(sv) and abs(sv - ov) <= _TOL / 2
                stock_wrong = not (st == "value" and math.isfinite(sv) and abs(sv - ov) <= 2 * _TOL)
                repl_exact = rt == "value" and type(rv) is float and rv.hex() == ov.hex()
            else:
                fs, fb, Fs, Fb, V, mx, my = ov

                def close(v, tol):                      # relative, on the exact (unrounded) values
                    if not (math.isfinite(v.slope) and math.isfinite(v.intercept)):
                        return False
                    t = Fraction(tol)
                    return (abs(Fraction(v.slope) - Fs) <= t * abs(Fs) and
                            abs(Fraction(v.intercept) - Fb) <= t * abs(Fb))
                stock_right = st == "value" and close(sv, _TOL / 2)
                stock_wrong = not (st == "value" and close(sv, 2 * _TOL))
                repl_exact = rt == "value" and rv.slope.hex() == fs.hex() and rv.intercept.hex() == fb.hex()
            counts["stock_right"] += stock_right
            counts["zone_wrong"] += zone and stock_wrong
            if stock_right and not same_as_stock:
                bad = "stock agrees with the oracle but the replacement differs from stock"
            elif zone and stock_wrong and not repl_exact:
                bad = "overflow/underflow case where stock is wrong, but the replacement is not the exact answer"
            elif not same_as_stock and not repl_exact:
                bad = "replacement differs from stock but is not the correctly rounded exact answer"
            if not same_as_stock and not bad:
                counts["fixed"] += 1
            if not zone and not stock_right and same_as_stock:
                counts["left"] += 1             # stock inexact for another reason (rounded mean), not claimed
        counts["identical"] += same_as_stock
        if bad:
            counts["bad"] += 1
            if not first_bad:
                first_bad = f"case {i} ({bad}): x={x!r} y={y!r} kw={kw} stock={sv!r} repl={rv!r} oracle={ov!r}"
    ok = counts["bad"] == 0 and counts["cases"] >= 2000 and counts["fixed"] >= 200
    detail = (f"{me}; fuzz seed {seed}: {counts['cases']} cases vs an exact Fraction/decimal oracle: identical to "
              f"stock on all {counts['stock_right']} where stock is within 5e-13 of the oracle and on all "
              f"{counts['undefined']} exactly constant/out-of-range ones (regression: slope and intercept each "
              f"relative); the correctly rounded exact answer on all "
              f"{counts['zone_wrong']} overflow/underflow cases where stock is off by more than 2e-12 (changed answers: "
              f"{counts['fixed']}, every one the exact answer); {counts['left']} non-overflow cases where stock is "
              f"inexact (rounded mean) left as stock; failures {counts['bad']}")
    if not ok:
        detail += "; FIRST FAILURE: " + (first_bad or "too few cases or fixes")
    return CertResult(ok, detail)


def certificate_correlation(n_cases: int = 6000, seed: int = 20261207) -> CertResult:
    return _cert("correlation", n_cases, seed)


def certificate_linear_regression(n_cases: int = 6000, seed: int = 20261208) -> CertResult:
    return _cert("linear_regression", n_cases, seed)


# ----------------------------------------------------------------------------------------------- bench
def _bench_data(n, seed):
    rng = random.Random(seed)
    x = [rng.gauss(0, 1) for _ in range(n)]
    y = [0.7 * v + rng.gauss(0, 1) for v in x]
    return x, y


def _bench_common():
    """Workloads both functions share: (label, args, kwargs)."""
    x3, y3 = [1.0, 2.0, 3.5], [2.0, 1.0, 4.0]
    x, y = _bench_data(1000, 7)
    xl, yl = _bench_data(100000, 100000)
    nan_x = x[:-1] + [float("nan")]
    big_int = [2 ** 60 + i * 3 for i in range(1000)]
    return [
        ("tiny: 3 points (stock right)", (x3, y3), {}),
        ("ordinary: 1000 normal points (stock right)", (x, y), {}),
        ("large: 100000 normal points (stock right)", (xl, yl), {}),
        ("overflow: 1000 points, x scaled by 1e200 (stock wrong)", ([v * 1e200 for v in x], y), {}),
        ("inf/nan: 1000 points, one nan (stock's answer through the replacement)", (nan_x, y), {}),
        ("ints above 2**53: 1000 points (stock's answer through the replacement)", (big_int, y), {}),
    ]


def bench_correlation():
    x, y = _bench_data(1000, 7)
    return [(lb.replace(": ", ": correlation, ", 1), a, k) for lb, a, k in _bench_common()] + [
        ("underflow: correlation, 1000 points, x scaled by 1e-158 (exact check)",
         ([v * 1e-158 for v in x], y), {}),
        ("falls back: correlation, 1000 points, method='ranked' (guard says no)", (x, y), {"method": "ranked"}),
    ]


def bench_linear_regression():
    P = {"proportional": True}
    x, y = _bench_data(1000, 7)
    x3, y3 = [1.0, 2.0, 3.5], [2.0, 1.0, 4.0]
    a = 1.4142e-162
    sym = [float(i) for i in range(-500, 501)]
    out = [(lb.replace(": ", ": linear_regression, ", 1), a_, k) for lb, a_, k in _bench_common()]
    return out + [
        ("tiny proportional: 3 points (stock right)", (x3, y3), P),
        ("ordinary proportional: 1000 normal points (stock right)", (x, y), P),
        ("overflow proportional: 1000 points, x scaled by 1e200 (stock wrong)", ([v * 1e200 for v in x], y), P),
        ("inf/nan proportional: 1000 points, one nan (stock's answer)", (x[:-1] + [float("nan")], y), P),
        ("y spread above 1e150: 1000 points (stock right, exact check)", (x, [v * 1e160 for v in y]), {}),
        ("constant y: 1000 points (exact check)", (x, [2.5] * 1000), {}),
        ("constant y: 3 points (exact check)", (x3, [2.5] * 3), {}),
        ("sxy underflow: 102 points, x=[1,0]+[a]*100 (stock slope 0.0)",
         ([1.0, 0.0] + [a] * 100, [0.0, 1.0] + [a] * 100), P),
        ("sxy exactly zero: 1001 points, y = x**2 (stock right, exact check)", (sym, [v * v for v in sym]), {}),
        ("falls back: linear_regression, 1000 points, proportional=1 (guard says no)", (x, y), {"proportional": 1}),
    ]


# ----------------------------------------------------------------------------------------------- the patches
_LIMITS = ("Goes to stock: anything but two plain lists or tuples whose elements are exactly float or int "
           "(inputs that are not of exact plain types: subclasses, bool, Fraction, Decimal, numpy arrays or scalars, "
           "iterators), unequal lengths or fewer than two points, method='ranked', a proportional that is not "
           "exactly bool, and calls that do not bind to stock's signature. Data that are exactly constant, contain "
           "inf or nan or ints above 2**53, or whose exact answer is outside the float range get stock's own value "
           "or error (type, message, __context__); when stock raises, the core runs stock again and the traceback "
           "also shows this package's frames. "
           "Stays as stock: correlation keeps stock's bits where they are within 1e-12 absolute of the exact r, so "
           "for |r| below 1e-12 stock's 0.0 can be kept; linear_regression keeps stock's pair where slope and "
           "intercept are each within 1e-12 relative of the exact values (a kept zero slope can be -0.0). Stock's inaccuracy from a rounded mean on ordinary-range data (cancellation) "
           "is not fixed. Every replaced call does more work than stock; run knownwrong bench. "
           "A name bound by 'from statistics import correlation' before enable() keeps stock. "
           "Pinned to CPython 3.13.15 and its python313.dll (distribution 'python': the interpreter and its "
           "standard library).")

# Target pins required by the core's hardened identity rule (the target's source text AND its code object),
# recorded on 7 Dec 2026 with core.target_pins() on this PC (CPython 3.13.15). The patch's own pins are unchanged.
PINS_CORR["3.13.15"].update({   # py-statistics-correlation: CPython 3.13.15, target kind: function
    "target function source text (inspect.getsource)":
        "2b3672970bf815b979e53f7f4cf707d91bdbf4247ccd5ef868b39a907b37047c",
    "target function code object, defaults, closure (cpython-313)":
        "9345a2e5271bd09a3fc6ea800288348f2df21efa6cbcddc73dad08a497afe615",
})
PINS_LR["3.13.15"].update({   # py-statistics-linear-regression: CPython 3.13.15, target kind: function
    "target function source text (inspect.getsource)":
        "a4ed9789ca6d3c71756059b16e572075af345f359e7b72c6ebbaa7a45ee5c933",
    "target function code object, defaults, closure (cpython-313)":
        "6052b16a3d3b4f22e12b9aeb9111cf53d4a6b1b4fd72bf2ad96ae6e385da3f72",
})

PATCH = Patch(
    id="py-statistics-correlation",
    kind=WRONG_ANSWER_FIXED,
    module="statistics",
    qualname="correlation",
    distribution="python",
    pins=PINS_CORR,
    pin_values=pin_values,
    guard=guard_correlation,
    replacement=correlation_replacement,
    certificate=certificate_correlation,
    equal=equal_correlation,
    claim=("statistics.correlation returns 0.0, nan, an imprecise r or a spurious 'constant input' error when the "
           "sums of squared deviations overflow or underflow, and raises OverflowError for values near 1.8e308. For "
           "plain lists or tuples of float, or int of at most 2**53 in size, it then returns the correctly rounded exact r (an exact zero as +0.0), "
           "or stock's bits where those are within 1e-12 absolute of it."),
    limits=_LIMITS,
    cert_test="tests/test_patch_py_statistics_correlation.py",
    notes=("py-statistics-linear-regression (same file) fixes statistics.linear_regression. The certificate runs "
           "its cases through the enabled wrapper, so during enable() the patch is briefly on before its "
           "certificate has passed."),
    bench=bench_correlation,
    verify_quote="For two plain lists or tuples of finite floats, or ints up to 2**53, statistics.correlation and linear_regression give the correctly rounded exact answer where stock fails because sums of squares overflow or underflow, a mean, sxy, the slope or slope*xbar underflows, or fsum overflows. Elsewhere they keep stock's own value or error, and its bits wherever stock is within 1e-12.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
)

PATCH_LINEAR_REGRESSION = Patch(
    id="py-statistics-linear-regression",
    kind=WRONG_ANSWER_FIXED,
    module="statistics",
    qualname="linear_regression",
    distribution="python",
    pins=PINS_LR,
    pin_values=pin_values,
    guard=guard_linear_regression,
    replacement=linear_regression_replacement,
    certificate=certificate_linear_regression,
    equal=equal_linear_regression,
    claim=("statistics.linear_regression returns a wrong slope or intercept (0.0, nan, a lost or wrong-signed "
           "value) or a spurious 'x is constant' error when the sums of squares overflow or underflow, or when sxy, "
           "the slope, a mean or slope*xbar underflows, and raises OverflowError for values near 1.8e308. For plain lists or tuples of float, or int of at most 2**53 in size, it then returns the "
           "correctly rounded exact slope and intercept, or stock's pair where both are within 1e-12 relative."),
    limits=_LIMITS,
    cert_test="tests/test_patch_py_statistics_correlation.py",
    notes=("Defined in patches/py_statistics_correlation.py; registered by the one-line file "
           "patches/py_statistics_linear_regression.py. The certificate runs its cases through the enabled wrapper, "
           "so during enable() the patch is briefly on before its certificate has passed."),
    bench=bench_linear_regression,
    verify_quote="For two plain lists or tuples of finite floats, or ints up to 2**53, statistics.correlation and linear_regression give the correctly rounded exact answer where stock fails because sums of squares overflow or underflow, a mean, sxy, the slope or slope*xbar underflows, or fsum overflows. Elsewhere they keep stock's own value or error, and its bits wherever stock is within 1e-12.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
)
