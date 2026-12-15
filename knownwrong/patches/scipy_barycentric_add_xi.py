"""Patch: scipy.interpolate.BarycentricInterpolator.add_xi leaves a wrong (or NaN) interpolant.

Kind WRONG_ANSWER_FIXED. Example: data of x^2 at 0, 1, then add_xi([2], [4]) gives b(1.5) = -3.0; the exact Lagrange
interpolant (computed in fractions) is 2.25, and the constructor on the same three points gives 2.25.

THE CAUSE (scipy 1.18.1, scipy/interpolate/_polyint.py). The constructor computes the weights with the right sign,
w_i = 1 / prod_k C*(x_i - x_k), but add_xi still uses the reversed differences of the older code: it multiplies each
existing reciprocal weight by C*(x_j - x_i) and builds each new one from C*(x_k - x_j), so after adding m points to n the
old block carries the sign s*(-1)^m (s = the current global sign of the weights) and the new block (-1)^(n+m-1).
The two blocks disagree whenever s != (-1)^(n-1) (for a freshly built interpolator: whenever n is even), and with one
starting point the capacity C = 4/(max(xi) - min(xi)) is 4/0 = inf, so every weight becomes 0 and the value NaN.

THE FIX. Call the stock add_xi unchanged, then negate the weights of the new block when the stock signs disagree
(s read from the weight of the largest node, whose true sign is +); with one starting point first set the capacity to
4/(max - min) of all points, as the constructor would. Where stock's resulting weights are sign-consistent nothing is
changed: same object, same arrays bit for bit, same exceptions and warnings (stock itself raises them). Where stock's
weights are broken but its values happen to be right (constant y: any weights reproduce a constant) the weights are
corrected, so wi and the last bits of the values differ from stock.

THE GUARD decides from exact types first (core.exact_type / core.all_exact): xi must be a plain list/tuple of
float, numpy float64 or int up to 2**53 in magnitude, or an exact 1-D ndarray of a listed real dtype; yi must be an
exact ndarray or a plain (nested) list/tuple of float, numpy float64, complex or int up to 2**53. Only then are they
converted with numpy; anything else goes to stock. It also sends to stock every call whose capacity-scaled products
C*(x_j - x_k) could leave the normal float64 range (checked from their log2 magnitudes), every call after which some
weight divided by the span of all nodes would fall below 2**-962, a one-point start whose 4/(max - min) is not
finite, objects whose y values are not float/complex/integer numbers, and objects whose weights are read-only.

STOCK INSIDE THE REPLACEMENT. Stock add_xi rebinds yi, xi and n, then inverts wi in place, so on read-only weights it
fails after changing the object; the guard refuses read-only weights and checks the shapes and types of xi and yi
for that reason. If stock raises inside the replacement all the same, the replacement first puts back the object's
xi, yi, n, wi (the array and its contents), capacity and derivative caches as they were before the call, then lets
stock's exception propagate; the core's second stock run then starts from the object as the caller passed it.
The replacement reaches stock through core.stock_callable(PATCH id), never by looking add_xi up on the class.
Shadow mode: stock has already added the points when the replacement would run, so the guard refuses and the
replacement raises without touching the object while core.in_shadow() is True.
"""
from __future__ import annotations

import math

from .. import core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source

PID = "scipy-barycentric-add-xi"
_INT_EXACT = 2 ** 53          # Python ints in xi must be exact as float64
_XI_DTYPES = ("float64", "float32", "float16", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32")


def _cls():
    from scipy.interpolate._polyint import BarycentricInterpolator
    return BarycentricInterpolator


def _stock():
    """The stock add_xi. While the patch is installed (enabled or shadow): the callable the core captured at install
    (core.stock_callable), never a lookup on the class, which another wrapper put on top later would answer with a
    call back into this patch. Not installed (the certificate runs before install): the class's own add_xi."""
    s = core.stock_callable(PID)
    if s is not None:
        return s
    f = _cls().__dict__["add_xi"]
    return getattr(f, "__forge_stock__", f)


def _shadowed() -> bool:
    """True when this patch is installed in shadow mode (stock has already run when the guard is asked)."""
    a = core._ACTIVE.get(PID)
    if a is not None and str(getattr(a.wrapper, "__forge_layer__", "")).endswith(":shadow"):
        return True
    return str(getattr(_cls().__dict__.get("add_xi"), "__forge_layer__", "")).endswith(":shadow")


# ------------------------------------------------------------------------------------------------ pins
def pin_values(stock) -> dict:
    B = _cls()
    return {
        "BarycentricInterpolator.add_xi (inspect.getsource)": sha256_source(stock),
        "BarycentricInterpolator.__init__ (inspect.getsource; weight scaling and capacity)":
            sha256_source(B.__dict__["__init__"]),
    }


# proven on scipy 1.18.1 (pure Python, no compiled code involved in add_xi or the weight computation)
PINS = {
    "1.18.1": {
        "BarycentricInterpolator.add_xi (inspect.getsource)":
            "b564d0ecb89bffdadd05013f9c977f06b800257a0463c1961f398195f1171625",
        "BarycentricInterpolator.__init__ (inspect.getsource; weight scaling and capacity)":
            "bfc8b4471a296c6796c577812e9b2ae9cfe3d2bcc3771ac5f7d6db6398b4775e",
    }
}


# ------------------------------------------------------------------------------------------------ guard
def _new_x(xi):
    """xi as a float64 1-D array if it is a type the proof covers (a plain list/tuple whose items are exactly float,
    numpy float64 or int of magnitude up to 2**53; an exact 1-D numpy ndarray of a listed real dtype), else None.
    Types are tested by identity first (core.exact_type / core.all_exact): no code of the caller runs."""
    import numpy as np
    if core.all_exact(xi, float, np.float64, int):
        for e in xi:
            if core.exact_type(e, int) and not -_INT_EXACT <= e <= _INT_EXACT:
                return None
        return np.array(xi, dtype=np.float64)
    if core.exact_type(xi, np.ndarray) and xi.ndim == 1 and xi.dtype.name in _XI_DTYPES:
        return xi.astype(np.float64)
    return None


_Y_DEPTH = 32                 # nesting depth a numpy array can have (numpy's limit is 64; deeper: stock)


def _plain_y(yi, depth=0) -> bool:
    """True when yi is an exact numpy ndarray, or a plain list/tuple (nested to any depth up to _Y_DEPTH) whose
    items are exactly float, numpy float64, complex or int of magnitude up to 2**53. Decided from exact types alone,
    before np.asarray ever sees yi, so converting it runs no code of the caller."""
    import numpy as np
    if depth == 0 and core.exact_type(yi, np.ndarray):
        return True
    if not core.exact_type(yi, list, tuple) or depth >= _Y_DEPTH:
        return False
    for e in yi:
        if core.exact_type(e, float, np.float64, complex):
            continue
        if core.exact_type(e, int):
            if -_INT_EXACT <= e <= _INT_EXACT:
                continue
            return False
        if core.exact_type(e, list, tuple) and _plain_y(e, depth + 1):
            continue
        return False
    return True


_LOG2_LIMIT = 1000.0          # every partial product stock forms must stay within [2**-1000, 2**1000] (normal range)


def _one_point_capacity(X, a):
    """The capacity 4/(max - min) of all points, as the constructor would set it (used with one starting point)."""
    import numpy as np
    allx = np.concatenate((X, a))
    with np.errstate(all="ignore"):
        return 4.0 / (np.max(allx) - np.min(allx))


def _products_in_range(X, W, a, C) -> bool:
    """True when every product stock's add_xi forms stays in the normal float64 range. Stock multiplies the
    reciprocal 1/w_i of each old weight by C*(x_j - x_i) for every new x_j, and builds each new reciprocal from the
    factors C*(x_k - x_j) over all other nodes. Any partial product of a set of factors (in any order) lies between
    2**(sum of the negative log2 factors) and 2**(sum of the positive ones), so bounding those two sums per node
    bounds every intermediate value stock computes. The factors are formed with the same float operations as stock."""
    import numpy as np
    n, m = X.shape[0], a.shape[0]
    allx = np.concatenate((X, a))
    lim = _LOG2_LIMIT
    with np.errstate(all="ignore"):
        F = np.abs(C * (a[:, None] - allx[None, :]))                # (m, n+m): |factor| of new row j vs node k
        if m == 1:
            F[0, n] = 1.0                                            # a node is not its own factor
        else:
            F[np.arange(m), n + np.arange(m)] = 1.0
        aw = np.abs(W)
        fmin, fmax, wmin, wmax = float(F.min()), float(F.max()), float(aw.min()), float(aw.max())
        # fast sufficient test: every node has at most n+m-1 factors, all within [fmin, fmax]
        if 0.0 < fmin and fmax < math.inf and 0.0 < wmin and wmax < math.inf:
            k = n + m - 1
            hi = max(0.0, -math.log2(wmin)) + k * max(0.0, math.log2(fmax))
            lo = min(0.0, -math.log2(wmax)) + k * min(0.0, math.log2(fmin))
            if hi <= lim and lo >= -lim:
                return True
        L = np.log2(F)
        lw = -np.log2(aw)                                            # the old reciprocals stock starts from
    if not (0.0 < wmin and wmax < math.inf) or math.isnan(float(L.sum())):
        return False
    if m == 1:  # one new node: each old reciprocal is multiplied once, the new one is a single reduce
        v = L[0, :n] + lw
        S, A = float(L.sum()), float(np.abs(L).sum())
        return bool(abs(-math.log2(wmin)) <= lim and abs(-math.log2(wmax)) <= lim
                    and float(v.max()) <= lim and float(v.min()) >= -lim and (S + A) / 2 <= lim and (S - A) / 2 >= -lim)
    pos = np.maximum(L, 0.0)
    neg = np.minimum(L, 0.0)
    old_pos = pos[:, :n].sum(axis=0) + np.maximum(lw, 0.0)
    old_neg = neg[:, :n].sum(axis=0) + np.minimum(lw, 0.0)
    new_pos = pos.sum(axis=1)
    new_neg = neg.sum(axis=1)
    return bool(np.all(old_pos <= lim) and np.all(old_neg >= -lim) and np.all(new_pos <= lim)
                and np.all(new_neg >= -lim))


_TERM_FLOOR = -962.0   # -1022 + 60: evaluation terms w_i/(t - x_i), t within the span, stay 60 bits above subnormal


def _terms_stay_normal(X, W, a, C) -> bool:
    """True when, after the call, every weight divided by the span of all nodes is at least 2**_TERM_FLOOR. For an
    evaluation point t within the span, |t - x_i| <= span, so every term w_i/(t - x_i) of b(t) is then a normal
    float64 with a 60-bit margin. The final log2|w| are the exact sums stock's products give: old node i,
    log2|w_i| - sum_j log2|C*(x_j - x_i)|; new node j, -sum_k log2|C*(x_k - x_j)| over all other nodes k."""
    import numpy as np
    n, m = X.shape[0], a.shape[0]
    allx = np.concatenate((X, a))
    with np.errstate(all="ignore"):
        F = np.abs(C * (a[:, None] - allx[None, :]))
        F[np.arange(m), n + np.arange(m)] = 1.0                      # a node is not its own factor
        L = np.log2(F)
        lw_old = np.log2(np.abs(W)) - L[:, :n].sum(axis=0)
        lw_new = -L.sum(axis=1)
        lo = float(min(lw_old.min(), lw_new.min()))
        ls = float(np.log2(np.max(allx) - np.min(allx)))
    return bool(math.isfinite(lo) and math.isfinite(ls) and lo - ls >= _TERM_FLOOR)


def _guard(self, xi, yi):
    import numpy as np
    d = self.__dict__
    X, W, n = d.get("xi"), d.get("wi"), d.get("n")
    if "_inv_capacity" not in d:
        return False, "weights were given by the caller (wi=...): no capacity, stock behaviour kept"
    C = d["_inv_capacity"]
    if not (type(X) is np.ndarray and type(W) is np.ndarray and X.dtype == np.float64 and W.dtype == np.float64
            and X.ndim == 1 and W.ndim == 1 and X.shape == W.shape and type(n) is int and n == X.shape[0] >= 1):
        return False, "interpolator state is not float64 xi/wi of matching length"
    if not W.flags.writeable:
        return False, "weights are read-only (stock changes xi, yi and n before it fails on them)"
    Y = d.get("yi")
    if Y is not None and not (type(Y) is np.ndarray and Y.ndim == 2 and Y.shape[0] == n):
        return False, "interpolator y values are not in the shape the constructor makes"
    if Y is not None and Y.dtype.kind not in "fciu":
        return False, "interpolator y values are not float, complex or integer numbers (object/bool/str y: stock)"
    if not core.exact_type(C, float, np.float64) or math.isnan(C) or C <= 0:
        return False, "capacity is not a positive number"
    if math.isinf(C) and not (n == 1 and abs(float(W[0])) == 1.0):
        return False, "infinite capacity with more than one point or a rescaled weight"
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(W)) and np.all(W != 0)):
        return False, "existing nodes or weights are not finite and non-zero"
    order = np.argsort(X, kind="stable")
    xs = X[order]
    if n > 1 and not np.all(xs[1:] > xs[:-1]):
        return False, "existing nodes are not distinct"
    sb = np.signbit(W[order])
    if n > 1 and not np.all(sb[1:] != sb[:-1]):
        return False, ("existing weights do not alternate in sign along x (overwritten, or already broken by an "
                       "unpatched add_xi); nothing to prove, stock kept")
    a = _new_x(xi)
    if a is None:
        return False, "xi is not a 1-D list/tuple of int/float or a plain real numpy array"
    m = a.shape[0]
    if m == 0:
        return False, "nothing added"
    if not np.all(np.isfinite(a)):
        return False, "new nodes are not finite"
    sa = np.sort(np.concatenate((X, a)))
    if not np.all(sa[1:] > sa[:-1]):
        return False, "new nodes repeat each other or an existing node (stock returns inf weights; not fixed here)"
    if math.isinf(C):
        C = _one_point_capacity(X, a)
        if not (math.isfinite(C) and C > 0):
            return False, "one starting point and 4/(max - min) of all points is not a finite positive number"
    if not _products_in_range(X, W, a, C):
        return False, ("the capacity-scaled products C*(x_j - x_k) would overflow or underflow (stock loses those "
                       "weights; not covered by the proof)")
    if not _terms_stay_normal(X, W, a, C):
        return False, ("weights would be too small for the span of the nodes (start nodes clustered far below the "
                       "later ones): evaluation would underflow; not covered by the proof")
    if yi is None:
        if Y is not None:
            return False, "no yi for an interpolator that has y values (stock raises its own error)"
    else:
        if Y is None:
            return False, "yi given for an interpolator without y values (stock raises its own error)"
        if not _plain_y(yi):
            return False, ("yi is not an exact numpy ndarray or a plain list/tuple of float, numpy float64, complex "
                           "or int up to 2**53 (other types: stock, so no code of the caller runs twice)")
        yy = np.asarray(yi)
        ax = getattr(self, "_y_axis", None)
        if (yy.dtype.kind not in "fiuc" or type(ax) is not int or not 0 <= ax < yy.ndim
                or yy.shape[ax] != m):
            return False, "yi does not hold one row of real/complex numbers per new node"
        extra = getattr(self, "_y_extra_shape", None)      # a slot of _Interpolator1D, not in __dict__
        if type(extra) is not tuple or yy.shape[:ax] + yy.shape[ax + 1:] != extra:
            return False, "yi rows do not have the shape of the existing y values (stock raises its own error)"
    return True, ""


def guard(self, xi, yi=None, *args, **kwargs):
    """Never raises: any exception inside sends the call to stock with reason 'guard error: ...'."""
    try:
        if args or kwargs:       # unreachable through the core (such calls do not bind); kept for direct calls
            return False, "extra arguments"
        B = _cls()
        if type(self) is not B:
            return False, "not exactly BarycentricInterpolator (subclasses go to stock)"
        if _shadowed():
            return False, "shadow mode: add_xi changes the interpolator in place, so it is not run a second time"
        return _guard(self, xi, yi)
    except Exception as e:  # anything odd: stock decides
        try:
            msg = f"{type(e).__name__}: {e}"
        except Exception:
            msg = "unprintable exception"
        return False, f"guard error: {msg}"


# ------------------------------------------------------------------------------------------------ replacement
_STATE = ("xi", "yi", "n", "wi", "_inv_capacity", "_diff_cij", "_diff_baryint")   # what stock add_xi sets


def replacement(self, xi, yi=None):
    import numpy as np
    if core.in_shadow():     # stock has already added these points to self: never add them a second time
        raise RuntimeError("scipy-barycentric-add-xi: not run in shadow mode (add_xi changes its object in place)")
    stock = _stock()
    old_n = self.n
    W = self.wi
    top = int(np.argmax(self.xi))                    # the largest node: its true weight is positive
    s_negative = bool(np.signbit(W[top]))
    # stock's new block is right iff the current global sign s equals (-1)^(old_n - 1)
    flip = s_negative != ((old_n - 1) % 2 == 1)
    d = self.__dict__
    saved = {k: d[k] for k in _STATE if k in d}      # stock rebinds these; wi is also inverted in place
    w_contents = W.copy()
    try:
        if math.isinf(self._inv_capacity):           # one starting point: capacity 4/0 = inf in the constructor
            self._inv_capacity = _one_point_capacity(self.xi, _new_x(xi))   # finite and > 0: the guard checked
        out = stock(self, xi, yi)
    except BaseException:                            # put the object back as the caller passed it, then re-raise
        for k in _STATE:
            if k in saved:
                d[k] = saved[k]
            else:
                d.pop(k, None)
        if W.flags.writeable:
            W[...] = w_contents
        raise
    if flip:
        np.negative(self.wi[old_n:], out=self.wi[old_n:])
    return out


# ------------------------------------------------------------------------------------------------ equal
def weights_consistent(b) -> bool:
    """True when b.wi alternates in sign along sorted b.xi (a valid set of barycentric weights up to scale)."""
    import numpy as np
    W = np.asarray(b.wi)
    if W.size <= 1:
        return bool(W.size == 0 or (np.isfinite(W[0]) and W[0] != 0))
    sb = np.signbit(W[np.argsort(b.xi, kind="stable")])
    return bool(np.all(np.isfinite(W)) and np.all(W != 0) and np.all(sb[1:] != sb[:-1]))


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: add_xi returns None; the call is 'the same' when the interpolator ends with consistent weights
    (then stock and replacement leave identical state). Shadow mode never runs the replacement for this target: the
    guard refuses in shadow mode (and stock has already added the nodes, which then repeat), and the replacement
    raises without touching the object while core.in_shadow() is True. For a bench workload (_FreshCall) the
    stock copy and the enabled copy must end in the same state."""
    if isinstance(args, _FreshCall):
        return args.first is not None and _same_state(args.first, args.last)
    if stock_out is not None or new_out is not None:
        return False
    return weights_consistent(args[0]) if args else False


# ------------------------------------------------------------------------------------------------ certificate
def exact_values(xs, Y, ts):
    """Exact values at ts of the polynomial through (xs, Y[:, c]) for every column c, in fractions of the float
    inputs: exact weights w_i = 1/prod_(j!=i)(x_i - x_j), then the barycentric formula, which is an identity for
    the interpolating polynomial in exact arithmetic. Returns a list (per t) of lists (per column) of Fractions."""
    from fractions import Fraction as Fr
    X = [Fr(float(v)) for v in xs]
    cols = [[Fr(float(v)) for v in col] for col in Y]
    w = []
    for i, xi in enumerate(X):
        p = Fr(1)
        for j, xj in enumerate(X):
            if j != i:
                p *= xi - xj
        w.append(1 / p)
    out = []
    for t in ts:
        T = Fr(float(t))
        a = [wi / (T - xi) for wi, xi in zip(w, X)]
        den = sum(a)
        out.append([sum(ai * yi for ai, yi in zip(a, col)) / den for col in cols])
    return out


def exact_lagrange(xs, ys, t):
    """Exact value at t of the polynomial through (xs, ys)."""
    return exact_values(xs, [list(ys)], [t])[0][0]


def lagrange_size(xs, Y, t):
    """(sum_i |l_i(t)| |y_ic| per column, lebesgue function sum_i |l_i(t)|), in floats."""
    import numpy as np
    x = np.asarray(xs, dtype=float)
    D = x[:, None] - x[None, :]
    np.fill_diagonal(D, 1.0)
    N = np.broadcast_to(t - x, D.shape).copy()
    np.fill_diagonal(N, 1.0)
    L = np.abs(np.prod(N / D, axis=1))
    return [float(L @ np.abs(np.asarray(col, dtype=float))) for col in Y], float(L.sum())


def rounding_bound(n, size_c, lam, value):
    """Generous rounding bound of the second barycentric formula with weights that carry relative errors of order
    n*eps (Higham, IMA J. Numer. Anal. 24 (2004), thm 3.1, extended by the weight errors): 10*(3n+4)*eps*
    (sum|l_i y_i| + lambda(t)*|p(t)|). A wrong weight sign moves the value by about |p(t)|, far above this."""
    return 10 * (3 * n + 4) * 2.220446049250313e-16 * (size_c + lam * abs(value))


MINIMAL_EXAMPLE = dict(x0=[0.0, 1.0], y0=[0.0, 1.0], x_add=[2.0], y_add=[4.0], at=1.5, stock=-3.0)


def _same_state(a, b) -> bool:
    import numpy as np

    def bits(v):
        return None if v is None else (v.dtype.str, v.shape, np.ascontiguousarray(v).tobytes())
    return (bits(a.xi) == bits(b.xi) and bits(a.wi) == bits(b.wi) and bits(a.yi) == bits(b.yi) and a.n == b.n
            and a._inv_capacity == b._inv_capacity and a.dtype == b.dtype)


def _case(rng, k):
    """One seeded fuzz case: start nodes, list of (new x, new y) blocks, y columns, axis, eval points."""
    import numpy as np
    n0 = int(rng.integers(1, 9))
    blocks = [int(rng.integers(1, 4)) for _ in range(int(rng.integers(1, 4)))]
    tot = n0 + sum(blocks)
    if k % 3 == 0:                                    # random floats
        x = rng.uniform(-3, 3, tot)
        for _ in range(20):                           # keep nodes at least 0.05 apart (no near-coincident nodes)
            if tot < 2 or np.min(np.diff(np.sort(x))) >= 0.05:
                break
            x = rng.uniform(-3, 3, tot)
    else:                                             # dyadic grid (exact, cheap fractions; ties impossible)
        x = rng.choice(np.arange(-40, 41), tot, replace=False) / 8.0
    if np.unique(x).size != tot or (tot > 1 and np.min(np.diff(np.sort(x))) < 0.05):
        x = np.linspace(-2, 2, tot)[rng.permutation(tot)]
    r = 1 + (k % 4 == 1)
    y = np.round(rng.standard_normal((tot, r)) * 64) / 16 if k % 3 else rng.standard_normal((tot, r))
    y[0, :] += 1.0
    if k % 7 == 5:                                    # constant data: any weights reproduce it (stock right by luck)
        y[:, :] = 0.75
    lo, hi = x.min(), x.max()
    ts = rng.uniform(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 3)
    return n0, blocks, x, y, ts


def certificate(n_cases: int = 2400, seed: int = 20261207) -> CertResult:
    """Runs through the real enabled wrapper (core.enabled(PID, certify=False); the public b.add_xi):
    (1) the minimal example: stock -3.0, exact 9/4, enabled 2.25; (2) seeded fuzz of n_cases add_xi chains
    (1-8 start points, 1-3 calls of 1-3 points, 1 or 2 y columns, with and without y, floats and dyadic grids):
    every call replaced, result equal to the exact Lagrange value; where stock's weights are sign-consistent the
    state and values are bit-identical; stock must be wrong on some cases; (3) inputs outside the proof go to stock
    and in-range neighbours come out right (see _broken_cases)."""
    if _shadowed():
        return CertResult(False, "this patch is in shadow mode: the certificate runs only through the enabled wrapper")
    with core.enabled(PID, certify=False):
        if PID not in core._ACTIVE:
            return CertResult(False, "the enabled wrapper could not be installed for the certificate")
        return _certificate_body(n_cases, seed)


def _replaced() -> int:
    return core.stats(PID)["replaced"]


def _certificate_body(n_cases, seed) -> CertResult:
    import warnings
    import numpy as np
    B = _cls()
    stock = _stock()
    ex = MINIMAL_EXAMPLE
    bs = B(ex["x0"], ex["y0"], rng=1)
    stock(bs, ex["x_add"], ex["y_add"])
    s_val = float(bs(ex["at"]))
    br = B(ex["x0"], ex["y0"], rng=1)
    r0 = _replaced()
    br.add_xi(ex["x_add"], ex["y_add"])
    if _replaced() != r0 + 1:
        return CertResult(False, f"guard refused the minimal example: {guard(br, ex['x_add'], ex['y_add'])[1]}")
    r_val = float(br(ex["at"]))
    exact = exact_lagrange(ex["x0"] + ex["x_add"], ex["y0"] + ex["y_add"], ex["at"])
    sz, lam = lagrange_size(ex["x0"] + ex["x_add"], [ex["y0"] + ex["y_add"]], ex["at"])
    tol = rounding_bound(3, sz[0], lam, 2.25)
    if not (abs(s_val - ex["stock"]) <= tol and abs(s_val - float(exact)) > 1.0 and float(exact) == 2.25
            and abs(r_val - float(exact)) <= tol):
        return CertResult(False, f"minimal example: stock {s_val}, replacement {r_val}, exact {exact}")

    rng = np.random.default_rng(seed)
    bad_new = stock_wrong = stock_right = not_identical = refused = lucky = 0
    first_bad = ""
    for k in range(n_cases):
        n0, blocks, x, y, ts = _case(rng, k)
        with_y = (k % 5 != 3)
        cols = y[:, 0] if (y.shape[1] == 1 and k % 2) else y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # stock's own 4/0 warning for one starting point
            bs = B(x[:n0], cols[:n0] if with_y else None, rng=k)
            br = B(x[:n0], cols[:n0] if with_y else None, rng=k)
        i = n0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # stock's NaN evaluation after a one-point start
            for m in blocks:
                nx = x[i:i + m] if k % 2 else [float(v) for v in x[i:i + m]]
                ny = (cols[i:i + m] if with_y else None)
                stock(bs, nx, ny)
                r0 = _replaced()
                br.add_xi(nx, ny)
                if _replaced() != r0 + 1:
                    refused += 1
                    first_bad = first_bad or f"case {k}: the enabled wrapper sent a call to stock"
                    break
                i += m
            if i != x.shape[0]:
                continue
            if not with_y:
                bs.set_yi(cols)
                br.set_yi(cols)
            sv = np.asarray(bs(ts))
            rv = np.asarray(br(ts))
        cols_T = [y[:, c] for c in range(y.shape[1])]
        exact = exact_values(x, cols_T, ts)
        s_ok = r_ok = True
        for q, t in enumerate(ts):
            size, lam = lagrange_size(x, cols_T, t)
            for c in range(y.shape[1]):
                e = float(exact[q][c])
                tol = rounding_bound(x.shape[0], size[c], lam, e)
                got_r = rv[q] if cols.ndim == 1 else rv[q, c]
                got_s = sv[q] if cols.ndim == 1 else sv[q, c]
                r_ok &= bool(abs(got_r - e) <= tol)
                s_ok &= bool(abs(got_s - e) <= tol)
        if not r_ok:
            bad_new += 1
            first_bad = first_bad or f"case {k}: replacement off the exact value"
        if weights_consistent(bs):                    # stock's weights sign-consistent: must be bit-identical
            stock_right += 1
            if not (s_ok and _same_state(bs, br) and sv.tobytes() == rv.tobytes()):
                not_identical += 1
                first_bad = first_bad or f"case {k}: stock weights consistent but replacement state/values differ"
        elif s_ok:
            lucky += 1                                # stock's broken weights still give right values (constant y)
        else:
            stock_wrong += 1
    if bad_new or refused or not_identical or stock_wrong == 0 or stock_right == 0 or lucky == 0:
        return CertResult(False, f"replacement wrong {bad_new}, refused {refused}, differs where stock weights "
                                 f"consistent {not_identical}, stock wrong {stock_wrong}, stock consistent "
                                 f"{stock_right}, stock right by luck {lucky}; {first_bad}")
    ok, why = _broken_cases()
    if not ok:
        return CertResult(False, why)
    return CertResult(True, f"minimal example stock {s_val!r} vs exact 9/4 reproduced, replacement {r_val!r}; "
                            f"{n_cases} seeded "
                            f"add_xi chains: replacement = exact Lagrange value on {n_cases}/{n_cases}; stock wrong on "
                            f"{stock_wrong}; on the {stock_right} where stock's weights are sign-consistent the "
                            f"replacement is bit-identical; {lucky} where stock's broken weights still give right "
                            f"values (constant y) come out right with corrected weights; {why}")


def _state_key(b):
    """State bits of an interpolator (object-dtype arrays by value, not by pointer)."""
    import numpy as np

    def a(v):
        if v is None:
            return None
        if v.dtype == object:
            return (v.dtype.str, v.shape, repr(v.tolist()))
        return (v.dtype.str, v.shape, np.ascontiguousarray(v).tobytes())
    d = b.__dict__
    return (a(d.get("xi")), a(d.get("wi")), a(d.get("yi")), d.get("n"), repr(d.get("_inv_capacity")),
            str(b.dtype))


def _outcome(fn):
    try:
        fn()
        return None
    except Exception as e:
        return (type(e), str(e))


def _readonly_wi(b):
    b.wi.flags.writeable = False
    return b


def _frombuffer_wi(b):
    import numpy as np
    b.wi = np.frombuffer(b.wi.tobytes(), dtype=np.float64)       # read-only without touching the flag
    return b


# verify3 seed 71001 case 146: one start node, then clustered nodes, then nodes near 1e55 (y = 0.75 everywhere)
CLUSTERED_146 = [0.00011107294649019229, 0.0003870483749202135, 3.8011728645973134e-05, 2.9695800275714508e+54,
                 2.3500318337130016e+55, 2.6135956292120757e+55]


def _broken_cases():
    """Through the enabled wrapper (the caller holds core.enabled): inputs outside the proof go to stock (same
    exception, state and warnings as one stock run, nothing replaced); neighbours that stay inside the proven range
    are replaced and come out right. Returns (ok, detail)."""
    import warnings
    from fractions import Fraction as Fr
    import numpy as np
    B = _cls()
    stock = _stock()

    def mk(x0, y0, post=None, rng=1):
        def make():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                b = B(x0, y0, rng=rng)
            return post(b) if post else b
        return make
    to_stock = [  # (maker, new x, new y)
        (mk([0.0, 1e-200], [0.0, 1.0]), [1.0], [5.0]),                    # capacity products overflow
        (mk([0.0, 1e-200, 3e-200], [0.0, 1.0, 2.0]), [1.0], [5.0]),
        (mk([0.0], [1.0]), [1e-310], [2.0]),                               # one point, 4/(max-min) = inf
        (mk([0.0], [1.0]), [2e-309], [2.0]),
        (mk([0.0, 1e200], [0.0, 1.0]), [1.0, 2.0], [2.0, 3.0]),            # capacity products underflow
        (mk([0.0, 1.0], [Fr(0), Fr(1)]), [2.0], [4.0]),                    # object-dtype y values
        (mk([0.0, 1.0], [0.0, 1.0], _readonly_wi), [2.0], [4.0]),          # read-only wi: stock fails mid-way
        (mk([0.0], [1.0], _readonly_wi), [2.0], [4.0]),
        (mk([0.0, 1.0], None, _readonly_wi), [2.0], None),
        (mk([0.0, 1.0], [0.0, 1.0], _frombuffer_wi), [2.0], [4.0]),
        (mk([0.0, 1.0], [0.0, 1.0]), np.array([2], dtype=np.uint64), [4.0]),   # xi dtype not listed
        (mk([0.0, 1.0], [0.0, 1.0]), [2 ** 60], [4.0]),                         # int above 2**53 in xi
        (mk([0.0, 1.0], [0.0, 1.0]), [2.0], [2 ** 60]),                         # int above 2**53 in yi
        (mk([0.0, 1.0], [0.0, 1.0]), [2.0], [np.float32(4.0)]),                 # yi item not of a listed type
    ]
    for k, (make, nx, ny) in enumerate(to_stock):
        b, twin = make(), make()
        r0 = _replaced()
        with warnings.catch_warnings(record=True) as w1:
            warnings.simplefilter("always")
            got = _outcome(lambda: b.add_xi(nx, ny))
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always")
            want = _outcome(lambda: stock(twin, nx, ny))
        if _replaced() != r0:
            return False, f"broken case {k} (+ {nx}) was replaced, not sent to stock"
        if got != want or _state_key(b) != _state_key(twin) or [str(x.message) for x in w1] != [str(x.message)
                                                                                                for x in w2]:
            return False, f"broken case {k} (+ {nx}): enabled differs from one stock run ({got} vs {want})"
    # clustered starts through the public call: the early calls are replaced, the last one goes to stock
    chains = [(CLUSTERED_146, [0.75] * 6, 1, ((1, 2), (2, 4), (4, 6))),            # verify3 seed 71001 case 146
              ([0.0, 1e-3, 0.4e60, 0.7e60, 1e60], [1.0] * 5, 2, ((2, 3), (3, 5)))]  # verify3 dbg_clustered family
    for c, (x, y, n0, calls) in enumerate(chains):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b, twin = B(x[:n0], y[:n0], rng=1), B(x[:n0], y[:n0], rng=1)
            r0 = _replaced()
            for lo, hi in calls[:-1]:
                b.add_xi(x[lo:hi], y[lo:hi])
                twin.add_xi(x[lo:hi], y[lo:hi])
            if _replaced() != r0 + 2 * (len(calls) - 1):
                return False, f"clustered chain {c}: the early calls were not replaced"
            lo, hi = calls[-1]
            b.add_xi(x[lo:hi], y[lo:hi])
            stock(twin, x[lo:hi], y[lo:hi])
        if _replaced() != r0 + 2 * (len(calls) - 1) or _state_key(b) != _state_key(twin):
            return False, f"clustered chain {c}: the last call was not sent to stock"
    admitted = [  # (start x, start y, new x, new y, evaluation points)
        ([0.0, 1e-100], [0.0, 1e-100], [1.0], [1.0], [0.3, 0.71]),   # wide spread, products near 2**665, f(x)=x
        ([0.0], [1.0], [1e-300], [2.0], [3e-301, 7.1e-301]),         # one point, tiny but finite capacity
        ([0.0, 1e100], [0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [0.5, 1.5]),  # clustered new nodes, products ~2**-660
        ([0.0, 1.0], [0, 1], [2.0], [4], [0.3, 1.5]),                # integer y (common: lists of ints)
        ([0.0, 1e-3], [1.0, 1.0], [0.4e50], [1.0], [0.2e50]),        # clustered start, later spread 1e50: in range
    ]
    for k, (x0, y0, nx, ny, ts) in enumerate(admitted):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = B(x0, y0, rng=k)
        r0 = _replaced()
        with warnings.catch_warnings():
            warnings.simplefilter("error")                           # no warning of the replacement's own
            b.add_xi(nx, ny)
            xs = list(x0) + list(nx)
            ys = [float(v) for v in list(y0) + list(ny)]
            got = np.asarray(b(ts), dtype=float).ravel()
        if _replaced() != r0 + 1:
            return False, f"in-range case {k} ({x0} + {nx}) refused: {guard(b, nx, ny)[1]}"
        exact = exact_values(xs, [ys], ts)
        for q, t in enumerate(ts):
            sz, lam = lagrange_size(xs, [ys], t)
            e = float(exact[q][0])
            if not (math.isfinite(got[q]) and abs(got[q] - e) <= rounding_bound(len(xs), sz[0], lam, e)):
                return False, f"in-range case {k} ({x0} + {nx}) off the exact value: {got[q]!r} vs {e!r}"
        if not weights_consistent(b):
            return False, f"in-range case {k}: weights not sign-consistent"
    return True, (f"{len(to_stock)} broken kinds and the last call of {len(chains)} clustered chains go to stock, "
                  f"{len(admitted)} in-range neighbours right")


# ------------------------------------------------------------------------------------------------ bench
class _FreshCall:
    """The arguments of one bench workload. add_xi adds its points to the object it is given, so every unpacking
    (*args) hands out a fresh copy of the interpolator: stock and enabled are timed on equal footing, copy included.
    The first copy handed out (bench times stock first) and the last (enabled) are kept for equal() and the report."""

    def __init__(self, make, xi, yi):
        self._b, self._xi, self._yi = make(), xi, yi
        self.first = self.last = None

    def _fresh(self):
        import copy
        c = copy.copy(self._b)
        d = c.__dict__
        for k in ("xi", "yi", "wi"):
            if d.get(k) is not None:
                d[k] = d[k].copy()
        if self.first is None:
            self.first = c
        self.last = c
        return c

    def __iter__(self):
        return iter((self._fresh(), self._xi, self._yi))

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return (self.last, self._xi, self._yi)[i]


def bench_workloads():
    """(name, args, kwargs): tiny, ordinary and large calls inside the guard, and calls that fall back."""
    import numpy as np
    B = _cls()

    def cheb(n, lo=-1.0, hi=1.0):
        t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
        return lo + (hi - lo) * (t + 1) / 2

    def f(x):
        return np.sin(3 * x) + x

    x31, x800 = cheb(31), cheb(800)
    new50 = cheb(50, -0.95, 0.95)
    new50 = new50[~np.isin(new50, x800)]
    return [
        ("tiny: 2 points + 1 (replaced)", _FreshCall(lambda: B([0.0, 1.0], [0.0, 1.0], rng=1), [2.0], [4.0]), {}),
        ("ordinary: 31 points + 1 (replaced)", _FreshCall(lambda: B(x31, f(x31), rng=1), [1.2], [f(1.2)]), {}),
        ("large: 800 points + 50 (replaced)", _FreshCall(lambda: B(x800, f(x800), rng=1), new50, f(new50)), {}),
        ("falls back: 31 points + float32 node (xi type check)",
         _FreshCall(lambda: B(x31, f(x31), rng=1), [np.float32(1.2)], [f(1.2)]), {}),
        ("falls back: 3 clustered points + far node (range checks, weight floor)",
         _FreshCall(lambda: B([0.0, 1e-3, 2e-3], [1.0, 2.0, 3.0], rng=1), [1e80], [1.0]), {}),
    ]


def _bench_report(so, no, args, kwargs) -> str:
    if not isinstance(args, _FreshCall) or args.first is None:
        return ""
    return (f"weights sign-consistent after the call: stock {weights_consistent(args.first)}, "
            f"enabled {weights_consistent(args.last)}")


NOTES = ("bench: every timed call of this patch includes making a fresh copy of the interpolator (add_xi adds its "
         "points to the object it is given), for stock and enabled alike. A call that the guard sends to stock has "
         "already paid for the guard's checks up to the one that refused it.")

# Target pins required by the core's hardened identity rule (the target's source text AND its code object),
# recorded on 7 Dec 2026 with core.target_pins() on this PC (CPython 3.13). The patch's own pins are unchanged.
PINS["1.18.1"].update({   # scipy-barycentric-add-xi: scipy 1.18.1, target kind: function
    "target function source text (inspect.getsource)":
        "b564d0ecb89bffdadd05013f9c977f06b800257a0463c1961f398195f1171625",
    "target function code object, defaults, closure (cpython-313)":
        "d660edf050e4a21ef6bc031c7a54579460f18f855a87be6b2f016b5d3a875b55",
})

PATCH = Patch(
    id=PID,
    kind=WRONG_ANSWER_FIXED,
    module="scipy.interpolate._polyint",
    qualname="BarycentricInterpolator.add_xi",
    distribution="scipy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("scipy.interpolate.BarycentricInterpolator.add_xi leaves wrong weights, so a wrong interpolant, whenever "
           "the existing weights' global sign is not (-1)^(n-1), e.g. after building from an even number n of "
           "points; after one starting point it leaves all-zero weights (NaN values). Inside the guard the patched "
           "add_xi leaves weights that alternate in sign along x, as the constructor's do; wherever stock's weights "
           "come out sign-consistent, state and values are bit-identical to stock. On the certificate's chains "
           "evaluation within the span matches the exact polynomial through all points within rounding_bound(). "
           "Evaluation can still give inf or NaN when |y|/|t - x| nears the float64 maximum (huge y, or moderate y "
           "on nodes spaced near 1e-300) and on clustered nodes plus a far node, in any order, even where the "
           "constructor stays finite."),
    limits=("Goes to stock unchanged: arguments that are not of exact plain types (xi: a plain list/tuple of float, "
            "numpy float64 or int, or an exact 1-D ndarray of float64/32/16, int8..int64 or uint8..uint32; yi: an "
            "exact ndarray or a plain, possibly nested list/tuple of float, numpy float64, complex or int), so uint64 "
            "xi arrays, other numpy scalars in lists, subclasses and objects with their own conversion code go to "
            "stock; ints of magnitude above 2**53 in xi or in a yi list; subclasses of BarycentricInterpolator; "
            "objects with caller-given (wi=...) or read-only weights; nodes or weights that are not finite float64, "
            "nodes that are not distinct, weights that do not alternate in sign along x (including objects already "
            "broken by an unpatched add_xi); new nodes that are not 1-D, empty, not finite or repeat a node; object, "
            "bool or str y and y rows of the wrong shape; calls whose capacity-scaled products C*(x_j - x_k) would "
            "leave 2**-1000..2**1000; calls after which a weight divided by the span of all nodes would fall below "
            "2**-962; a one-point start whose 4/(max - min) is not finite; shadow mode; calls that do not bind or "
            "whose keyword names are not plain str (the core). Stays wrong or differs: inside the guard evaluation "
            "can give inf or NaN when |y|/|t - x| nears the float64 maximum (huge y, or moderate y on nodes spaced "
            "near 1e-300; overflow) and on clustered nodes plus a far node, in any order, even where the "
            "constructor stays finite; it can lose accuracy when y values are small enough "
            "for the terms w*y/(t - x) to go subnormal, or at points far outside the span of the nodes; the capacity "
            "still comes from the first nodes, so stock's loss of accuracy when many far-away points are added "
            "remains. rounding_bound() is the bound in this file (Higham 2004, thm 3.1, widened for weight errors), "
            "which is loose on ill-conditioned node sets. Weights overwritten by the "
            "caller with a rescaled set are not detected. Where stock's weights are broken but its values happen to "
            "be right (constant or near-constant y, ill-conditioned node sets) wi and the last bits differ from "
            "stock. Integer y are interpolated as their float64 values. With one starting point the private "
            "_inv_capacity is set to 4/(max - min) of all points. Every replaced call is slower than stock, and so "
            "is a call the guard sends to stock; run knownwrong bench. Names bound to the stock method before enable() "
            "keep it."),
    cert_test="tests/test_patch_scipy_barycentric_add_xi.py",
    opt_in=False,
    notes=NOTES,
    bench=bench_workloads,
    report=_bench_report,
    verify_quote="Inside the guard, add_xi leaves weights that alternate in sign along x. Where stock's weights are sign-consistent, state and values are bit-identical to stock; one starting point no longer gives NaN. Inputs that are not of exact plain types, and calls outside the range checks, go to stock unchanged. Evaluation can still overflow to inf/NaN in a few named node and y situations.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
)
