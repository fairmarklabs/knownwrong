"""Patch: scipy.sparse.csgraph.laplacian(form='function' / 'lo') is wrong on 1-D vectors.

Kind WRONG_ANSWER_FIXED. Shown wrong, and the replacement shown right, by an exact oracle (the Laplacian applied in
Fraction arithmetic; for normed=True the square roots are taken to 60 digits).

Cause (scipy 1.18.1, scipy/sparse/csgraph/_laplacian.py): the matrix-free operators built by _laplace, _laplace_normed,
_laplace_sym and _laplace_normed_sym are lambdas of the form ``v * d[:, np.newaxis] - m @ v`` (and
``nd[:, np.newaxis] * ...``), written for a column block v of shape (n, K) only. For a 1-D v of shape (n,) the
product ``v * d[:, np.newaxis]`` broadcasts to an (n, n) matrix while ``m @ v`` is an (n,) vector, so form='function'
silently returns an (n, n) array, and form='lo' (which passes the same lambda as ``matvec``; since SciPy 1.18 matvec
also reshapes (n, 1) columns to (n,) before calling it) raises "cannot reshape" on ``L @ x`` / ``L.matvec(x)`` or, for a
row batch of n vectors, silently returns a wrong (n, n) array.

Fix: the replacement calls the stock laplacian with the same arguments (through core.stock_callable while the patch
is active; stock's form='function'/'lo' builders do not write to their arguments), then (a) for form='function' wraps
the returned lambda so a 1-D vector goes through the column path ``f(x[:, None])[:, 0]``, and (b) for form='lo'
rebuilds the LinearOperator (same shape and dtype, the stock lambda as matmat) with a matvec that sends a 1-D vector
through the column path and a (k, n) row batch, k != n, through ``f(X.T).T``. Every other input of the returned
function or operator reaches the stock lambda unchanged.

Guard: argument types are tested by identity first (core.exact_type); arguments that are not of exact plain types go
to stock. It also sends to stock graphs whose degree sums could overflow, graphs with a self loop larger than the
sum of |weights| of the node's other edges (stock's operator v * graph_sum - m @ v keeps the self loop in both terms,
so such a loop swamps the node's degree in rounding), normed graphs with a degree below a quarter of that sum or too
small for stock's rounding to keep its sign, and dtype= values that are not a safe cast from the compute dtype.
Inside the guard
stock's build then forms only sums that cannot overflow, square roots of non-negative degrees, their reciprocals and
safe casts, so it raises no floating-point flag a numpy error state could turn into a warning or an error, and the
core's re-run after a replacement error has no earlier warning to repeat.

Shadow mode: the replacement's own stock call and equal()'s probes run under np.errstate(all='ignore'), so the caller
sees stock's warnings only.
"""
from __future__ import annotations

import functools
import inspect
import threading
import weakref

from .. import core as _core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source, sha256_text

PATCH_ID = "scipy-laplacian-function-form"
_MODULE = "scipy.sparse.csgraph._laplacian"
_GRAPH_DTYPES = ("float32", "float64", "int32", "int64")    # dtypes of csgraph the proof covers
_VEC_DTYPES = ("float32", "float64", "int32", "int64")      # dtypes of the vector x the proof covers
_SPARSE_TYPES = ("csr_array", "csc_array", "coo_array", "csr_matrix", "csc_matrix", "coo_matrix")


def _sig_template(csgraph, normed=False, return_diag=False, use_out_degree=False, *, copy=True, form="array",
                  dtype=None, symmetrized=False):
    """Same signature as the stock laplacian (used only to bind arguments in the guard)."""


_SIG = inspect.signature(_sig_template)


def _stock():
    """Stock laplacian by name: only for the certificate, tests and calls made while the patch is NOT active."""
    import importlib
    m = importlib.import_module(_MODULE)
    f = m.laplacian
    return getattr(f, "__forge_stock__", f)


def _stock_for_replacement():
    """While active: the stock callable the core captured at install (never a lookup by name, so a spy or tracer
    put on top later cannot call back into this patch). Not active (certificate, direct calls): the stock function."""
    s = _core.stock_callable(PATCH_ID)
    return s if s is not None else _stock()


# ------------------------------------------------------------------------------------------------ pins
def pin_values(stock) -> dict:
    import importlib
    lap_mod = importlib.import_module(_MODULE)
    intf = importlib.import_module("scipy.sparse.linalg._interface")
    return {
        "laplacian (inspect.getsource)": sha256_source(stock),
        "scipy/sparse/csgraph/_laplacian.py whole module (inspect.getsource; holds _laplace* and the _flo builders)":
            sha256_text(inspect.getsource(lap_mod)),
        "scipy.sparse.linalg._interface.LinearOperator (inspect.getsource)": sha256_source(intf.LinearOperator),
        "scipy.sparse.linalg._interface._CustomLinearOperator (inspect.getsource)":
            sha256_source(intf._CustomLinearOperator),
    }


# proven on scipy 1.18.1 (numpy 2.5.3, CPython 3.13, win-amd64). All pinned code is pure Python; no extension is used
# by the replacement beyond numpy's own arithmetic.
PINS = {
    "1.18.1": {
        "laplacian (inspect.getsource)":
            "3d6dbca29dcee921886a68dab3847a4ba0625866d498b753ea0d1040c2e9b682",
        "scipy/sparse/csgraph/_laplacian.py whole module (inspect.getsource; holds _laplace* and the _flo builders)":
            "d542baff9575532b96c1ea02f3142c15ae56a108ec8aba3faf636e4f4ad3f655",
        "scipy.sparse.linalg._interface.LinearOperator (inspect.getsource)":
            "17c4cb86532cc4a32a48085f81e6e9b183fcb367457617319154c8326ff399ff",
        "scipy.sparse.linalg._interface._CustomLinearOperator (inspect.getsource)":
            "167573254dcdfaf46a1b6843eee80d0333c936c8838299d47f6a4502a166466d",
    }
}


# ------------------------------------------------------------------------------------------------ guard
def _bind(args, kwargs):
    ba = _SIG.bind(*args, **kwargs)
    ba.apply_defaults()
    return ba.arguments


_LIMITS = {}


def _limit(dt):
    """(largest finite magnitude, unit roundoff) of a numeric dtype; (0, 1) for anything else (nothing passes)."""
    import numpy as np
    dt = np.dtype(dt)
    r = _LIMITS.get(dt)
    if r is None:
        if dt.kind == "f":
            fi = np.finfo(dt)
            r = (float(fi.max), float(fi.eps))
        elif dt.kind in "iu":
            r = (float(np.iinfo(dt).max), 0.0)
        else:
            r = (0.0, 1.0)
        _LIMITS[dt] = r
    return r


def _margin(n, eps) -> float:
    """Safety factor for bounds computed in float64 and for rounding growth of n-term sums in the compute dtype."""
    return 1.0 + 8.0 * (n + 2) * max(eps, 2.0 ** -52)


def _graph_bound(g, cg) -> float:
    """An upper bound B >= max_i (sum_j |g_ij| + sum_j |g_ji|), as a Python float (inf if it cannot be
    represented). Every partial sum stock forms for the degrees (graph_sum, diag) is at most 3 B in magnitude; in
    the operator applied to x, every intermediate is at most 2 max(1, B) max|x| (non-normed) or
    2 max(1, B) max|x| max(1, max nd)^2 (normed).
    Float compute dtype: the cheap bound 2 k max|w| (k = n for dense, max(n, nnz) for sparse, which also covers
    duplicate entries). Integer compute dtype: the exact sums in float64 (integers are where ranges are tight)."""
    import numpy as np
    dense = type(g) is np.ndarray
    n = g.shape[0]
    data = g if dense else g.data
    if data.size == 0:
        return 0.0
    if cg.kind == "f":
        k = n if dense else max(n, int(g.nnz))
        return 2.0 * k * max(abs(float(data.max())), abs(float(data.min())))
    with np.errstate(all="ignore"):
        a = np.abs(data, dtype=np.float64)
        if dense:
            s = a.sum(axis=0) + a.sum(axis=1)
        else:
            if g.format == "coo":
                r, c = g.row, g.col
            else:
                major = np.repeat(np.arange(n), np.diff(g.indptr))
                r, c = (major, g.indices) if g.format == "csr" else (g.indices, major)
            s = np.bincount(r, weights=a, minlength=n) + np.bincount(c, weights=a, minlength=n)
        return float(s.max())


def _compute_dtype(g, normed):
    import numpy as np
    return np.dtype(np.float64) if (normed and g.dtype.kind in "iu") else g.dtype


def _node_sums(g, use_out, sym):
    """Per node, in float64 from the stored entries: deg = the degree as the array form defines it (sum of the
    off-diagonal weights along the degree axis, both axes with symmetrized), T = the same sum of |weights|,
    loop = the sum of |diagonal entries| (the self loop; duplicates of a sparse diagonal entry added up)."""
    import numpy as np
    n = g.shape[0]
    ax = 1 if use_out else 0
    with np.errstate(all="ignore"):
        if type(g) is np.ndarray:
            A = np.array(g, dtype=np.float64)
            loop = np.abs(np.diagonal(A)).copy()
            np.fill_diagonal(A, 0.0)
            Aa = np.abs(A)
            deg, T = A.sum(axis=ax), Aa.sum(axis=ax)
            if sym:
                deg, T = deg + A.sum(axis=1 - ax), T + Aa.sum(axis=1 - ax)
            return deg, T, loop
        if g.format == "coo":
            r, c = g.row, g.col
        else:
            major = np.repeat(np.arange(n), np.diff(g.indptr))
            r, c = (major, g.indices) if g.format == "csr" else (g.indices, major)
        w = g.data.astype(np.float64)
        on = r == c
        off = ~on
        key, other = (c, r) if ax == 0 else (r, c)            # axis 0: column sums (grouped by column index)
        wo, wao = w[off], np.abs(w[off])
        deg = np.bincount(key[off], weights=wo, minlength=n)
        T = np.bincount(key[off], weights=wao, minlength=n)
        if sym:
            deg = deg + np.bincount(other[off], weights=wo, minlength=n)
            T = T + np.bincount(other[off], weights=wao, minlength=n)
        loop = np.bincount(r[on], weights=np.abs(w[on]), minlength=n)
        return deg, T, loop


def _nodes_ok(g, normed, use_out, sym, eps):
    """(True, '') when every node is inside the proof, else (False, reason). Stock's operator applies
    v * graph_sum - m @ v, where graph_sum and m both still hold the self loop, and stock's degree is
    fl(sum incl. the self loop) - self loop; so every rounding error is relative to T + f |loop| (f = 2 with
    symmetrized, where the loop is in both sums). (S) f |loop| <= T at every node bounds that by 3 T, so a self loop
    cannot swamp the node's other edges (a node with T = 0 must have no self loop). (K) normed: every node with
    T > 0 has 4 deg >= T (the degree is not a cancellation of its terms), and deg > 8 (2 k + 4) eps (T + 2 f |loop|),
    so the degree stock computes (k terms, eps of the compute dtype) keeps its sign and its leading digits; T = 0
    is an isolated node (degree exactly 0 in stock too)."""
    import numpy as np
    dense = type(g) is np.ndarray
    if (g if dense else g.data).size == 0:
        return True, ""
    deg, T, loop = _node_sums(g, use_out, sym)
    f = 2.0 if sym else 1.0
    with np.errstate(all="ignore"):
        if not bool(np.all(f * loop <= T)):
            return False, ("a self loop is larger than the sum of |weights| of the node's other edges (stock's "
                           "operator loses such a node's degree to rounding; such graphs stay stock)")
        if normed:
            n = g.shape[0]
            k = n if dense else max(n, int(g.nnz))
            err = 8.0 * (2 * k + 4) * max(eps, 2.0 ** -52)
            if not err < 0.5:
                return False, "normed graph too large for the degree rounding test in this dtype"
            tot = T + 2.0 * f * loop
            if not bool(np.all(((4.0 * deg >= T) & (deg > err * tot)) | (T == 0))):
                return False, ("normed graph with a degree below a quarter of the sum of |weights| at the node "
                               "(cancelling or negative degree; stock's rounding can change its sign or leading "
                               "digits; such graphs stay stock)")
    return True, ""


def _sparse_classes():
    import scipy.sparse as sp
    return tuple(getattr(sp, name) for name in _SPARSE_TYPES)


def _dtype_types():
    """dtype= objects accepted, each tested by identity: type objects and numpy 2's exact dtype classes."""
    import numpy as np
    return ((np.float32, np.float64, np.int32, np.int64, float, int),
            (np.dtypes.Float32DType, np.dtypes.Float64DType, np.dtypes.Int32DType, np.dtypes.Int64DType))


def guard(*args, **kwargs):
    """Every argument's type is tested by identity first (core.exact_type / all_exact), so no hashing, comparing,
    converting or metaclass code of the caller is run here; an argument of another type sends the call to stock."""
    exact = _core.exact_type
    try:
        try:
            a = _bind(args, kwargs)
        except TypeError:
            return False, "arguments do not bind to laplacian's signature (stock raises its own TypeError)"
        form = a["form"]
        if not exact(form, str) or form not in ("function", "lo"):
            return False, "form is not 'function' or 'lo' (the array form is not affected)"
        for k in ("normed", "return_diag", "use_out_degree", "copy", "symmetrized"):
            if not exact(a[k], bool):
                return False, f"{k} is not a plain bool"
        import numpy as np
        g = a["csgraph"]
        if exact(g, np.ndarray):
            sparse = False
        elif exact(g, *_sparse_classes()):
            sparse = True
            parts = (g.row, g.col, g.data) if g.format == "coo" else (g.indptr, g.indices, g.data)
            if not all(exact(q, np.ndarray) for q in parts):
                return False, "csgraph's index or data arrays are not plain numpy ndarrays"
        else:
            return False, ("csgraph is not an exact numpy ndarray or an exact scipy csr/csc/coo array/matrix "
                           "(subclasses, np.matrix, pydata sparse, array-API and lazy inputs go to stock)")
        if g.ndim != 2 or g.shape[0] != g.shape[1] or g.shape[0] < 1:
            return False, "csgraph is not a non-empty square 2-D graph (stock raises its own error)"
        if g.dtype.name not in _GRAPH_DTYPES:
            return False, "csgraph dtype is not float32/float64/int32/int64 (complex, bool, unsigned, float16 go to stock)"
        if sparse and g.format == "coo" and not g.has_canonical_format:
            return False, "coo graph is not in canonical format (duplicate entries are outside the proof)"
        cg = _compute_dtype(g, a["normed"])
        dt = a["dtype"]
        if dt is not None:
            type_objs, dtype_classes = _dtype_types()
            if exact(dt, str) or exact(dt, *dtype_classes) or any(dt is t for t in type_objs):
                try:
                    want = np.dtype(dt)
                except TypeError:
                    return False, "dtype= is not a numpy dtype"
            else:
                return False, "dtype= is not None, an exact str, a known numeric type or an exact numpy dtype"
            if want.name not in _GRAPH_DTYPES:
                return False, "dtype= is not float32/float64/int32/int64"
            if not np.can_cast(cg, want, casting="safe"):
                return False, ("dtype= narrows the compute dtype (stock's cast can warn there; such calls stay "
                               "stock)")
        lim, eps = _limit(cg)
        B = _graph_bound(g, cg)                # NaN for a float graph with a NaN weight, inf with an inf weight
        if g.dtype.kind == "f" and not np.isfinite(B):
            return False, "csgraph has non-finite weights, or its degree bound would overflow float64"
        if not 3.0 * B * _margin(g.shape[0], eps) < lim:
            return False, ("the degrees could overflow the graph dtype (3 x max row+column sum of |weights| is not "
                           "below its largest value)")
        ok, why = _nodes_ok(g, a["normed"], a["use_out_degree"], a["symmetrized"], eps)
        if not ok:
            return False, why
        _hand_over(g, B)
        return True, ""
    except Exception as e:  # the guard never raises; anything it cannot inspect goes to stock
        return False, f"guard error: {type(e).__name__}: {e}"


_HANDOFF = threading.local()     # the guard's bound for the graph it just passed, by weak reference (same thread)


def _hand_over(g, B):
    try:
        _HANDOFF.ref, _HANDOFF.B = weakref.ref(g), B
    except TypeError:
        _HANDOFF.ref = None


def _take_bound(g, cg) -> float:
    ref = getattr(_HANDOFF, "ref", None)
    _HANDOFF.ref = None
    if ref is not None and ref() is g:
        return _HANDOFF.B
    return _graph_bound(g, cg)


class _State:
    """What the wrapper needs to decide, per vector, whether the column path is inside the proof."""
    __slots__ = ("n", "cg", "scale", "thresholds")

    def __init__(self, n, cg, B, N):
        self.n, self.cg = n, cg
        self.scale = 2.0 * max(1.0, B) * max(1.0, N) ** 2   # every intermediate is at most scale * max|x|
        self.thresholds = {}                               # x dtype -> largest admissible max|x|

    def threshold(self, xdt):
        t = self.thresholds.get(xdt)
        if t is None:
            import numpy as np
            lim, eps = _limit(np.result_type(self.cg, xdt))
            t = self.thresholds[xdt] = lim / (self.scale * _margin(self.n, eps))
        return t


def _make_state(a, md):
    """None when the vector path must stay closed (then every input reaches the stock lambda)."""
    try:
        import numpy as np
        g = a["csgraph"]
        n = g.shape[0]
        cg = _compute_dtype(g, a["normed"])
        B = _take_bound(g, cg)
        if not np.isfinite(B):
            return None
        N = 1.0
        if a["normed"]:
            # the stock normed lambda closes over nd (= 1 / sqrt(degree), 1 for isolated nodes)
            nd = dict(zip(md.__code__.co_freevars, (c.cell_contents for c in md.__closure__ or ()))).get("nd")
            if type(nd) is not np.ndarray or nd.shape != (n,) or not bool(np.isfinite(nd).all()) \
                    or not bool((nd > 0).all()):
                return None                    # negative degrees (NaN scaling) and anything unexpected: stock
            N = float(nd.max())
        return _State(n, cg, B, N)
    except Exception:
        return None


def _in_proof(v, st, ndim) -> bool:
    """v is a plain finite ndarray of a covered dtype whose application cannot overflow the compute dtype."""
    import numpy as np
    if st is None or type(v) is not np.ndarray or v.ndim != ndim or v.shape[-1] != st.n or v.size == 0 \
            or v.dtype.name not in _VEC_DTYPES:
        return False
    X = float(np.abs(v, dtype=np.float64).max())       # NaN propagates and fails the test below, as does inf
    return X < st.threshold(v.dtype)


def _fix_function(md, st):
    @functools.wraps(md)
    def laplacian_function(v):
        if _in_proof(v, st, 1):
            return md(v[:, None])[:, 0]
        return md(v)
    laplacian_function.__forge_fixed__ = True
    return laplacian_function


def _fix_lo(lo, a):
    import numpy as np
    from scipy.sparse.linalg import LinearOperator
    from scipy.sparse.linalg._interface import _CustomLinearOperator
    if type(lo) is not _CustomLinearOperator:
        return lo
    md = lo.__dict__.get("_CustomLinearOperator__matmat_impl")
    if (md is None or lo.__dict__.get("_CustomLinearOperator__matvec_impl") is not md
            or lo.__dict__.get("_CustomLinearOperator__rmatvec_impl") is not None
            or lo.__dict__.get("_CustomLinearOperator__rmatmat_impl") is not None):
        return lo
    st = _make_state(a, md)
    n = lo.shape[0]

    def matvec(x):
        # LinearOperator._shared_matvec has already turned an (n, 1) column into (n,) and checked the last axis
        if _in_proof(x, st, 1):
            return md(x[:, None])[:, 0]
        # row batches (k, n) with k != n: stock always raises there. A square (n, n) batch goes to stock, which
        # can be right on it (e.g. matvec(eye(n)) on a symmetric graph) and whose bits are kept.
        if _core.exact_type(x, np.ndarray) and x.ndim == 2 and x.shape[0] != n and _in_proof(x, st, 2):
            return md(x.T).T
        return md(x)

    return LinearOperator(matvec=matvec, matmat=md, shape=lo.shape, dtype=lo.dtype)


def replacement(*args, **kwargs):
    stock = _stock_for_replacement()
    if _core.in_shadow():
        # shadow mode: stock already ran on these arguments and gave its warnings; do not give them a second time
        import numpy as np
        with np.errstate(all="ignore"):
            out = stock(*args, **kwargs)
    else:
        out = stock(*args, **kwargs)
    a = _bind(args, kwargs)
    lap, rest = (out[0], out[1:]) if a["return_diag"] else (out, None)
    lap = _fix_function(lap, _make_state(a, lap)) if a["form"] == "function" else _fix_lo(lap, a)
    return (lap,) + tuple(rest) if rest is not None else lap


# ------------------------------------------------------------------------------------------------ shadow equality
def _same_array(x, y) -> bool:
    import numpy as np
    return (type(x) is type(y) and getattr(x, "dtype", None) == getattr(y, "dtype", None)
            and np.shape(x) == np.shape(y) and bool(np.array_equal(x, y, equal_nan=getattr(x, "dtype", np.dtype(object)).kind in "fc")))


def _probe(n):
    import numpy as np
    return ((np.arange(n * 2, dtype=np.int64).reshape(n, 2) % 7) - 3).astype(np.float64)


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: the same diag (bit for bit) and the same operator on stock's own correct domain, i.e. both
    applied to a fixed (n, 2) block give identical arrays; for 'lo' also the same class, shape and dtype.
    The probes run under np.errstate(all='ignore') (a context variable, so other threads are not touched): they
    give the caller no floating-point warning and cannot raise one as an error."""
    import numpy as np
    with np.errstate(all="ignore"):
        return _equal(stock_out, new_out, args, kwargs)


def _equal(stock_out, new_out, args, kwargs) -> bool:
    import numpy as np
    try:
        a = _bind(args, kwargs)
        if a["return_diag"]:
            if type(stock_out) is not tuple or type(new_out) is not tuple or len(stock_out) != len(new_out):
                return False
            if not all(_same_array(s, r) for s, r in zip(stock_out[1:], new_out[1:])):
                return False
            stock_out, new_out = stock_out[0], new_out[0]
        n = a["csgraph"].shape[0]
        X = _probe(n)
        if a["form"] == "lo":
            if type(stock_out) is not type(new_out) or stock_out.shape != new_out.shape or \
                    stock_out.dtype != new_out.dtype:
                return False
            return _same_array(stock_out.matmat(X), new_out.matmat(X))
        if a["form"] == "function":
            return _same_array(stock_out(X), new_out(X))
        if isinstance(stock_out, np.ndarray):
            return _same_array(stock_out, new_out)
        return type(stock_out) is type(new_out) and (stock_out != new_out).nnz == 0
    except Exception:
        return False


# ------------------------------------------------------------------------------------------------ exact oracle
def _exact_apply(G, normed, use_out_degree, symmetrized, X):
    """L @ X in exact arithmetic for a real graph G (dense array of exactly representable values) and X (n, K).
    The definition is the documented array form: optional symmetrization A + A^T, zero diagonal, degrees = column
    sums (row sums with use_out_degree), L = D - A, or I - D^-1/2 A D^-1/2 with isolated nodes (degree 0) giving 0.
    Square roots for normed=True are Fractions accurate to about 1e-55 relative. Returns (values, magnitudes,
    scale): values and magnitudes are lists of K lists of Fractions; magnitudes are the R_i of the limits (no self
    loop in them) and scale is S = max(1, B) max(1, N)^2 (both for the tolerance _tol states)."""
    from decimal import Decimal, getcontext
    from fractions import Fraction
    getcontext().prec = 60
    n = len(G)
    A = [[Fraction(G[i][j]) for j in range(n)] for i in range(n)]
    if symmetrized:
        A = [[A[i][j] + A[j][i] for j in range(n)] for i in range(n)]
    for i in range(n):
        A[i][i] = Fraction(0)
    if use_out_degree:
        deg = [sum(A[i]) for i in range(n)]
    else:
        deg = [sum(A[i][j] for i in range(n)) for j in range(n)]
    if normed:
        s = []
        for dgr in deg:
            if dgr == 0:
                s.append(Fraction(1))
            else:
                r = Decimal(dgr.numerator) / Decimal(dgr.denominator)
                s.append(Fraction(1) / Fraction(r.sqrt()))
        Lm = [[(Fraction(0 if deg[i] == 0 else 1) if i == j else -A[i][j] * s[i] * s[j]) for j in range(n)]
              for i in range(n)]
    else:
        Lm = [[(deg[i] if i == j else -A[i][j]) for j in range(n)] for i in range(n)]
    # R_i of the limits: W_ij = |g_ij| (+ |g_ji| with symmetrized), j != i; T_i = sum of W along the degree axis;
    # non-normed R_i = T_i |x_i| + sum_j W_ij |x_j|; normed R_i = (T_i / d_i) |x_i| + sum_j W_ij |x_j| / sqrt(d_i d_j),
    # d read as 1 for isolated nodes (sc = 1/sqrt(d) as above). No self loop enters R.
    G0 = [[abs(Fraction(G[i][j])) for j in range(n)] for i in range(n)]
    W = [[(0 if i == j else G0[i][j] + (G0[j][i] if symmetrized else 0)) for j in range(n)] for i in range(n)]
    T = [(sum(W[i]) if use_out_degree else sum(W[r][i] for r in range(n))) for i in range(n)]
    sc = s if normed else [Fraction(1)] * n
    Ma = [[(T[i] * sc[i] * sc[i] if i == j else W[i][j] * sc[i] * sc[j]) for j in range(n)] for i in range(n)]
    B = max([sum(G0[i][j] + G0[j][i] for j in range(n)) for i in range(n)] + [Fraction(1)])
    N = max(sc + [Fraction(1)]) if normed else Fraction(1)
    K = len(X[0]) if n else 0
    vals, mags = [], []
    for k in range(K):
        col = [Fraction(X[j][k]) for j in range(n)]
        vals.append([sum(Lm[i][j] * col[j] for j in range(n)) for i in range(n)])
        mags.append([sum(Ma[i][j] * abs(col[j]) for j in range(n)) for i in range(n)])
    return vals, mags, B * N * N


def _bound_eps_eta(gdt, xdt, normed):
    """(eps, eta) of the limits' rounding bound: eps of float32 for float32 graphs, of float64 otherwise; eta the
    smallest positive subnormal of the result's dtype."""
    import numpy as np
    cg = np.dtype(np.float64) if (normed and np.dtype(gdt).kind in "iu") else np.dtype(gdt)
    rd = np.result_type(cg, np.dtype(xdt))
    eps = float(np.finfo(np.float32 if cg == np.float32 else np.float64).eps)
    eta = float(np.finfo(rd).smallest_subnormal) if rd.kind == "f" else 0.0
    return eps, eta


def _outside_nodes(G, normed, use_out_degree, symmetrized) -> bool:
    """Exact (Fractions, dense list G): True when some node breaks the guard's node rules, (S) f |loop| <= T, or
    for normed graphs (K) 4 deg >= T where T > 0 (the rounding part of (K) is not tested here)."""
    from fractions import Fraction
    n = len(G)
    A = [[Fraction(G[i][j]) for j in range(n)] for i in range(n)]
    f = 2 if symmetrized else 1
    for i in range(n):
        idx = [(i, j) if use_out_degree else (j, i) for j in range(n) if j != i]
        if symmetrized:
            idx += [(j, i) if use_out_degree else (i, j) for j in range(n) if j != i]
        deg = sum(A[a][b] for a, b in idx)
        T = sum(abs(A[a][b]) for a, b in idx)
        if f * abs(A[i][i]) > T or (normed and T > 0 and 4 * deg < T):
            return True
    return False


# the fifth check's cases (VERIFY5.md O1): a self loop beside much smaller edges. Stock's operator gives [0, 0, 0]
# for G(1e-17) @ [1, 0, 0] (exact: [1, -3.2e-9, 0] normed, [1e-17, -1e-17, 0] not normed).
_SELF_LOOP_SWAMP = [[[1, e, 0], [e, 0, 1], [0, 1, 0]] for e in (1e-17, 1e-12, 1e-8)] + [[[1e10, 1e-9], [1e-9, 1e10]]]
# self loops within the rule (|loop| <= sum of |other weights| at the node, half of it with symmetrized)
_SELF_LOOP_OK = [[0.5, 1, 0], [1, 0, 1], [0.25, 1, 0.5]]


def _round6_cases(stock, W):
    """Enabled mode: the self-loop graphs of the fifth check go to stock (build and 1-D apply identical to stock,
    warnings included), for normed and not, symmetrized and not, dense and three sparse containers, function and
    lo; a graph whose self loops keep the rule is fixed and within the limits' bound. Returns (failures, counts)."""
    import numpy as np
    import scipy.sparse as sp
    bad, cnt = [], {"self_loop_to_stock": 0, "self_loop_ok_right": 0}
    for G0 in _SELF_LOOP_SWAMP:
        G = np.array(G0, float)
        n = len(G0)
        x = np.zeros(n)
        x[0] = 1.0
        for g in (G, sp.csr_array(G), sp.csc_matrix(G), sp.coo_array(G)):
            for normed in (False, True):
                for sym in (False, True):
                    for form in ("function", "lo"):
                        kw = dict(form=form, normed=normed, symmetrized=sym)

                        def call(f):
                            o = f(g, **kw)
                            return o(x) if form == "function" else o @ x
                        rs, rr = _outcome(lambda: call(stock)), _outcome(lambda: call(W))
                        if guard(g, **kw)[0] or not _identical(rs, rr):
                            bad.append(f"self-loop graph {G0} ({type(g).__name__}, {kw}) not sent to stock")
                        else:
                            cnt["self_loop_to_stock"] += 1
    x = np.array([1.0, -2.0, 0.5])
    for dt in (np.float64, np.float32):
        G = np.array(_SELF_LOOP_OK, dt)
        for g in (G, sp.csr_array(G), sp.csc_matrix(G), sp.coo_array(G)):
            for normed in (False, True):
                for sym in (False, True):
                    for form in ("function", "lo"):
                        kw = dict(form=form, normed=normed, symmetrized=sym)
                        ok, why = guard(g, **kw)
                        o = W(g, **kw)
                        y = o(x) if form == "function" else o @ x
                        vals, mags, scl = _exact_apply(G.tolist(), normed, False, sym, x[:, None].tolist())
                        e_, h_ = _bound_eps_eta(G.dtype, x.dtype, normed)
                        if ok and np.shape(y) == (3,) and _matches(np.asarray(y)[:, None], vals, mags, False, e_, 3,
                                                                   _k_of(g), scl, h_):
                            cnt["self_loop_ok_right"] += 1
                        else:
                            bad.append(f"self loops within the rule ({np.dtype(dt).name}, {type(g).__name__}, {kw}): "
                                       f"guard {ok} ({why}), result {np.asarray(y).tolist()}")
    return bad, cnt


def _k_of(G):
    """k of the limits: n for a dense graph, max(n, stored entries) for a sparse one."""
    import numpy as np
    n = G.shape[0]
    return n if type(G) is np.ndarray else max(n, int(G.nnz))


def _matches(got, vals, mags, exact, eps, n, k=None, scale=1, eta=0.0) -> bool:
    """got: array (n, K); vals/mags/scale from _exact_apply (K lists of n). Exact, or within the limits' bound
    |y_i - (L x)_i| <= 64 (k + 2) eps R_i + 64 (k + 2) S eta (k defaults to n)."""
    from fractions import Fraction
    import numpy as np
    if np.shape(got) != (n, len(vals)):
        return False
    c = Fraction(64 * ((n if k is None else k) + 2))
    feps, absb = Fraction(eps), c * Fraction(scale) * Fraction(eta)
    for kk, col in enumerate(vals):
        for i in range(n):
            g = got[i, kk]
            if not np.isfinite(g):
                return False
            if exact:
                if Fraction(g.item() if hasattr(g, "item") else g) != col[i]:
                    return False
            elif abs(Fraction(float(g)) - col[i]) > c * feps * mags[kk][i] + absb:
                return False
    return True


MINIMAL_EXAMPLE = dict(A=[[0, 1, 0], [1, 0, 1], [0, 1, 0]], x=[1.0, 2.0, 3.0])


def _graph_container(Gd, kind):
    import scipy.sparse as sp
    if kind == "dense":
        return Gd.copy()
    return getattr(sp, kind)(Gd)


def _outcome(fn):
    """('ok', value, warnings) or ('exc', (type name, message), warnings)."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = fn()
            st = ("ok", out)
        except Exception as e:
            st = ("exc", (type(e).__name__, str(e)))
    return st + ([(q.category, str(q.message)) for q in w],)


def _identical(r1, r2) -> bool:
    """Same status, warnings, and (type, dtype, shape, raw bytes) or (exception type, message)."""
    import numpy as np
    if r1[0] != r2[0] or r1[2] != r2[2]:
        return False
    if r1[0] == "exc":
        return r1[1] == r2[1]
    a, b = r1[1], r2[1]
    if type(a) is not type(b):
        return False
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


@__import__("contextlib").contextmanager
def _enabled_wrapper():
    """The real enabled wrapper (public name scipy.sparse.csgraph.laplacian) while the block runs. Inside check()
    the patch is not active yet: it is installed here without re-running the certificate (pins are still checked)
    and removed on exit. Already enabled: that wrapper is used. Shadowed: refused (the certificate needs the
    enabled path)."""
    import importlib
    pub = importlib.import_module("scipy.sparse.csgraph")
    tag = getattr(pub.laplacian, "__forge_layer__", None)
    if PATCH_ID in _core._ACTIVE:
        if tag != PATCH_ID:
            raise RuntimeError("the patch is active in shadow mode; run the certificate with it off")
        yield pub.laplacian
        return
    with _core.enabled(PATCH_ID, certify=False):
        if getattr(pub.laplacian, "__forge_layer__", None) != PATCH_ID:
            raise RuntimeError("the enabled wrapper is not installed under scipy.sparse.csgraph.laplacian")
        yield pub.laplacian


def _outcome_filtered(fn, setup):
    """Like _outcome, but the warnings filters are set by setup() (after 'always')."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        setup(warnings)
        try:
            out = fn()
            st = ("ok", out)
        except Exception as e:
            st = ("exc", (type(e).__name__, str(e)))
    return st + ([(q.category, str(q.message)) for q in w],)


# the cases the third hostile check broke (VERIFY3.md sections 3 and 4)
_NEG_DEGREE = [[0, -2, 0], [1, 0, 1], [0, 1, 0]]               # normed: column sums 1, -1, 1 (sqrt warns)
_CAST_WARN = [[0, 1e20, 0], [1e20, 0, 1], [0, 1, 0]]           # dtype=int32: one cast warning
_NEG_WEIGHT_POS_DEGREE = [[0, 3, -1], [3, 0, 2], [-1, 2, 0]]    # normed: degrees 2, 5, 1 (fixed, not stock)


def _round3_cases(stock, W):
    """Enabled mode, warnings 'always' (+ 'error' for the cast warning): the negative-degree normed graph is sent
    to stock and every call gives stock's warnings, exceptions and values; a normed graph with a negative weight but
    positive degrees is still fixed. Returns (failures, counts)."""
    import numpy as np
    import scipy.sparse as sp
    bad, cnt = [], {"neg_degree_identical": 0, "neg_weight_right": 0}
    x = np.array([1.0, 2.0, 3.0])

    def cast_error(w):
        w.filterwarnings("error", message="invalid value encountered in cast")
    for G0 in (_NEG_DEGREE, _CAST_WARN):
        for g in (np.array(G0, float), sp.csr_array(np.array(G0, float))):
            for form in ("function", "lo"):
                for kw in (dict(normed=True), dict(normed=True, dtype=np.int32, return_diag=True),
                           dict(dtype=np.int32), dict(normed=True, symmetrized=True)):
                    k2 = dict(kw, form=form)
                    for setup in ((lambda w: None), cast_error):
                        def call(f):
                            # applied to a column: stock's own (right) path, so every outcome must be identical
                            o = f(g, **k2)
                            o = o[0] if k2.get("return_diag") else o
                            return o(x[:, None]) if form == "function" else o.matmat(x[:, None])
                        rs, rr = _outcome_filtered(lambda: call(stock), setup), _outcome_filtered(lambda: call(W), setup)
                        if G0 is _NEG_DEGREE and k2.get("normed") and guard(g, **k2)[0]:
                            bad.append(f"negative-degree normed graph passed the guard ({form}, {kw})")
                        elif _identical(rs, rr):
                            cnt["neg_degree_identical"] += 1
                        else:
                            bad.append(f"{'negative degree' if G0 is _NEG_DEGREE else 'cast'} case ({form}, {kw}, "
                                       f"{'cast error' if setup is cast_error else 'always'}): warnings/outcome "
                                       f"differ from stock: {rs[2]} vs {rr[2]}")
    G = np.array(_NEG_WEIGHT_POS_DEGREE, float)
    for g in (G, sp.csr_array(G), sp.coo_array(G)):
        for form in ("function", "lo"):
            for sym in (False, True):
                ok, why = guard(g, form=form, normed=True, symmetrized=sym)
                o = W(g, form=form, normed=True, symmetrized=sym)
                y = o(x) if form == "function" else o @ x
                vals, mags, scl = _exact_apply(G.tolist(), True, False, sym, x[:, None].tolist())
                if ok and np.shape(y) == (3,) and _matches(np.asarray(y)[:, None], vals, mags, False,
                                                           np.finfo(np.float64).eps, 3, _k_of(g), scl,
                                                           np.finfo(np.float64).smallest_subnormal):
                    cnt["neg_weight_right"] += 1
                else:
                    bad.append(f"negative weight, positive degrees ({type(g).__name__}, {form}, sym={sym}): guard "
                               f"{ok} ({why}), result {np.asarray(y).tolist()}")
    return bad, cnt


def _shadow_cases(stock):
    """Shadow mode (the real shadow wrapper): the caller gets stock's warnings exactly once (same list as stock)
    and stock's result. Returns (failures, counts); skipped (count -1) when the patch is already active."""
    import os
    import tempfile
    import numpy as np
    from ..shadow import shadow
    if PATCH_ID in _core._ACTIVE:
        return [], {"shadow_identical_warnings": -1}
    bad, cnt = [], {"shadow_identical_warnings": 0}
    x = np.array([1.0, 2.0, 3.0])
    cases = [(np.array(_CAST_WARN), dict(dtype=np.int32)), (np.array(_CAST_WARN), dict(dtype=np.int32, normed=True)),
             (np.array(_NEG_DEGREE, float), dict(normed=True)),
             (np.array(_NEG_DEGREE, float), dict(normed=True, dtype=np.int32, return_diag=True)),
             (np.array(_CAST_WARN), dict(dtype=np.float32, return_diag=True)),
             (np.array(_NEG_WEIGHT_POS_DEGREE, float), dict(normed=True, dtype=np.int32))]
    import importlib
    pub = importlib.import_module("scipy.sparse.csgraph")
    fd, led = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    try:
        with shadow([PATCH_ID], led, certify=False):
            S = pub.laplacian
            for G, kw in cases:
                for form in ("function", "lo"):
                    k2 = dict(kw, form=form)
                    rs = _outcome(lambda: stock(G, **k2))
                    rr = _outcome(lambda: S(G, **k2))
                    if rs[0] == rr[0] == "ok" and rs[2] == rr[2] and type(rs[1]) is type(rr[1]):
                        cnt["shadow_identical_warnings"] += 1
                    else:
                        bad.append(f"shadow: {G.tolist()} {k2}: stock warnings {rs[2]}, shadow {rr[2]}")
            # the fourth check's probe case: guard passes, stock's build gives no warning; equal()'s probe must
            # add none, also under errstate 'raise' and a RuntimeWarning 'error' filter (and log same=True)
            P = np.array(_PROBE_OVERFLOW)
            for errs in ({}, dict(over="raise")):
                for filt in ("always", "error"):
                    for form in ("function", "lo"):
                        def call(f):
                            with np.errstate(**errs):
                                return f(P, form=form, normed=True)

                        def run(f):
                            import warnings
                            with warnings.catch_warnings(record=True) as w:
                                warnings.simplefilter(filt, RuntimeWarning)
                                try:
                                    out = ("ok", type(call(f)))
                                except Exception as e:
                                    out = ("exc", type(e).__name__)
                            return out, [(q.category, str(q.message)) for q in w]
                        rs, rr = run(stock), run(S)
                        if not guard(P, form=form, normed=True)[0] or rs != rr:
                            bad.append(f"shadow probe case ({form}, {errs}, {filt}): stock {rs}, shadow {rr}")
                        else:
                            cnt["shadow_identical_warnings"] += 1
        with open(led, encoding="utf-8") as fh:
            recs = [__import__("json").loads(s) for s in fh]
        if any(r.get("same") is False or "replacement_error" in r for r in recs):
            bad.append(f"shadow ledger shows a difference or a replacement error: {recs}")
    finally:
        os.remove(led)
    return bad, cnt


def _broken_cases(stock, replacement):
    """The cases the hostile checks broke (VERIFY.md P1-P3 and the dtype-instance gap), run through `replacement`,
    which is the real enabled wrapper. Returns (failures, counts)."""
    import numpy as np
    import scipy.sparse as sp
    bad, cnt = [], {"square_batch_identical": 0, "overflow_refused": 0, "overflow_to_stock_identical": 0,
                    "dtype_instance_right": 0}
    # P1: lo.matvec on a square (n, n) row batch (eye) of a symmetric float graph: stock's bits are kept
    rng = np.random.default_rng(99)
    for trial in range(200):
        n = int(rng.integers(2, 9))
        A = rng.random((n, n)) * (rng.random((n, n)) < .7)
        A = A + A.T
        np.fill_diagonal(A, 0)
        normed, sym = bool(trial & 1), bool(trial & 2)
        g = A if trial & 4 else sp.csr_array(A)
        kw = dict(form="lo", normed=normed, symmetrized=sym)
        rs = _outcome(lambda: stock(g, **kw).matvec(np.eye(n)))
        rr = _outcome(lambda: replacement(g, **kw).matvec(np.eye(n)))
        if _identical(rs, rr):
            cnt["square_batch_identical"] += 1
        else:
            bad.append(f"square batch trial {trial} (normed={normed}, sym={sym}) not identical to stock")
    # P2/P3: float and integer overflow inside the old domain: the guard refuses, or the vector goes to stock
    ov = [
        (np.array([[0, 1e308], [1e308, 0]]), dict(symmetrized=True), np.array([1.0, 1.0])),
        (np.array([[0, 1e300], [1e300, 0]]), dict(symmetrized=True), np.array([1e10, 1e10])),
        (np.array([[0, 1e300], [1e300, 0]]), dict(normed=True), np.array([1e300, -1e300])),
        (np.array([[0, 3e37], [3e37, 0]], np.float32), {}, np.array([10.0, 1.0], np.float32)),
        (np.array([[0, 2 ** 62], [2 ** 62, 0]], np.int64), dict(symmetrized=True), np.array([1, -1], np.int64)),
        (np.array([[0, 1], [1, 0]], np.int64), {}, np.array([2 ** 62, -2 ** 62], np.int64)),
        (np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.int32), {},
         np.array([2 ** 31 - 1, -(2 ** 31 - 1), 2 ** 31 - 1], np.int32)),
        (np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.int64), {},
         np.array([2 ** 31 - 1, -(2 ** 31 - 1), 2 ** 31 - 1], np.int32)),
    ]
    for i, (G, kw, x) in enumerate(ov):
        for form in ("function", "lo"):
            k2 = dict(kw, form=form)
            ok, _ = guard(G, **k2)
            if not ok:
                cnt["overflow_refused"] += 1
                continue
            vals, mags, scl = _exact_apply(G.tolist(), k2.get("normed", False), False, k2.get("symmetrized", False),
                                           x[:, None].tolist())
            call = (lambda f: (lambda: f(G, **k2)(x))) if form == "function" else (lambda f: (lambda: f(G, **k2) @ x))
            rs, rr = _outcome(call(stock)), _outcome(call(replacement))
            e_, h_ = _bound_eps_eta(G.dtype, x.dtype, k2.get("normed", False))
            right = rr[0] == "ok" and np.shape(rr[1]) == x.shape and _matches(
                np.asarray(rr[1])[:, None], vals, mags, G.dtype.kind != "f" and x.dtype.kind != "f"
                and not k2.get("normed", False), e_, len(x), scale=scl, eta=h_)
            if _identical(rs, rr):
                cnt["overflow_to_stock_identical"] += 1
            elif not right:
                bad.append(f"overflow case {i} ({form}): replacement neither right nor identical to stock")
    # dtype= given as np.dtype instances (numpy 2: Float64DType etc.) that do not narrow: inside the domain, fixed
    x = np.array([1.0, 2.0, 3.0])
    for gdt, dt in _SAFE_DTYPE_PAIRS:
        A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], gdt)
        for form in ("function", "lo"):
            ok, why = guard(A, form=form, dtype=np.dtype(dt))
            o = replacement(A, form=form, dtype=np.dtype(dt))
            y = o(x) if form == "function" else o @ x
            if ok and np.shape(y) == (3,) and np.asarray(y).tolist() == [-1.0, 0.0, 1.0]:
                cnt["dtype_instance_right"] += 1
            else:
                bad.append(f"dtype={dt!r} on {gdt} ({form}): guard {ok} ({why}), replacement {np.asarray(y).tolist()}")
    return bad, cnt


_SAFE_DTYPE_PAIRS = (("float64", "float64"), ("float32", "float32"), ("float32", "float64"), ("int32", "int32"),
                     ("int32", "int64"), ("int32", "float64"), ("int64", "int64"), ("int64", "float64"))
# verify4: a float64 -> float32 cast that overflows AND underflows (two warnings under np.errstate(under='warn'))
_NARROW_CAST = [[0, 1e300, 0], [1e300, 0, 1e-300], [0, 1e-300, 0]]
# verify4: guard passes; the old shadow probe overflowed in multiply (stock's build gives no warning)
_PROBE_OVERFLOW = [[0, 2.5e306], [5e-324, 0]]


def _round5_cases(stock, W):
    """The fourth check's cases. (a) A narrowing dtype= cast goes to stock, so under np.errstate(under='raise') /
    (under='warn') and warnings 'always' the enabled call gives stock's outcome and warning list (once).
    (b) Arguments of types that are not exact are refused without running their code: a graph whose metaclass has a
    __name__ property, a dtype= with a __class__ property, a dtype= class whose `dtype` is a descriptor run their
    code no more often than stock does. Returns (failures, counts)."""
    import numpy as np
    bad, cnt = [], {"narrow_cast_identical": 0, "caller_code_same_count": 0}
    G = np.array(_NARROW_CAST)
    x = np.array([1.0, 2.0, 3.0])
    for errs in (dict(under="raise"), dict(under="warn"), dict(all="warn"), {}):
        for form in ("function", "lo"):
            for kw in (dict(dtype=np.float32), dict(dtype=np.float32, normed=True, return_diag=True)):
                k2 = dict(kw, form=form)
                if guard(G, **k2)[0]:
                    bad.append(f"narrowing dtype= passed the guard ({k2})")

                def call(f):
                    with np.errstate(**errs):
                        o = f(G, **k2)
                    o = o[0] if k2.get("return_diag") else o
                    return o(x[:, None]) if form == "function" else o.matmat(x[:, None])
                rs, rr = _outcome(lambda: call(stock)), _outcome(lambda: call(W))
                if _identical(rs, rr):
                    cnt["narrow_cast_identical"] += 1
                else:
                    bad.append(f"narrowing cast ({form}, {kw}, {errs}): {rs[2]} vs {rr[2]}")
    counter = [0]

    class Meta(type):
        @property
        def __name__(cls):
            counter[0] += 1
            return "csr_array"

    class Graph(metaclass=Meta):
        ndim, shape = 2, (2, 2)

    class ClassProp:
        @property
        def __class__(self):
            counter[0] += 1
            return np.dtype

    class Desc:
        def __get__(self, obj, owner):
            counter[0] += 1
            return np.dtype(np.float64)

    class WithDtype:
        dtype = Desc()

    A = np.array([[0, 1.0], [1.0, 0]])
    for args, kw in (((Graph(),), dict(form="function")), ((A,), dict(form="function", dtype=ClassProp())),
                     ((A,), dict(form="function", dtype=WithDtype)), ((A,), dict(form="lo", dtype=WithDtype))):
        counts = []
        for f in (stock, W):
            counter[0] = 0
            _outcome(lambda: f(*args, **kw))
            counts.append(counter[0])
        if counts[0] == counts[1] and not guard(*args, **kw)[0]:
            cnt["caller_code_same_count"] += 1
        else:
            bad.append(f"caller code ran {counts[1]} times enabled vs {counts[0]} in stock ({kw})")
    return bad, cnt


def _certify(stock, W, n_cases, seed) -> CertResult:
    """Parts (1)-(3) of the certificate (see certificate()); W is the real enabled wrapper."""
    import numpy as np
    # ---- (1) minimal example
    A = np.array(MINIMAL_EXAMPLE["A"], dtype=float)
    x = np.array(MINIMAL_EXAMPLE["x"])
    vals = _exact_apply(A.tolist(), False, False, False, x[:, None].tolist())[0]
    right = [float(v) for v in vals[0]]
    s_fn = np.asarray(stock(A, form="function")(x))
    r_fn = W(A, form="function")(x)
    try:
        stock(A, form="lo") @ x
        stock_lo_raised = False
    except ValueError:
        stock_lo_raised = True
    try:
        lo = W(A, form="lo")
        r_lo = [(lo @ x).tolist(), lo.matvec(x).tolist()]
    except Exception as e:
        r_lo = [f"raised {type(e).__name__}"]
    if not (right == [-1.0, 0.0, 1.0] and s_fn.shape == (3, 3) and stock_lo_raised
            and r_fn.shape == (3,) and r_fn.tolist() == right and r_lo == [right, right]):
        return CertResult(False, f"minimal example: stock function shape {s_fn.shape}, stock lo raised "
                                 f"{stock_lo_raised}, replacement {r_fn.tolist()}, exact {right}")
    # ---- (2) the broken cases
    bad, bc = _broken_cases(stock, W)
    b3, c3 = _round3_cases(stock, W)
    b5, c5 = _round5_cases(stock, W)
    b6, c6 = _round6_cases(stock, W)
    bad += b3 + b5 + b6
    bc.update(c3)
    bc.update(c5)
    bc.update(c6)
    if bad or bc["neg_degree_identical"] != 64 or bc["neg_weight_right"] != 12 or \
            bc["narrow_cast_identical"] != 16 or bc["caller_code_same_count"] != 4 or \
            bc["self_loop_to_stock"] != 128 or bc["self_loop_ok_right"] != 64:
        return CertResult(False, f"broken cases: {len(bad)} failures (first: {bad[:3]}); {bc}")
    # ---- (3) fuzz
    rng = np.random.default_rng(seed)
    kinds = ("dense", "dense", "dense") + _SPARSE_TYPES
    gdts = (np.float64, np.float32, np.int64, np.int32)
    vdts = (np.float64, np.float32, np.int64, np.int32)
    dtopts = (None, np.float64, np.float32, np.dtype("float64"), np.dtype("float32"), "float64")
    calls = ("vec", "col", "block") + ("lo_matvec_vec", "lo_matvec_batch", "lo_matvec_col", "lo_at_vec")
    n_ok = n_stock_wrong = n_stock_right = n_identical = n_refused = n_to_stock = n_sq = 0
    bad = []
    for t in range(n_cases):
        n = 1 + int(rng.integers(0, 12))
        normed = bool(rng.integers(0, 2))
        symmetrized = bool(rng.integers(0, 2))
        use_out = bool(rng.integers(0, 2))
        return_diag = bool(rng.integers(0, 2))
        gdt = gdts[t % 4]
        lo_mode = bool(t % 2)
        form = "lo" if lo_mode else "function"
        big = rng.random() < 0.15                       # overflow-scale weights or vector values
        big_graph = big and bool(rng.integers(0, 2))
        lo_w = (-3 if (not normed or rng.random() < 0.3) else 0)   # normed graphs with negative weights too
        Gi = rng.integers(lo_w, 6, size=(n, n)) * (rng.random((n, n)) < rng.uniform(0.2, 0.9))
        if rng.random() < 0.15:
            Gi[rng.integers(0, n), :] = 0              # isolated / zero-degree nodes
        if rng.random() < 0.5:
            np.fill_diagonal(Gi, 0)                    # half without self loops (the rest: self loops 0-5)
        if big_graph:
            if np.dtype(gdt).kind == "f":
                Gd = Gi.astype(gdt) * gdt(1e300 if gdt is np.float64 else 1e37)
            else:
                Gd = (np.clip(Gi, -3, 3).astype(object) * (int(np.iinfo(gdt).max) // 3)).astype(gdt)
        else:
            Gd = Gi.astype(gdt)
        kind = kinds[int(rng.integers(0, len(kinds)))]
        G = _graph_container(Gd, kind)
        opts = dict(normed=normed, return_diag=return_diag, use_out_degree=use_out, symmetrized=symmetrized,
                    form=form, copy=bool(rng.integers(0, 2)))
        if rng.random() < 0.25:
            opts["dtype"] = dtopts[int(rng.integers(0, len(dtopts)))]
        call = calls[int(rng.integers(3, 7))] if lo_mode else calls[int(rng.integers(0, 3))]
        vdt = vdts[int(rng.integers(0, 4))]
        if call in ("vec", "col", "lo_matvec_vec", "lo_matvec_col", "lo_at_vec"):
            K = 1
        elif call == "lo_matvec_batch" and rng.random() < 0.3:
            K = n                                       # square row batch: stock's own result is kept
        else:
            K = 1 + int(rng.integers(1, 4))
        square = call == "lo_matvec_batch" and K == n
        Xi = rng.integers(-5, 6, size=(n, K))
        if big and not big_graph:
            if np.dtype(vdt).kind == "f":
                Xv = (Xi * (1e300 if vdt is np.float64 else 1e37)).astype(vdt)
            else:
                Xv = (np.clip(Xi, -3, 3).astype(object) * (int(np.iinfo(vdt).max) // 3)).astype(vdt)
        else:
            Xv = (Xi / 4.0 if np.dtype(vdt).kind == "f" else Xi).astype(vdt)
        ok, why = guard(G, **opts)
        cdt = np.dtype(np.float64) if (normed and Gd.dtype.kind != "f") else Gd.dtype
        narrows = opts.get("dtype") is not None and not np.can_cast(cdt, np.dtype(opts["dtype"]), "safe")
        if not ok:
            if not (big_graph or narrows or _outside_nodes(Gd.tolist(), normed, use_out, symmetrized)):
                bad.append(f"case {t}: guard refused an ordinary case ({why})")
                break
            # refused: the enabled call is stock's, bit for bit, with the same warnings, and counts as a fallback
            f0 = _core.stats(PATCH_ID)["fallback"]
            rr, rs = _outcome(lambda: W(G, **opts)), _outcome(lambda: stock(G, **opts))
            if _core.stats(PATCH_ID)["fallback"] - f0 != 1 or rr[0] != rs[0] or rr[2] != rs[2] or (
                    rr[0] == "exc" and rr[1] != rs[1]):
                bad.append(f"case {t}: refused call not handed to stock unchanged ({why})")
                continue
            n_refused += 1
            continue
        if _outside_nodes(Gd.tolist(), normed, use_out, symmetrized):
            bad.append(f"case {t}: guard passed a graph outside the node rules (self loop or normed degree)")
            break
        vals, mags, scl = _exact_apply(Gd.tolist(), normed, use_out, symmetrized, Xv.tolist())
        fdt = np.float64 if (normed and Gd.dtype.kind != "f") else Gd.dtype
        res_kind = np.result_type(fdt, Xv.dtype)
        exact = not normed and (res_kind.kind != "f" or not big)
        eps, eta = _bound_eps_eta(Gd.dtype, Xv.dtype, normed)
        kk = _k_of(G)

        def apply(make):
            def go():
                obj = make(G, **opts)
                op = obj[0] if return_diag else obj
                if call in ("vec",):
                    return op(Xv[:, 0])
                if call in ("col", "block"):
                    return op(Xv)
                if call == "lo_matvec_vec":
                    return op.matvec(Xv[:, 0])
                if call == "lo_at_vec":
                    return op @ Xv[:, 0]
                if call == "lo_matvec_col":
                    return op.matvec(Xv)
                return op.matvec(np.ascontiguousarray(Xv.T))   # lo_matvec_batch: rows are vectors
            return _outcome(go)

        def as_cols(out):
            o = np.asarray(out)
            if call in ("vec", "lo_matvec_vec", "lo_at_vec"):
                return o[:, None] if o.shape == (n,) else None
            if call == "lo_matvec_batch":
                return o.T if o.shape == (K, n) else None
            return o if o.shape == (n, K) else None

        def is_right(r):
            if r[0] != "ok":
                return False
            c = as_cols(r[1])
            return c is not None and _matches(c, vals, mags, exact, eps, n, kk, scl, eta)

        r0 = _core.stats(PATCH_ID)["replaced"]
        rr, rs = apply(W), apply(stock)
        if _core.stats(PATCH_ID)["replaced"] - r0 != 1:
            bad.append(f"case {t}: the guard passed but the enabled wrapper did not count one replaced call")
            continue
        r_right, s_right, same = is_right(rr), is_right(rs), _identical(rr, rs)
        if not big and not square:
            if not r_right:
                bad.append(f"case {t}: replacement != exact oracle ({kind}, {np.dtype(gdt).name}, {form}, {call}, "
                           f"normed={normed}, sym={symmetrized}, out={use_out})")
                continue
            # the documented array form must agree with the same oracle (sanity of the oracle itself)
            arr_opts = {k: v for k, v in opts.items() if k not in ("form", "return_diag", "dtype", "copy")}
            ac = np.asarray(stock(G, form="array", **arr_opts) @ Xv)
            if not _matches(ac, vals, mags, exact, eps, n, kk, scl, eta):
                bad.append(f"case {t}: array form disagrees with the oracle (oracle suspect)")
                continue
        elif not (r_right or same):
            bad.append(f"case {t}: {'square batch' if square else 'overflow-scale case'} neither right nor "
                       f"identical to stock ({kind}, {np.dtype(gdt).name}, {form}, {call}, normed={normed})")
            continue
        if square:
            if not same:
                bad.append(f"case {t}: square batch not identical to stock")
                continue
            n_sq += 1
        n_ok += 1
        if same and not r_right:
            n_to_stock += 1
        if not s_right:
            n_stock_wrong += 1
            continue
        n_stock_right += 1
        if same:
            n_identical += 1
        else:
            bad.append(f"case {t}: stock right but replacement not identical ({call})")
    if bad or n_identical != n_stock_right or n_stock_wrong == 0 or n_stock_right == 0 or n_sq == 0 \
            or n_refused == 0 or n_to_stock == 0:
        return CertResult(False, f"{len(bad)} failures (first: {bad[:3]}); checked {n_ok}/{n_cases}, refused "
                                 f"{n_refused}, stock wrong {n_stock_wrong}, stock right {n_stock_right}, identical "
                                 f"{n_identical}, square batches {n_sq}, sent to stock {n_to_stock}")
    return CertResult(True, f"minimal example reproduced (stock (3,3) / raises; exact [-1,0,1]; replacement exact); "
                            f"broken cases: square batches identical to stock {bc['square_batch_identical']}/200, "
                            f"overflow refused {bc['overflow_refused']} / identical to stock "
                            f"{bc['overflow_to_stock_identical']}, np.dtype instances right "
                            f"{bc['dtype_instance_right']}/16, negative-degree / cast-warning calls identical to "
                            f"stock {bc['neg_degree_identical']}/64, negative weight with positive degrees right "
                            f"{bc['neg_weight_right']}/12, narrowing dtype= under errstate identical to stock "
                            f"{bc['narrow_cast_identical']}/16, caller code run as often as in stock "
                            f"{bc['caller_code_same_count']}/4, self loops swamping a node's edges sent to stock "
                            f"{bc['self_loop_to_stock']}/128, self loops within the rule right "
                            f"{bc['self_loop_ok_right']}/64; fuzz {n_cases} cases: guard refused {n_refused} "
                            f"(overflow-scale, narrowing dtype=, a self loop or a normed degree outside the node "
                            f"rules; each identical to stock), checked {n_ok} (right or identical to stock; ordinary "
                            f"values right and array form = oracle), sent to stock {n_to_stock} (square batches "
                            f"{n_sq} identical); stock wrong or raising on {n_stock_wrong}; stock right on "
                            f"{n_stock_right}, replacement identical to stock on {n_identical}/{n_stock_right}")


def certificate(n_cases: int = 2400, seed: int = 20261207) -> CertResult:
    """Every call goes through the real enabled wrapper (scipy.sparse.csgraph.laplacian with the patch on):
    (1) the audit's minimal example: stock L(x) has shape (3, 3) and stock lo @ x raises, the exact answer is
    [-1, 0, 1] and the enabled call returns exactly that (function, lo @ x, lo.matvec);
    (2) the cases the hostile checks broke: square (n, n) row batches of a symmetric graph (bit-identical to stock),
    float/int overflow (refused by the guard or identical to stock), dtype= as np.dtype instances that do not narrow
    (right), the negative-degree normed graph and the cast-warning graph under warnings 'always' and 'error' for the
    cast warning (identical outcome and warning list to stock), a normed graph with a negative weight but positive
    degrees (right), a narrowing float32 cast under np.errstate(under='raise'/'warn') (identical to stock), and
    arguments with a metaclass __name__, a __class__ property or a dtype descriptor (refused; their code runs as
    often as in stock), the fifth check's graphs whose self loop swamps a node's other edges (sent to stock, build
    and 1-D apply identical) and a graph whose self loops keep the rule (right within the limits' bound);
    (3) a seeded fuzz of n_cases calls (n 1-12, dense and six sparse containers, four graph dtypes, all eight
    normed/symmetrized/use_out_degree combinations, normed graphs with negative weights, return_diag, dtype= incl.
    np.dtype instances, function and lo, 1-D vectors, (n,1) columns, (n,K) blocks, lo row batches incl. square
    ones; overflow-scale values): a refused call is stock's (status, warnings, one fallback counted); a passed call
    counts one replaced call and its result equals the exact oracle (exactly for non-normed integer graphs with
    integer vectors, else within the limits' rounding bound) or is
    bit-identical to stock; ordinary values outside a square batch are always right and the stock array form agrees
    with the oracle; wherever stock is right the enabled result is identical (type, dtype, shape, bits, warnings);
    (4) shadow mode (the real shadow wrapper) on the cast-warning and negative-degree graphs and on a normed graph
    whose shadow probe used to overflow (also under np.errstate(over='raise') and a RuntimeWarning 'error' filter):
    the caller gets stock's result and stock's warning list, and the ledger records no difference."""
    stock = _stock()
    try:
        with _enabled_wrapper() as W:
            res = _certify(stock, W, n_cases, seed)
    except Exception as e:
        return CertResult(False, f"could not run through the enabled wrapper: {type(e).__name__}: {e}")
    if not res.ok:
        return res
    bad, sc = _shadow_cases(stock)
    if bad:
        return CertResult(False, f"shadow mode: {len(bad)} failures (first: {bad[:2]})")
    k = sc["shadow_identical_warnings"]
    if k >= 0 and k != 20:
        return CertResult(False, f"shadow mode: {k}/20 calls identical to stock")
    return CertResult(True, res.detail + (f"; shadow mode: stock's warnings and nothing else in {k}/20 calls, "
                                          f"ledger without a difference" if k >= 0
                                          else "; shadow part skipped (patch already enabled)"))


# ------------------------------------------------------------------------------------------------ bench
def bench_workloads():
    """(name, args, kwargs) of laplacian calls: tiny, ordinary and large calls inside the guard (float and int32
    graphs, function and lo) and calls that fall back to stock. The report line of each in-guard workload also
    times applying the result: a 1-D vector (enabled) against stock's column path, and a 2-D block (pass-through)."""
    import numpy as np
    import scipy.sparse as sp
    rng = np.random.default_rng(7)
    T = (rng.random((10, 10)) < 0.4) * rng.random((10, 10))
    D = rng.random((500, 500)) * (rng.random((500, 500)) < 0.05)
    Di = rng.integers(0, 5, (500, 500)).astype(np.int32) * (rng.random((500, 500)) < 0.05)
    C = sp.random_array((2000, 2000), density=2e-3, format="csr", rng=rng)
    S = sp.random_array((20000, 20000), density=2e-4, format="csr", rng=rng)
    # no self loops (random diagonals can exceed a node's other edges, which the guard sends to stock)
    for M in (T, D, Di):
        np.fill_diagonal(M, 0)
    C = sp.triu(C, 1, format="csr") + sp.tril(C, -1, format="csr")
    S = sp.triu(S, 1, format="csr") + sp.tril(S, -1, format="csr")
    return [("tiny: dense 10-node graph, form='function'", (T,), {"form": "function"}),
            ("tiny: dense 10-node graph, form='lo'", (T,), {"form": "lo"}),
            ("dense 500-node graph, form='function'", (D,), {"form": "function"}),
            ("dense 500-node int32 graph, form='lo'", (Di,), {"form": "lo"}),
            ("csr 2000-node graph, normed, form='lo'", (C,), {"form": "lo", "normed": True}),
            ("large: csr 20000-node graph, normed+symmetrized, form='lo'", (S,),
             {"form": "lo", "normed": True, "symmetrized": True}),
            ("falls back: dense 10-node graph, form='array'", (T,), {}),
            ("falls back: csr 2000-node graph, form='array'", (C,), {})]


def _best_time(fn, reps=5):
    import time
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best


def _report(so, no, args, kwargs):
    """Measured now: applying the result to a 1-D vector (enabled) against stock's column path f(x[:, None]), and
    to an (n, 2) block (2-D pass-through), stock against enabled."""
    import numpy as np
    form = kwargs.get("form", "array")
    if form not in ("function", "lo"):
        return "falls back: the guard sends this call to stock"
    n = args[0].shape[0]
    x = np.linspace(-1.0, 1.0, n)
    X = np.stack([x, x[::-1]], axis=1)
    if form == "function":
        s1, e1 = (lambda: so(x[:, None])), (lambda: no(x))
        s2, e2 = (lambda: so(X)), (lambda: no(X))
    else:
        s1, e1 = (lambda: so.matmat(x[:, None])), (lambda: no @ x)
        s2, e2 = (lambda: so.matmat(X)), (lambda: no.matmat(X))
    same = bool(np.array_equal(np.asarray(s1())[:, 0], e1()))
    ts1, te1, ts2, te2 = _best_time(s1), _best_time(e1), _best_time(s2), _best_time(e2)
    return (f"apply 1-D: stock column path {ts1 * 1e6:.1f} us, enabled {te1 * 1e6:.1f} us (same bits: {same}); "
            f"apply (n, 2) block: stock {ts2 * 1e6:.1f} us, enabled {te2 * 1e6:.1f} us. Stock on a 1-D vector "
            f"returns an ({n}, {n}) array (function) or raises (lo)")


VERIFY_QUOTE = ""

# recorded on 7 Dec 2026 with core.target_pins() on this PC (CPython 3.13). The patch's own pins are unchanged.
PINS["1.18.1"].update({   # scipy-laplacian-function-form: scipy 1.18.1, target kind: function
    "target function source text (inspect.getsource)":
        "3d6dbca29dcee921886a68dab3847a4ba0625866d498b753ea0d1040c2e9b682",
    "target function code object, defaults, closure (cpython-313)":
        "3e0f79ecca35e9c35fee0fbf8ac05b2f0d35f559a0f809e76957963e369a09da",
})

PATCH = Patch(
    id=PATCH_ID,
    kind=WRONG_ANSWER_FIXED,
    module=_MODULE,
    qualname="laplacian",
    distribution="scipy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("scipy.sparse.csgraph.laplacian(form='function') applied to a 1-D vector returns an (n, n) broadcast "
           "array, and form='lo' raises on L @ x and L.matvec(x) for 1-D x, and L.matvec(x) also for (n, 1) columns "
           "and (k, n) row batches (k != n). With the patch these calls, inside the guard, return bit for bit what stock's own column path "
           "f(x[:, None])[:, 0] gives: L @ x exactly for non-normed integer graphs with integer vectors, otherwise "
           "L @ x within the rounding bound stated in the limits."),
    limits=("Inside the guard: csgraph an exact numpy ndarray or an exact scipy csr/csc/coo array or matrix (coo "
            "canonical), square, n >= 1, dtype float32/float64/int32/int64, finite weights; form 'function' or 'lo'; "
            "the bool options as exact bools; dtype= None, a str, np.float32/np.float64/np.int32/np.int64/float/int "
            "or a numpy dtype of those four, and a safe cast from the compute dtype. Arguments that are not of exact "
            "plain types go to stock. The guard also sends to stock: graphs whose degree sums could overflow; "
            "graphs with a node whose self loop |g_ii| (2 |g_ii| with symmetrized=True) exceeds T_i, both summed "
            "in float64, where T_i is the sum of "
            "|weights| of the node's other edges along the degree axis (both axes with symmetrized=True), so also "
            "a self loop at a node with T_i = 0; normed graphs with a node whose degree is below T_i / 4 or too "
            "small for stock's rounding to keep its sign; and dtype= values that narrow. The returned function or "
            "operator sends to the stock lambda: vectors that are not exact ndarrays of those four dtypes with "
            "finite values, vectors whose application could overflow, square (n, n) row batches, 2-D column "
            "blocks, batches with 3 or more dimensions, and lists and tuples passed to the function, and ndarray "
            "subclasses passed to the function or to L.matvec. All of these get stock's behaviour, wrong answers included. NOT stock are "
            "inputs that LinearOperator first turns into a plain ndarray: lists and tuples passed to L @ x, "
            "L.dot(x), L * x or L.matvec(x), and numpy ndarray subclasses (masked arrays, whose mask is dropped; "
            "memmaps; recarrays) passed to L @ x, L.dot(x) or L * x take the fixed path (stock raises there), as "
            "do other objects with __array__ passed to any of these four. "
            "Result dtype: int64 for non-normed integer graphs with integer vectors, float32 for float32 graphs "
            "with float32 vectors, float64 for every other pair of these dtypes; dtype= sets only lo.dtype and the "
            "returned diag. Rounding bound: |y_i - (L @ x)_i| <= 64 (k + 2) eps R_i + 64 (k + 2) S eta, where k is n for a "
            "dense graph and max(n, stored entries) for a sparse one; eps is the machine epsilon of float32 for "
            "float32 graphs and of float64 otherwise; eta is the smallest positive subnormal of the result dtype; "
            "W_ij = |g_ij| (+ |g_ji| with symmetrized=True) for j != i; d_i is the degree, read as 1 at an isolated "
            "node; R_i = T_i |x_i| + sum_j W_ij |x_j|, normed (T_i / d_i) |x_i| + sum_j W_ij |x_j| / sqrt(d_i d_j); "
            "S = max(1, B) max(1, N)^2 with B the largest sum of |g_ij| over a node's row and column and N the "
            "largest 1 / sqrt(d_i) (normed; 1 otherwise). The graph must not be modified after the call (stock's "
            "degrees go stale too). Names bound by 'from scipy.sparse.csgraph import laplacian' before enable() "
            "keep stock. Cost: knownwrong bench."),
    cert_test="tests/test_patch_scipy_laplacian_function_form.py",
    verify_quote="Inside the guard, f(x) of form='function' and L @ x, L.dot(x), L * x, L.matvec(x) of form='lo' on a plain 1-D float32/float64/int32/int64 ndarray return stock's column path f(x[:, None])[:, 0] bit for bit: exact for non-normed integer graphs with integer vectors, otherwise within the stated rounding bound; every other call gets stock's behaviour, and shadow mode returns stock's outcome.",
    verify_source="build record VERIFY6.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
    opt_in=False,
    aliases=(("scipy.sparse.csgraph", "laplacian"),),
    on_fallback=None,
    notes=("Shadow mode: the replacement's second build and the comparison's probes run under "
           "np.errstate(all='ignore'), so the caller sees stock's warnings only. lo.matvec on an (n, 1) column keeps "
           "stock's FutureWarning (scipy 1.18 reshapes columns to 1-D there)."),
    bench=bench_workloads,
    report=_report,
)
