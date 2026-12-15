"""Patch: sklearn.decomposition.PCA loses components on data far from the origin (solver 'covariance_eigh').

Kind WRONG_ANSWER_FIXED. Cause, read from the stock source (scikit-learn 1.9.1, decomposition/_pca.py,
PCA._fit_full): the 'covariance_eigh' branch, which svd_solver='auto' picks for tall data (n_samples >= 10 *
n_features, n_features <= 1000), forms the covariance WITHOUT centring the data, as C = (X.T @ X - n * mean mean^T)
/ (n - 1). Both terms are of size n * (mean**2 + spread**2) while their difference is of size n * spread**2, so the
rounding error of X.T @ X (about n * eps * (mean**2 + spread**2) per entry) is not small against the covariance once
|mean| / spread grows past about 1 / sqrt(eps); eigh then returns eigenvalues that are off by that much, small ones
are clipped to 0, and a component is lost (explained_variance_ [6.2, 0] where [8.7, 0.94] is right).

The right answer, from the documentation: explained_variance_ is "equal to n_components largest eigenvalues of the
covariance matrix of X" with n_samples - 1 degrees of freedom; the oracle computes that covariance exactly (Python
integers on the binary values of the floats) and its eigenvalues with mpmath at 200 bits. svd_solver='full' centres
the data first (X - mean is exact for values within a factor of 2 of the mean) and then takes an SVD; its error is
then dominated by the rounding of the mean, which the guard keeps below 1e-9 of the largest eigenvalue (the offset
limit below; the certificate checks the result against the oracle). What counts as "wrong" is the audit's
rule: some eigenvalue off by more than 1e-3 of itself (plus 1e-9 of the largest, for eigenvalues that are 0).

The fix. PCA.fit and PCA.fit_transform carry __wrapped__ (sklearn's _fit_context decorator), which the core refuses,
so the target is the plain method PCA._fit_full that both reach through PCA._fit. The guard lets through only calls
that would take the 'covariance_eigh' branch with plain arguments of _fit_full (exact PCA instance, X a plain native
float64 ndarray as scikit-learn's own conversion leaves it, with
n_samples >= n_features >= 1 and n_samples >= 2, numpy namespace) and for which a standard rounding-error bound
cannot rule out the fault: with S = sum of X**2 and T = sum of (X - column mean)**2, stock's eigenvalue error is at
most 16 * (n + p + 10) * eps * S / (n - 1) (Gram matrix, mean, subtraction and eigh's backward error), and when that is
at most half of 1e-9 * T / ((n - 1) * p) (a lower bound of 1e-9 * the largest eigenvalue) stock is right under the rule
above and runs untouched. Calls where every column is constant, where the total variance T / (n - 1) is below
1e-200 (squares of the spread underflow), or where the squared column means sum to more than
1e18 * T / ((n - 1) * p), also go to stock: the full SVD's error from rounding the mean (about
(eps * |mean|)**2) is only relied on up to that bound. Inside the guard the replacement recomputes stock's eigenvalues (the same operations as
stock) and the full-SVD answer privately, with numpy's floating-point warnings off. When every stock eigenvalue is
within the rule of the full-SVD one, or anything in that private work fails or is not finite, stock itself runs on
the call. Otherwise it sets exactly the attributes stock's 'full' branch sets (a transcription of it, with a copy of
X), and returns U = None like the 'covariance_eigh' branch, so fit_transform goes on through PCA._transform as stock
would.
"""
from __future__ import annotations

import inspect

from .. import core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source

PID = "sklearn-pca-offset"
SOLVER = "covariance_eigh"
REL = 1e-3          # the audit's rule: an eigenvalue is wrong when off by more than REL of itself ...
ABS = 1e-9          # ... plus ABS of the largest eigenvalue
EPS = 2.0 ** -53
ATTRS = ("mean_", "noise_variance_", "n_samples_", "n_components_", "components_", "explained_variance_",
         "explained_variance_ratio_", "singular_values_")       # what stock _fit_full sets, in stock's order


def _sig_template(self, X, n_components, xp, is_array_api_compliant):   # stock PCA._fit_full's signature
    pass


_SIG = inspect.signature(_sig_template)


def _mods():
    import sklearn.decomposition._pca as M
    import sklearn.externals.array_api_compat.numpy as npc
    return M, npc


def _stock():
    """Stock PCA._fit_full: while the patch is active the callable the core captured at install (rule c); before
    install (the certificate's own stock runs) the function in the class, which is stock then."""
    f = core.stock_callable(PID)
    if f is not None:
        return f
    M, _ = _mods()
    f = M.PCA.__dict__["_fit_full"]
    return getattr(f, "__forge_stock__", f)


def pin_values(stock) -> dict:
    M, _ = _mods()
    from sklearn.decomposition._base import _BasePCA
    return {
        "PCA._fit_full (inspect.getsource)": sha256_source(stock),
        # PCA._fit picks the solver and calls _fit_full; fit and fit_transform call _fit (sources of the functions
        # under sklearn's _fit_context decorator); _BasePCA._transform finishes fit_transform when U is None.
        "PCA._fit (inspect.getsource)": sha256_source(M.PCA.__dict__["_fit"]),
        "PCA.fit (inspect.getsource)": sha256_source(M.PCA.__dict__["fit"]),
        "PCA.fit_transform (inspect.getsource)": sha256_source(M.PCA.__dict__["fit_transform"]),
        "_BasePCA._transform (inspect.getsource)": sha256_source(_BasePCA.__dict__["_transform"]),
        # what the transcription of the 'full' branch calls
        "svd_flip (inspect.getsource)": sha256_source(M.svd_flip),
        "_infer_dimension (inspect.getsource)": sha256_source(M._infer_dimension),
        "_assess_dimension (inspect.getsource)": sha256_source(M._assess_dimension),
        "scipy.linalg.svd as seen by _pca (inspect.getsource)": sha256_source(M.linalg.svd),
    }


# proven on scikit-learn 1.9.1 (CPython 3.13, scipy 1.18.1, numpy 2.5.3). Compiled LAPACK/BLAS are not pinned.
PINS = {
    "1.9.1": {
        "PCA._fit_full (inspect.getsource)":
            "80750d3be45650c6e03c5f63ed53775d89f6be9a21636241e5e19d6ae64ec6b4",
        "PCA._fit (inspect.getsource)":
            "86cf29400fb6bd43a9699736a2d5ff02c76340d8737460fe0a6626982b015a03",
        "PCA.fit (inspect.getsource)":
            "ee96deb4c245bf92c77585f0e7ae4b27c1093056bb08f85b5abc621fa5480729",
        "PCA.fit_transform (inspect.getsource)":
            "6deeadccb7a1ccb892beb6733647796000a1ebbbd8c89fbf5ca7a734b7258fb3",
        "_BasePCA._transform (inspect.getsource)":
            "cbbca1d047f6e3bf09dc80c91be68c258f1d4ead908775ba47bffec847201fb1",
        "svd_flip (inspect.getsource)":
            "59b4131436ac2b2fdba655e43a8c515f286294b827e1016bd1dbbd63cdb86311",
        "_infer_dimension (inspect.getsource)":
            "cc192ea1b2dd18587defbcafaf915481a320ffd3ecace8e535745ce869de92d2",
        "_assess_dimension (inspect.getsource)":
            "905cbb726653897fdece4c21ee3fa3e8cff811570ce67141907697adcc12cf20",
        "scipy.linalg.svd as seen by _pca (inspect.getsource)":
            "1475e31d0621a7ad11bbbf2371116429e9efdfb2de1b14f10b347713def18789",
    }
}

_INT_TYPES = None


def _int_types():
    """int and numpy's own integer scalar types (not bool), for core.exact_type."""
    global _INT_TYPES
    if _INT_TYPES is None:
        import numpy as np
        out = [int]
        for name in ("byte", "ubyte", "short", "ushort", "intc", "uintc", "long", "ulong", "longlong", "ulonglong",
                     "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "intp", "uintp"):
            ty = getattr(np, name, None)
            if type(ty) is type and issubclass(ty, np.integer) and not any(ty is u for u in out):
                out.append(ty)
        _INT_TYPES = tuple(out)
    return _INT_TYPES


def guard(*args, **kwargs):
    """Never raises: any exception inside the checks sends the call to stock. Every argument's type is tested by
    identity first (core.exact_type), so an argument that is not of an exact plain type goes to stock."""
    try:
        return _guard_checks(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 - a guard must answer, never raise
        return False, f"guard error: {type(e).__name__}"


def _guard_checks(*args, **kwargs):
    import numpy as np
    M, npc = _mods()
    try:
        a = _SIG.bind(*args, **kwargs).arguments
    except TypeError:
        return False, "arguments do not bind to _fit_full's signature"
    self, X, nc, xp, api = a["self"], a["X"], a["n_components"], a["xp"], a["is_array_api_compliant"]
    if not core.exact_type(self, M.PCA):
        return False, "the estimator is not exactly sklearn's PCA (subclasses go to stock)"
    d = self.__dict__
    solver = d.get("_fit_svd_solver") if type(d) is dict else None
    if not (core.exact_type(solver, str) and solver == SOLVER):
        return False, "the solver is not 'covariance_eigh' (only that branch is patched)"
    if xp is not npc or api is not False:
        return False, "not the plain numpy namespace (array-API inputs go to stock)"
    if not core.exact_type(X, np.ndarray):
        return False, "X is not a plain numpy array (sparse, subclasses go to stock)"
    if X.ndim != 2 or X.dtype.char != "d" or not X.dtype.isnative:   # char, not ==: longdouble == float64 on Windows
        return False, "X is not a 2-D native float64 array (float32, longdouble and others go to stock)"
    n, p = X.shape
    if not (p >= 1 and n >= 2 and n >= p):
        return False, "shape outside n_samples >= n_features >= 1, n_samples >= 2"
    if core.exact_type(nc, str):
        if nc != "mle":
            return False, "n_components is a string other than 'mle'"
    elif core.exact_type(nc, *_int_types()):
        if not 0 <= int(nc) <= p:
            return False, "n_components out of range (stock raises its own error)"
    elif core.exact_type(nc, float, np.float64):
        if not 0.0 < float(nc) < 1.0:
            return False, "a float n_components outside (0, 1)"
    else:
        return False, "n_components is not of an exact plain type (int, numpy integer, float in (0, 1), 'mle')"
    with np.errstate(all="ignore"):
        if not np.isfinite(X).all():
            return False, "non-finite values in X"
        amax = float(np.abs(X).max())
        if not 1e-100 <= amax <= 1e100:
            return False, "values outside 1e-100 <= max|X| <= 1e100 (squares could overflow or underflow)"
        S = float(np.einsum("ij,ij->", X, X))
        mu = X.mean(axis=0)
        M2 = float(np.dot(mu, mu))
        Xc = X - mu
        T = float(np.einsum("ij,ij->", Xc, Xc))
    if not (T > 0.0 and T / (n - 1) >= 1e-200):
        return False, "no spread (every column constant) or a spread too small to square"
    if 32e9 * (n + p + 10) * EPS * p * S <= T:
        return False, "rounding bound: covariance_eigh is right here (offset small against the spread)"
    if M2 > 1e18 * T / ((n - 1) * p):
        return False, "offset above 1e9 times the spread: the patch does not use the full SVD beyond that bound"
    return True, ""


def _stock_eigenvalues(X, xp):
    """The eigenvalues stock's 'covariance_eigh' branch computes (the same operations, in the same order)."""
    n = X.shape[0]
    mean = xp.mean(X, axis=0)
    mean = xp.reshape(xp.asarray(mean), (-1,))
    C = X.T @ X
    C -= n * xp.reshape(mean, (-1, 1)) * xp.reshape(mean, (1, -1))
    C /= n - 1
    ev, _ = xp.linalg.eigh(C)
    ev = xp.flip(xp.reshape(xp.asarray(ev), (-1,)), axis=0)
    ev[ev < 0.0] = 0.0
    return ev


def _full_branch(X, n_components, xp):
    """Transcription of stock _fit_full with solver 'full', copy=True and numpy input (scikit-learn 1.9.1, pinned):
    ({attribute: value} as stock would set them, S, Vt). The guard has validated n_components."""
    M, _ = _mods()
    n_samples, n_features = X.shape
    mean_ = xp.mean(X, axis=0)
    mean_ = xp.reshape(xp.asarray(mean_), (-1,))
    X_centered = xp.asarray(X, copy=True)
    X_centered -= mean_
    U, S, Vt = M.linalg.svd(X_centered, full_matrices=False)
    explained_variance_ = (S**2) / (n_samples - 1)
    U, Vt = M.svd_flip(U, Vt, u_based_decision=False)
    components_ = Vt
    total_var = xp.sum(explained_variance_)
    explained_variance_ratio_ = explained_variance_ / total_var
    singular_values_ = xp.asarray(S, copy=True)
    if type(n_components) is str:                    # 'mle' (the guard admits no other string)
        n_components = M._infer_dimension(explained_variance_, n_samples)
    elif 0 < n_components < 1.0:
        ratio_cumsum = xp.cumulative_sum(explained_variance_ratio_)
        n_components = (xp.searchsorted(ratio_cumsum, xp.asarray(n_components, device=M.device(ratio_cumsum)),
                                        side="right") + 1)
    if n_components < min(n_features, n_samples):
        noise_variance_ = xp.mean(explained_variance_[n_components:])
    else:
        noise_variance_ = 0.0
    out = {
        "mean_": mean_,
        "noise_variance_": noise_variance_,
        "n_samples_": n_samples,
        "n_components_": n_components,
        "components_": xp.asarray(components_[:n_components, :], copy=True),
        "explained_variance_": xp.asarray(explained_variance_[:n_components], copy=True),
        "explained_variance_ratio_": xp.asarray(explained_variance_ratio_[:n_components], copy=True),
        "singular_values_": xp.asarray(singular_values_[:n_components], copy=True),
    }
    return out, explained_variance_, S, Vt


def _all_finite(vals) -> bool:
    import numpy as np
    for v in vals:
        if not np.all(np.isfinite(np.asarray(v, dtype=np.float64))):
            return False
    return True


def stock_is_off(ev_stock, ev_full) -> bool:
    """The audit's rule, measured against the full-SVD eigenvalues: some eigenvalue off by more than
    REL * itself + ABS * the largest."""
    import numpy as np
    top = float(ev_full[0])
    return bool(np.any(np.abs(ev_stock - ev_full) > REL * ev_full + ABS * top))


def _decide(X, n_components, xp):
    """None: stock runs. Otherwise (attributes, S, Vt) of the 'full' branch."""
    import numpy as np
    with np.errstate(all="ignore"):
        try:
            ev_s = _stock_eigenvalues(X, xp)
            attrs, ev_f, S, Vt = _full_branch(X, n_components, xp)
        except Exception:  # noqa: BLE001 - e.g. LinAlgError, a math domain error in 'mle': stock decides
            return None
        if ev_s.shape != ev_f.shape or not (float(ev_f[0]) > 0.0):
            return None
        if not _all_finite([ev_s, ev_f, S, Vt] + [attrs[k] for k in ("mean_", "noise_variance_", "components_",
                                                                    "explained_variance_",
                                                                    "explained_variance_ratio_",
                                                                    "singular_values_")]):
            return None
        if not stock_is_off(ev_s, ev_f):
            return None
    return attrs, S, Vt


def _clone(self):
    """A shallow copy of an exact PCA instance (no code of the instance runs)."""
    M, _ = _mods()
    c = object.__new__(M.PCA)
    c.__dict__.update(self.__dict__)
    return c


def replacement(self, X, n_components, xp, is_array_api_compliant):
    import numpy as np
    stock = _stock()
    dec = _decide(X, n_components, xp)
    shadow = core.in_shadow()
    if dec is None:
        if shadow:                       # stock already ran on self and warned: work on a copy, warn nothing
            with np.errstate(all="ignore"):
                return stock(_clone(self), X, n_components, xp, is_array_api_compliant)
        return stock(self, X, n_components, xp, is_array_api_compliant)
    attrs, S, Vt = dec
    if not shadow:
        for k in ATTRS:
            setattr(self, k, attrs[k])
    return None, S, Vt, X, False, xp


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: the returned (U, S, Vt, X, x_is_centered, xp) are identical (S and Vt by type, dtype, shape and
    values). S and Vt carry the explained variances and the components, so a difference marks a replaced call."""
    import numpy as np

    def same_arr(a, b):
        if a is None or b is None:
            return a is b
        return (type(a) is type(b) and a.dtype == b.dtype and a.shape == b.shape
                and bool(np.array_equal(a, b, equal_nan=True)))
    return (type(stock_out) is tuple and type(new_out) is tuple and len(stock_out) == len(new_out) == 6
            and same_arr(stock_out[0], new_out[0]) and same_arr(stock_out[1], new_out[1])
            and same_arr(stock_out[2], new_out[2]) and stock_out[3] is new_out[3]
            and stock_out[4] is new_out[4] and stock_out[5] is new_out[5])


# --------------------------------------------------------------------------------------------- exact oracle
def exact_covariance(X):
    """The sample covariance (n - 1 degrees of freedom) of the float64 array X, exactly, as Fractions: every float is
    an integer times a power of two, so the sums are Python integers."""
    from fractions import Fraction
    n, p = X.shape
    cols = []
    for j in range(p):
        rs = [float(v).as_integer_ratio() for v in X[:, j].tolist()]
        D = max(b for _, b in rs)
        cols.append(([a * (D // b) for a, b in rs], D))
    sums = [sum(c) for c, _ in cols]
    C = [[None] * p for _ in range(p)]
    for i in range(p):
        for j in range(i, p):
            ci, Di = cols[i]
            cj, Dj = cols[j]
            s = sum(x * y for x, y in zip(ci, cj))
            C[i][j] = C[j][i] = Fraction(n * s - sums[i] * sums[j], n * (n - 1) * Di * Dj)
    return C


def exact_eigenvalues(X):
    """Eigenvalues of the exact covariance, largest first, as floats: mpmath's eigsy at 200 bits in a context of its
    own (the global mpmath precision is not touched)."""
    from mpmath.ctx_mp import MPContext
    ctx = MPContext()
    ctx.prec = 200
    C = exact_covariance(X)
    p = len(C)
    A = ctx.matrix(p, p)
    for i in range(p):
        for j in range(p):
            A[i, j] = ctx.mpf(C[i][j].numerator) / ctx.mpf(C[i][j].denominator)
    E = ctx.eigsy(A, eigvals_only=True)
    vals = sorted((E[i] for i in range(p)), reverse=True)
    return [float(v) if v > 0 else 0.0 for v in vals]


def oracle_says_off(ev, exact) -> bool:
    """The audit's rule against the exact eigenvalues."""
    top = exact[0]
    return any(abs(float(g) - t) > REL * t + ABS * top for g, t in zip(ev, exact))


def _off_with_slack(ev, exact) -> bool:
    """The rule against the exact eigenvalues with room for the rounding of the full SVD itself (a kept stock answer
    was judged against the full-SVD eigenvalues, which differ from the exact ones by rounding)."""
    top = exact[0]
    return any(abs(float(g) - t) > (REL * t + ABS * top) * (1 + 1e-6) + 1e-12 * top for g, t in zip(ev, exact))


MINIMAL_SEED, MINIMAL_SHAPE = 0, (500, 2)


def minimal_X():
    import numpy as np
    return np.random.default_rng(MINIMAL_SEED).normal(size=MINIMAL_SHAPE) * [3, 1] + 1e8


def tie_case():
    """(X, PCA keyword arguments) of hostile check 1's case 2964: uint32 data, offset 1e7, four exactly equal
    eigenvalues, 'mle', explicit covariance_eigh, copy=False, a strided view. Stock's eigenvalues are off; the 'full'
    computation raises a math domain error in 'mle', so stock's own result is kept."""
    import numpy as np
    n, p = 2199, 4
    H = np.zeros((n, p))
    for j in range(p):
        H[2 * j, j] = 1.0
        H[2 * j + 1, j] = -1.0
    big = np.zeros((2 * n, 2 * p), dtype=np.uint32)
    big[::2, ::2] = (H + 1e7).astype(np.uint32)
    return big[::2, ::2], {"n_components": "mle", "svd_solver": SOLVER, "copy": False}


def tiny_spread_X():
    """Hostile check 2: float64, n=500, p=2, spread 1e-105, offset 1e-97. max|X| is within 1e-100..1e100, but the
    total variance is below 1e-200: the guard sends it to stock, which stays wrong there."""
    import numpy as np
    rng = np.random.default_rng(5)
    return rng.standard_normal((500, 2)) * 1e-105 * np.array([1.0, 2.0]) + 1e-97


def mle_both_raise_X(reps=36):
    """Hostile check 2: three-feature tie design repeated reps times, offset 1e7. Inside the guard, stock is off and
    raises a math domain error in 'mle'; the 'full' fit raises it too, so the enabled fit raises stock's error."""
    import numpy as np
    p = 3
    H = np.zeros((2 * p, p))
    for j in range(p):
        H[2 * j, j], H[2 * j + 1, j] = 1.0, -1.0
    return np.tile(H, (reps, 1)) + 1e7


def converted_inputs(X):
    """Inputs that scikit-learn's own validation turns into a native float64 ndarray before PCA._fit_full: a list,
    big-endian float64 and float32, an ndarray subclass, and int64 (X rounded)."""
    import numpy as np

    class _Sub(np.ndarray):
        pass
    return [("list", X.tolist()), ("big-endian float64", X.astype(">f8")),
            ("big-endian float32", X.astype(">f4")), ("ndarray subclass", X.view(_Sub)),
            ("int64", np.round(X).astype(np.int64))]


def fuzz_case(rng, k):
    """(X, PCA keyword arguments) for case k: 1 to 4 features, offsets from 0 to 3e9 per column, scales 1e-3 to 1e3,
    some rank-deficient or integer-valued data, all n_components kinds, the explicit solver and whiten."""
    import numpy as np
    p = 1 + k % 4
    n = 10 * p + int(rng.integers(0, 50))
    scale = rng.choice([1.0, 1e-3, 10.0, 1e3], size=p)
    off = [0.0, 1e8, 1e4, 1e5, 1e6, 1e7, 1e8, -1e8, 1e3, 3e9, 1e6, -1e7, 1e5][k % 13] * (1.0 + rng.random(p))
    X = rng.standard_normal((n, p)) * scale + off
    if k % 7 == 3 and p >= 2:
        X[:, 1] = X[:, 0]
    if k % 11 == 5:
        X = np.round(X)
    kw = {}
    kind = k % 5
    if kind == 1 and p > 1:
        kw["n_components"] = p - 1
    elif kind == 2 and p > 1:
        kw["n_components"] = "mle"
    elif kind == 3:
        kw["n_components"] = 0.9
    elif kind == 4:
        kw["n_components"] = 0.5
    if k % 6 == 1:
        kw["svd_solver"] = SOLVER
    if k % 9 == 2:
        kw["whiten"] = True
    return np.ascontiguousarray(X), kw


def fitted_state(est):
    """The attributes a PCA fit sets (incl. _fit_svd_solver and n_features_in_)."""
    return {k: est.__dict__.get(k, "<unset>") for k in ATTRS + ("_fit_svd_solver", "n_features_in_")}


def same_value(a, b) -> bool:
    """Identical: same type, and for arrays the same dtype, shape and values (NaN equal to NaN)."""
    import numpy as np
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))
    if isinstance(a, (float, np.floating)):
        return bool(a == b or (a != a and b != b))
    return bool(a == b)


def same_state(s1, s2, skip=()) -> bool:
    return all(same_value(s1[k], s2[k]) for k in s1 if k not in skip)


def _spectrum(PCA, X, kw, rec):
    """All explained variances of a fit of X with kw's solver: from the recorded fit when it kept every component,
    else from a fit with n_components=None."""
    st, err, _ = rec
    if err is None and "n_components" not in kw:
        return st["explained_variance_"]
    return _record(lambda: PCA(svd_solver=kw.get("svd_solver", "auto")).fit(X).explained_variance_)[0]


def _record(f):
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out, err = f(), None
        except Exception as e:  # noqa: BLE001
            out, err = None, (type(e), str(e))
    return out, err, [(x.category, str(x.message)) for x in w]


def _odd_guard_calls():
    """Calls the guard must answer (False) without raising or warning."""
    import numpy as np
    M, npc = _mods()

    class Sub(M.PCA):
        pass
    est = M.PCA()
    est._fit_svd_solver = SOLVER
    sub = Sub()
    sub._fit_svd_solver = SOLVER
    full = M.PCA()
    full._fit_svd_solver = "full"
    X = minimal_X()
    nanX = X.copy()
    nanX[3, 1] = np.nan
    return [
        (est, X.astype(np.float32), None, npc, False), (est, X[:, 0], 1, npc, False), (est, X[:1], 1, npc, False),
        (est, np.empty((0, 2)), 0, npc, False), (est, X[:3].T.copy(), 1, npc, False), (est, nanX, 2, npc, False),
        (est, X * 1e95, 2, npc, False), (est, X * 1e-110, 2, npc, False), (sub, X, 2, npc, False),
        (full, X, 2, npc, False), (est, X, 2, np, False), (est, X, 2, npc, True), (est, X, 3, npc, False),
        (est, X, -1, npc, False), (est, X, 1.5, npc, False), (est, X, True, npc, False), (est, X, "auto", npc, False),
        (est, X.astype(">f8"), 2, npc, False), (est, X.view(np.ma.MaskedArray), 2, npc, False),
        (est, np.full((20, 2), 1e8), 2, npc, False), (est, X.tolist(), 2, npc, False), (object(), X, 2, npc, False),
        (est, X.astype(np.longdouble), 2, npc, False),
    ]


def certificate(n_cases: int = 2600, seed: int = 20261207) -> CertResult:
    """Through the real enabled wrapper (public PCA().fit and fit_transform), compared with stock's own result,
    error and warnings recorded first on the same arguments:
    (1) the minimal example: stock's explained variances are off by the audit's rule against the exact oracle, the
    enabled fit's are not, and equal what PCA(svd_solver='full') sets;
    (2) seeded fuzz: every enabled fit is within the rule of the exact eigenvalues; where stock is within the rule,
    the enabled fit sets identical attributes and fit_transform returns the identical array; where it is not, the
    enabled fit sets exactly the attributes PCA(svd_solver='full') sets (except _fit_svd_solver) and fit_transform
    equals that estimator's transform(X); stock is off on at least one case; warnings and errors as stock's, X unchanged;
    (3) odd calls the guard answers with False without raising or warning;
    (4) hostile check 1's cases: the tie case (tie_case) passes the guard and gives stock's own result, error and
    warnings; the array-likes of converted_inputs are fixed (the 'full' answer, no warning);
    (5) hostile check 2's cases: tiny_spread_X (total variance below 1e-200, stock off) is refused by the guard and
    gives stock's own result; mle_both_raise_X with 'mle' (stock off, stock and 'full' raise) raises stock's error
    and warnings inside the guard."""
    import numpy as np
    from sklearn.decomposition import PCA

    X0 = minimal_X()
    ex0 = exact_eigenvalues(X0)
    s0 = PCA().fit(X0)
    if s0._fit_svd_solver != SOLVER or not oracle_says_off(s0.explained_variance_, ex0):
        return CertResult(False, f"minimal example not reproduced: stock {s0.explained_variance_.tolist()}, "
                                 f"exact {ex0}")
    rng = np.random.default_rng(seed)
    cases = []
    for k in range(n_cases):
        X, kw = fuzz_case(rng, k)
        X0c = X.copy()
        ex = exact_eigenvalues(X)
        st = _record(lambda: fitted_state(PCA(**kw).fit(X)))
        ft = _record(lambda: PCA(**kw).fit_transform(X))
        spec = _spectrum(PCA, X, kw, st)
        cases.append((X, X0c, kw, ex, oracle_says_off(spec, ex), st, ft))
    full0 = fitted_state(PCA(svd_solver="full").fit(X0))
    # hostile check 1: the tie case (stock off, 'full' fails: stock's result kept) and converted array-likes (fixed)
    Xt, kwt = tie_case()
    Xt0 = Xt.copy()
    Xtf = np.array(Xt, dtype=np.float64)
    if not oracle_says_off(_record(lambda: PCA(svd_solver=SOLVER).fit(Xt).explained_variance_)[0],
                           exact_eigenvalues(Xtf)) or \
            _record(lambda: PCA(n_components="mle", svd_solver="full").fit(Xtf))[1] is None:
        return CertResult(False, "tie case not reproduced: stock within the rule or 'full' does not fail")
    tie_st = _record(lambda: fitted_state(PCA(**kwt).fit(Xt)))
    tie_ft = _record(lambda: PCA(**kwt).fit_transform(Xt))
    conv = []
    for label, A in converted_inputs(X0):
        Af = np.array(A, dtype=np.float64)
        if not oracle_says_off(PCA().fit(A).explained_variance_, exact_eigenvalues(Af)):
            return CertResult(False, f"converted input {label}: stock is not off")
        ref = PCA(svd_solver="full").fit(Af)
        conv.append((label, A, fitted_state(ref), ref.transform(Af)))
    # hostile check 2: total variance below 1e-200 (stock off, guard sends it to stock) and 'mle' where stock and
    # 'full' both raise a math domain error (stock off: the enabled fit raises stock's error)
    Xs = tiny_spread_X()
    if not oracle_says_off(PCA().fit(Xs).explained_variance_, exact_eigenvalues(Xs)):
        return CertResult(False, "tiny-spread case not reproduced: stock within the rule")
    tiny_st = _record(lambda: fitted_state(PCA().fit(Xs)))
    tiny_ft = _record(lambda: PCA().fit_transform(Xs))
    Xm = mle_both_raise_X()
    if not oracle_says_off(PCA().fit(Xm).explained_variance_, exact_eigenvalues(Xm)) or \
            _record(lambda: PCA(n_components="mle", svd_solver="full").fit(Xm))[1] is None:
        return CertResult(False, "'mle' case not reproduced: stock within the rule or 'full' does not fail")
    mle_st = _record(lambda: PCA(n_components="mle").fit(Xm))
    if mle_st[1] is None:
        return CertResult(False, "'mle' case not reproduced: stock does not raise")

    stock_off = repl_wrong = differs_right = not_full = other = outside = bound_wrong = 0
    _, npc = _mods()
    probe = PCA()
    probe._fit_svd_solver = SOLVER
    with core.enabled(PID, certify=False):
        g0 = fitted_state(PCA().fit(X0))
        if oracle_says_off(g0["explained_variance_"], ex0) or not same_state(g0, full0, skip=("_fit_svd_solver",)):
            return CertResult(False, f"minimal example enabled: {g0['explained_variance_'].tolist()}, exact {ex0}")
        n0 = core.stats(PID)["replaced"]
        gt_st = _record(lambda: fitted_state(PCA(**kwt).fit(Xt)))
        gt_ft = _record(lambda: PCA(**kwt).fit_transform(Xt))
        if core.stats(PID)["replaced"] != n0 + 2 or not np.array_equal(Xt, Xt0) or \
                gt_st[1:] != tie_st[1:] or gt_ft[1:] != tie_ft[1:] or \
                (tie_st[1] is None and not same_state(gt_st[0], tie_st[0])) or \
                (tie_ft[1] is None and not same_value(gt_ft[0], tie_ft[0])):
            return CertResult(False, "tie case: the enabled fit is not stock's own result inside the guard")
        for label, A, ref_state, ref_t in conv:
            g = _record(lambda: (fitted_state(PCA().fit(A)), PCA().fit_transform(A)))
            if g[1] is not None or g[2] or not (same_state(g[0][0], ref_state, skip=("_fit_svd_solver",)) and
                                                same_value(g[0][1], ref_t)):
                return CertResult(False, f"converted input {label}: the enabled fit is not the 'full' answer")
        g_tiny = guard(probe, Xs, Xs.shape[1], npc, False)
        n1 = dict(core.stats(PID))
        gt2 = _record(lambda: fitted_state(PCA().fit(Xs)))
        gf2 = _record(lambda: PCA().fit_transform(Xs))
        n2 = dict(core.stats(PID))
        if g_tiny[0] is not False or "spread too small" not in g_tiny[1] or n2["replaced"] != n1["replaced"] or \
                gt2[1:] != tiny_st[1:] or gf2[1:] != tiny_ft[1:] or tiny_st[1] is not None or \
                not same_state(gt2[0], tiny_st[0]) or not same_value(gf2[0], tiny_ft[0]):
            return CertResult(False, "tiny-spread case: not sent to stock, or the enabled fit differs from stock")
        gm = _record(lambda: PCA(n_components="mle").fit(Xm))
        n3 = dict(core.stats(PID))
        if gm[1:] != mle_st[1:] or n3["replacement_raised_like_stock"] != n2["replacement_raised_like_stock"] + 1:
            return CertResult(False, "'mle' case where 'full' also raises: the enabled fit is not stock's error "
                                     "inside the guard")
        for X, X0c, kw, ex, off, (st, st_err, st_w), (ft, ft_err, ft_w) in cases:
            gs, gs_err, gs_w = _record(lambda: fitted_state(PCA(**kw).fit(X)))
            gf, gf_err, gf_w = _record(lambda: PCA(**kw).fit_transform(X))
            if not np.array_equal(X, X0c):
                other += 1
                continue
            inside, why = guard(probe, X, kw.get("n_components", X.shape[1]), npc, False)
            if not inside:                   # stock's own answer, error and warnings
                outside += 1
                if not (gs_err == st_err and gf_err == ft_err and gs_w == st_w and gf_w == ft_w and
                        (st_err is not None or (same_state(gs, st) and same_value(gf, ft)))):
                    differs_right += 1
                if why.startswith("rounding bound") and off:
                    bound_wrong += 1         # the a-priori bound sent a call to stock where stock is off
                continue
            if not off:
                if gs_err != st_err or gf_err != ft_err or gs_w != st_w or gf_w != ft_w or (
                        st_err is None and not (same_state(gs, st) and same_value(gf, ft))):
                    differs_right += 1
                continue
            stock_off += 1                   # stock off by the rule (it may also raise, e.g. 'mle' math domain error)
            if _off_with_slack(_spectrum(PCA, X, kw, (gs, gs_err, gs_w)), ex):
                repl_wrong += 1
            fe = _record(lambda: PCA(svd_solver="full", **{k: v for k, v in kw.items() if k != "svd_solver"}).fit(X))
            if fe[1] is not None or gs_err is not None or gf_err is not None:
                other += 1
                continue
            if not (same_state(gs, fitted_state(fe[0]), skip=("_fit_svd_solver",)) and
                    same_value(gf, fe[0].transform(X))):
                not_full += 1
        odd = _odd_guard_calls()
        bad = []
        for a in odd:
            res, err, w = _record(lambda: guard(*a))
            if err is not None or w or type(res) is not tuple or res[0] is not False or "guard error" in res[1]:
                bad.append((type(a[1]).__name__, res, err, w))
    if repl_wrong or differs_right or not_full or other or bound_wrong or stock_off == 0 or \
            len(cases) - outside < 2000:
        return CertResult(False, f"fuzz {len(cases)}: enabled off the exact eigenvalues {repl_wrong}, differs from "
                                 f"stock where it should not {differs_right}, replaced but not the 'full' answer "
                                 f"{not_full}, error/argument differences {other}, rounding bound wrong "
                                 f"{bound_wrong}, stock off {stock_off}")
    if bad:
        return CertResult(False, f"odd guard calls: {len(bad)} not refused cleanly, first {bad[0]}")
    return CertResult(True, f"through the enabled wrapper: minimal example stock {s0.explained_variance_.tolist()}, "
                            f"enabled = exact {ex0} by the rule; fuzz {len(cases)}: {outside} outside the guard "
                            f"identical to stock (stock within the rule wherever the rounding bound sent it there), "
                            f"{len(cases) - outside - stock_off} inside where stock is within the rule identical "
                            f"to stock (value, error, warnings), {stock_off} inside where it is not: the 'full' "
                            f"answer, within the rule of the exact eigenvalues; {len(odd)} odd calls refused by "
                            f"the guard without raising or warning; tie case ('full' fails) inside the guard: stock's "
                            f"own result; {len(conv)} converted array-likes: the 'full' answer; total variance "
                            f"below 1e-200: stock; 'mle' where 'full' also raises: stock's error")


def bench_workloads():
    """(name, args, kwargs): the arguments of PCA._fit_full (the estimator first)."""
    import numpy as np
    M, npc = _mods()

    def est():
        e = M.PCA()
        e._fit_svd_solver = SOLVER
        return e
    r = np.random.default_rng(3)
    tiny = r.standard_normal((20, 2)) * [3, 1] + 1e8
    ordinary = r.standard_normal((2000, 10)) + 1e8
    kept = r.standard_normal((2000, 10)) + 1e3
    large = r.standard_normal((200000, 20)) + 1e8
    centred = r.standard_normal((2000, 10))
    return [
        ("tiny: 20 x 2, offset 1e8 (replaced)", (est(), tiny, 2, npc, False), {}),
        ("ordinary: 2000 x 10, offset 1e8 (replaced)", (est(), ordinary, 10, npc, False), {}),
        ("ordinary: 2000 x 10, offset 1e3 (inside the guard, stock kept)", (est(), kept, 10, npc, False), {}),
        ("large: 200000 x 20, offset 1e8 (replaced)", (est(), large, 20, npc, False), {}),
        ("falls back: 2000 x 10 centred data (rounding bound)", (est(), centred, 10, npc, False), {}),
        ("falls back: 2000 x 10 float32, offset 1e3", (est(), kept.astype(np.float32), 10, npc, False), {}),
    ]


# Target pins the core requires (the target's source text AND its code object), from core.target_pins().
PINS["1.9.1"].update({   # sklearn-pca-offset: scikit-learn 1.9.1, target kind: function
    "target function source text (inspect.getsource)":
        "80750d3be45650c6e03c5f63ed53775d89f6be9a21636241e5e19d6ae64ec6b4",
    "target function code object, defaults, closure (cpython-313)":
        "e8b8479543111b18e3302b83941cd7d7f3bb5287fad1a5b0b2ea4057e8c37397",
})

PATCH = Patch(
    id=PID,
    kind=WRONG_ANSWER_FIXED,
    module="sklearn.decomposition._pca",
    qualname="PCA._fit_full",
    distribution="scikit-learn",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("PCA.fit and PCA.fit_transform that reach the 'covariance_eigh' solver (svd_solver='auto' on tall data, "
           "or 'covariance_eigh' with n_samples >= n_features, n_samples >= 2) with float64 data after "
           "scikit-learn's own conversion, finite with 1e-100 <= max|X| <= 1e100, a total variance (sum of the "
           "column variances) of at least 1e-200, n_components None, an int (not a bool), a float in (0, 1) or 'mle', and squared column means summing to at most 1e18 "
           "times the total variance / n_features: where stock's eigenvalues are off by more than 1e-3 of themselves "
           "plus 1e-9 of the largest (judged against the full SVD), the fit sets what svd_solver='full' sets, unless "
           "that 'full' computation fails or is not finite (then stock's result is kept, still wrong); elsewhere "
           "stock's own result."),
    limits=("Only the 'covariance_eigh' branch of PCA._fit_full with an exact PCA instance, a plain native float64 "
            "ndarray X with n_samples >= n_features >= 1 and n_samples >= 2, finite values with 1e-100 <= max|X| <= "
            "1e100, the plain numpy namespace, and n_components of an exact int, numpy integer, float or np.float64 "
            "type or 'mle'. Everything else runs stock unchanged: data that stays float32 after scikit-learn's "
            "conversion (the same fault there), sparse input, array-API inputs, other solvers, subclasses of PCA; "
            "X is first converted by scikit-learn, so lists, integer, big-endian and ndarray-subclass inputs such as "
            "np.memmap that become a native float64 ndarray are covered. Stock also runs, and stays wrong where it "
            "is wrong, when every column is constant, when the total variance (sum of the column variances) is "
            "below 1e-200, and when the squared column means sum to more than 1e18 times the total variance "
            "divided by n_features (the patch does not use the full SVD beyond that bound). "
            "Arguments of PCA._fit_full that are not of exact plain types go to stock. Inside the guard "
            "stock's result is kept when its eigenvalues are within 1e-3 of themselves plus 1e-9 of the largest, "
            "so smaller errors of covariance_eigh remain, in explained variances and in components_; it is also kept "
            "when the full-SVD computation fails or is not finite (for example a math domain error of 'mle' on "
            "equal eigenvalues). Where stock's own 'mle' fit raises a math domain error on data it gets wrong and "
            "the 'full' fit succeeds, the enabled fit returns the 'full' answer instead. A replaced fit keeps _fit_svd_solver = 'covariance_eigh', leaves X unchanged even "
            "with copy=False, and fit_transform goes on through PCA._transform as stock's covariance_eigh branch "
            "does (not U * S as the 'full' solver's fit_transform). A fit inside the guard computes the Gram matrix and an SVD privately and, when "
            "stock is kept, runs stock as well (twice when stock raises: same error, warnings and state); run "
            "knownwrong bench. That cost is why the patch is opt-in: when (n_samples + n_features + 10) * "
            "n_features is above about 281,500 the rounding bound sends no call to stock, so every such fit "
            "pays it, also where stock is right. Names bound to PCA._fit_full before enable() "
            "are not covered."),
    cert_test="tests/test_patch_sklearn_pca_offset.py",
    verify_quote="With the patch enabled, PCA.fit and fit_transform that reach the 'covariance_eigh' solver on float64 data far from the origin give the full-SVD explained variances and components. The guard limits this to finite data, total variance at least 1e-200, and squared means at most 1e18 x total variance / n_features. Everywhere else, and where stock is within 1e-3 of itself plus 1e-9 of the largest eigenvalue, stock's own result runs unchanged.",
    verify_source="build record VERIFY3.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
    opt_in=True,
    aliases=(),
    on_fallback=None,
    notes=("When the PCA fit that TSNE(init='pca') or NeighborhoodComponentsAnalysis(init='pca') makes itself takes "
           "the 'covariance_eigh' solver, it reaches PCA._fit_full and gets the fix. No warning is added."),
    bench=bench_workloads,
)
