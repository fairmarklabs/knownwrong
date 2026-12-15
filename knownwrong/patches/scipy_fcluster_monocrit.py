"""Patch: scipy.cluster.hierarchy.fcluster(Z, t, criterion='maxclust_monocrit', monocrit=MC) returns too few clusters.

Kind WRONG_ANSWER_FIXED. The cause: the Python fcluster only dispatches this criterion to the compiled
_hierarchy.cluster_maxclust_monocrit (its .pyx is not installed; the cause below is inferred from behaviour: a Python
transcription of it reproduces the installed binary), and that routine looks for the least threshold by
bisecting over the ROW INDEX i of MC (lo=-1, hi=n-1, threshold MC[mid], move by whether that threshold gives more than t
clusters, finish at MC[hi]). Bisection is a search for the least feasible threshold only when MC is non-decreasing in
row order, which holds for Z[:, 2] or maxdists of a monotone linkage but not for monocrit vectors that are monotone
along the TREE only (maxinconsts, maxRstat), so the cluster count is not monotone in i and the search can stop at a
larger feasible value such as the root's. The fix uses the documented definition directly: for a tree-monotone MC the
nodes with MC <= r are closed under taking descendants, so the count at r is n - #{MC <= r} and the least r with at most
t clusters is sorted(MC)[n - t - 1]; the clustering at that r is formed by the compiled routine behind the stock
'monocrit' criterion (which is right), and the stock answer itself is returned whenever it already is that clustering.
"""
from __future__ import annotations

import inspect
import sysconfig

from .. import core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_file, sha256_source

PID = "scipy-fcluster-monocrit"
CRITERION = "maxclust_monocrit"


def _sig_template(Z, t, criterion="inconsistent", depth=2, R=None, monocrit=None):   # stock fcluster's signature
    pass


_SIG = inspect.signature(_sig_template)


def _stock():
    """Stock fcluster. While the patch is active (enabled or shadowed): the callable the core captured at install,
    never the live name, so a spy or tracer put on top later is not called back. Only when it is not active (the
    certificate runs before install) the live name, which is stock then."""
    f = core.stock_callable(PID)
    if f is not None:
        return f
    import scipy.cluster.hierarchy._hierarchy_impl as impl
    f = impl.fcluster
    return getattr(f, "__forge_stock__", f)


def pin_values(stock) -> dict:
    import scipy.cluster.hierarchy._hierarchy_impl as impl
    return {
        "python fcluster (inspect.getsource)": sha256_source(stock),
        "compiled _hierarchy extension (file bytes, " + sysconfig.get_platform() + ")":
            sha256_file(impl._hierarchy.__file__),
    }


# proven on scipy 1.18.1 (CPython 3.13, win-amd64 build). The extension hash pins this exact binary build (it holds
# both the faulty cluster_maxclust_monocrit and the cluster_monocrit the fix relies on); another build is refused.
PINS = {
    "1.18.1": {
        "python fcluster (inspect.getsource)":
            "6151837667b788bc1302faf3172085fe021e8f8c6750a621e69dbdc82e3595f9",
        "compiled _hierarchy extension (file bytes, win-amd64)":
            "53b949ef54aa9beca204cd8f928b787e01f63d5426090fa06fed6811bdcee838",
    }
}


_INT_TYPES = None


def _int_types():
    """int and numpy's own integer scalar types (not bool), for core.exact_type: a subclass is none of these."""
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
        return False, f"guard error: {type(e).__name__}: {e}"


def _guard_checks(*args, **kwargs):
    crit = args[2] if len(args) > 2 else kwargs.get("criterion", "inconsistent")
    if not core.exact_type(crit, str) or crit != CRITERION:
        return False, "criterion is not 'maxclust_monocrit' (only that criterion is patched)"
    try:
        ba = _SIG.bind(*args, **kwargs)
    except TypeError:
        return False, "arguments do not bind to fcluster's signature (stock raises its own error)"
    a = ba.arguments
    Z, t, monocrit = a["Z"], a["t"], a.get("monocrit")
    if a.get("R") is not None or "depth" in a and not (core.exact_type(a["depth"], int) and a["depth"] == 2):
        return False, "depth or R given (outside the proven call shape)"
    import numpy as np
    if not (core.exact_type(Z, np.ndarray) and core.exact_type(monocrit, np.ndarray)):
        return False, "Z or monocrit is not a plain numpy array (lists, subclasses, array-API / lazy inputs go to stock)"
    if not core.exact_type(t, *_int_types()):
        return False, "t is not of an exact integer type (int or a numpy integer scalar; subclasses go to stock)"
    if Z.ndim != 2 or Z.shape[1] != 4 or Z.dtype != np.float64:
        return False, "Z is not a float64 linkage matrix"
    if Z.shape[0] < 2:
        return False, "Z has fewer than two rows (scipy validates nothing on one-row Z; n=2 has nothing to fix)"
    n = Z.shape[0] + 1
    if monocrit.dtype != np.float64 or monocrit.shape != (n - 1,):
        return False, "monocrit is not a float64 vector of length n-1 (stock does not check the length)"
    t = int(t)                                       # exact int or numpy integer: no code of the caller runs
    if not (1 <= t <= n - 1):
        return False, "t outside 1..n-1 (t >= n: no least threshold exists; t <= 0: no threshold is feasible)"
    if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(monocrit))):
        return False, "non-finite values in Z or monocrit"
    ch = Z[:, :2].copy()                             # contiguous copy of the child columns (finite, checked above)
    if not (ch.min() >= 0 and ch.max() <= 2 * n - 3):
        return False, "a child index is out of range 0 <= c < n + row (stock raises or reads out of bounds)"
    chi = ch.astype(np.intp)                         # values in 0..2n-3: no overflow, truncation only if fractional
    if not np.array_equal(chi, ch):
        return False, "a child index is not a whole number (scipy does not check; not a tree, outside the proof)"
    left, right = chi[:, 0], chi[:, 1]
    if not np.all(np.maximum(left, right) < n + np.arange(n - 1)):
        return False, "a child index is out of range 0 <= c < n + row (stock raises or reads out of bounds)"
    if not np.all(np.bincount(chi.ravel(), minlength=2 * n - 2) == 1):
        return False, "some node is not used exactly once as a child (not a tree; stock raises its own error)"
    # Now Z is a binary tree rooted at 2n-2. Distances and counts are validated by the stock call the replacement
    # makes first (scipy's own is_valid_linkage, throw=True): an invalid Z raises stock's own error, unchanged.
    ext = np.concatenate((np.full(n, -np.inf), monocrit))   # node v -> monocrit of v (leaves: -inf, no constraint)
    if not np.all(np.maximum(ext[left], ext[right]) <= monocrit):
        return False, "monocrit is not monotone along the tree (the documented precondition; behaviour undefined)"
    return True, ""


def _canon(T):
    """Labels renumbered by first appearance: two flat clusterings are the same partition iff canon() agrees."""
    import numpy as np
    _, first, inv = np.unique(T, return_index=True, return_inverse=True)
    rank = np.empty(first.size, dtype=np.intp)
    rank[np.argsort(first, kind="stable")] = np.arange(first.size)
    return rank[inv.ravel()]


def same_partition(S, C) -> bool:
    """True iff the label arrays S and C split the points the same way: each S label maps to one C label and back.
    O(n) with fcluster's labels (whole numbers 0..n); anything else goes through _canon."""
    import numpy as np
    n = S.shape[0]
    if S.shape != C.shape:
        return False
    if n == 0 or not (S.min() >= 0 and C.min() >= 0 and S.max() <= n and C.max() <= n):
        return np.array_equal(_canon(S), _canon(C))
    f = np.empty(n + 1, dtype=np.int64)
    g = np.empty(n + 1, dtype=np.int64)
    f[S] = C                                         # one of the C labels seen with each S label
    g[C] = S
    return bool(np.array_equal(f[S], C) and np.array_equal(g[C], S))


def least_threshold(monocrit, n: int, t: int) -> float:
    """Least r with at most t flat clusters, for a tree-monotone monocrit and 1 <= t <= n-1: the (n-t-1)-th smallest
    value (np.partition puts exactly the value sorted() would put at that position; ties are equal values)."""
    import numpy as np
    k = n - int(t) - 1
    return float(np.partition(monocrit, k)[k])


def monocrit_clusters(Z, monocrit, r: float, n: int):
    """Exactly what stock fcluster(Z, r, criterion='monocrit', monocrit=MC) computes once Z has been validated: the
    same compiled routine (pinned by file hash) on the same C-ordered float64 arrays and an int32 output, without
    validating Z a second time."""
    import numpy as np
    import scipy.cluster.hierarchy._hierarchy_impl as impl
    T = np.zeros((n,), dtype="i")
    impl._hierarchy.cluster_monocrit(np.ascontiguousarray(Z), np.ascontiguousarray(monocrit), T, float(r), int(n))
    return T


def replacement(*args, **kwargs):
    import numpy as np
    S = _stock()(*args, **kwargs)                    # validates Z (stock's own error if invalid) and gives stock's answer
    a = _SIG.bind(*args, **kwargs).arguments
    Z, t, monocrit = a["Z"], a["t"], a["monocrit"]
    n = Z.shape[0] + 1
    C = monocrit_clusters(Z, monocrit, least_threshold(monocrit, n, t), n)
    if np.array_equal(S, C) or same_partition(S, C):
        return S                                     # stock already right: its own array, untouched
    return C


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: identical arrays (same dtype, shape, labels). A difference marks a call where stock was wrong."""
    import numpy as np
    return (type(stock_out) is type(new_out) and stock_out.dtype == new_out.dtype
            and np.array_equal(stock_out, new_out))


# --------------------------------------------------------------------------------------------- exact oracle
def oracle(Z, monocrit, t):
    """Independent of scipy and of monotonicity: the documented rule taken literally. A non-singleton node c forms a
    flat cluster at threshold r when monocrit[i] <= r for every non-singleton i below and including c; the flat
    clusters are the maximal such nodes plus the leaves they leave uncovered. Tries r = -inf and every distinct
    monocrit value in increasing order (the count only changes at those values) and returns (r, partition as a
    tuple of first-appearance labels) for the least r giving at most t clusters."""
    n = len(Z) + 1
    kids = [(int(Z[i][0]), int(Z[i][1])) for i in range(n - 1)]
    mc = [float(v) for v in monocrit]
    submax = [0.0] * (n - 1)                         # max of monocrit over the non-singleton subtree of node n+i
    for i in range(n - 1):                           # children always have smaller row index in a valid linkage
        m = mc[i]
        for c in kids[i]:
            if c >= n and submax[c - n] > m:
                m = submax[c - n]
        submax[i] = m

    def partition(r):
        lab = [0] * n
        k = 0
        stack = [2 * n - 2]
        while stack:
            v = stack.pop()
            if v < n:
                k += 1
                lab[v] = k
                continue
            if submax[v - n] <= r:
                k += 1
                sub = [v]
                while sub:
                    u = sub.pop()
                    if u < n:
                        lab[u] = k
                    else:
                        sub.extend(kids[u - n])
                continue
            stack.extend(kids[v - n])
        return k, lab

    for r in [float("-inf")] + sorted(set(mc)):
        k, lab = partition(r)
        if k <= t:
            seen, out = {}, []
            for x in lab:
                out.append(seen.setdefault(x, len(seen)))
            return r, tuple(out)
    raise AssertionError("unreachable: the root's subtree max is feasible for t >= 1")


MINIMAL_X = [[-2.0], [-3.0], [1.0], [-3.0], [0.0], [6.0]]   # average linkage, MI = maxinconsts(Z, inconsistent(Z, 2))


def _monocrits(Z, rng, kind):
    import numpy as np
    from scipy.cluster import hierarchy as H
    n = Z.shape[0] + 1
    if kind == 0:
        return H.maxinconsts(Z, H.inconsistent(Z, int(rng.integers(1, 5))))
    if kind == 1:
        return H.maxdists(Z)
    if kind == 2:
        return H.maxRstat(Z, H.inconsistent(Z, int(rng.integers(1, 4))), int(rng.integers(0, 4)))
    v = rng.standard_normal(n - 1)                   # random values made tree-monotone, some with many ties
    if kind == 4:
        v = np.round(v * 2)
    for i in range(n - 1):
        for c in Z[i, :2].astype(int):
            if c >= n:
                v[i] = max(v[i], v[c - n])
    return v


ONE_ROW_BROKE = (([[3.0, 0.0, 1.0, 2.0]], [0.0]), ([[5.0, 7.0, 1.0, 2.0]], [0.0]), ([[1e300, 0.0, 1.0, 2.0]], [0.0]),
                 ([[2.0, 0.0, 1.0, 2.0]], [0.0]), ([[0.0, 1.0, 1.0, 2.0]], [0.5]))
FRACTIONAL_BROKE = ([[1, 2, .23, 2], [0, 4.5, 1.51, 3], [3, 6, 2.06, 4], [4, 7, 2.23, 5]], [-.828, .889, .889, .889], 3,
                    [1, 0, 0, 3, 4])


def _broken_cases(rng, trees):
    """The cases the hostile check broke, all of which must now be refused by the guard without raising or warning:
    (a) one-row Z (scipy validates nothing there);
    (b) the check's fractional-child example, plus every tree in `trees` with one child index moved by a fraction
    (child 4.5 is truncated to 4 by the compiled code, so it is not a tree); (c) random malformed calls (garbage
    child values incl. huge/negative/NaN, wrong shapes, short monocrit, odd t) where the guard only has to answer.
    (a) and (b) must be refused; (c) must only get an answer (a random call can be a real tree by chance).
    Returns (n_checked, failures). No stock call is made here: stock reads out of bounds on some of them."""
    import warnings
    import numpy as np
    calls = [((np.array(z), 1, CRITERION), {"monocrit": np.array(m)}) for z, m in ONE_ROW_BROKE]
    z, m, t, _ = FRACTIONAL_BROKE
    calls.append(((np.array(z, dtype=np.float64), t, CRITERION), {"monocrit": np.array(m)}))
    for Zk, MC in trees:
        Zf = Zk.copy()
        i, j = int(rng.integers(0, Zf.shape[0])), int(rng.integers(0, 2))
        Zf[i, j] += float(rng.choice([0.5, -0.5, 0.25, 1e-9]))
        calls.append(((Zf, int(rng.integers(1, Zf.shape[0] + 1)), CRITERION), {"monocrit": MC}))
    for _ in range(600):
        rows = int(rng.integers(0, 6))
        Zg = rng.choice([0.0, 1.0, 2.0, 3.0, 7.0, -1.0, 0.5, 1e300, -1e300, np.nan, np.inf, 4.0, 5.0], (rows, 4))
        mlen = max(0, rows + int(rng.integers(-1, 2)))
        mg = rng.choice([0.0, 1.0, -1.0, 2.0, np.nan], mlen)
        tg = [1, 0, -2, 2, 3, np.int64(2), np.uint8(1), 2.5, True][int(rng.integers(0, 9))]
        calls.append(((Zg, tg, CRITERION), {"monocrit": mg}))
    n_must_refuse = len(calls) - 600                 # the garbage calls may be a real tree by chance: answer only
    bad = []
    for idx, (a, kw) in enumerate(calls):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                res = guard(*a, **kw)
            except BaseException as e:  # noqa: BLE001
                res = ("raised", repr(e))
        if w or type(res) is not tuple or res[0] not in (True, False) or not isinstance(res[1], str) or \
                res[1].startswith("guard error") or (idx < n_must_refuse and res[0] is not False):
            bad.append((a[0].tolist(), res, [str(x.message) for x in w]))
    return n_must_refuse, len(calls) - n_must_refuse, bad


def _record(f, args, kwargs):
    """(result or None, (exception type, message) or None, [(warning category, text)]) of one call."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out, err = f(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001 - recorded and compared, never hidden
            out, err = None, (type(e), str(e))
    return out, err, [(x.category, str(x.message)) for x in w]


class _CountInt(int):
    """A t of an int subclass: must go to stock, with __int__ run exactly as often as stock runs it."""
    calls = 0

    def __int__(self):
        type(self).calls += 1
        return int.__int__(self)


def certificate(n_trees: int = 3000, seed: int = 20261207) -> CertResult:
    """Every call goes through the real enabled wrapper (core.enabled, the public alias scipy.cluster.hierarchy.fcluster)
    and is compared with stock's own result, error and warnings on the same arguments, recorded first:
    (1) the minimal failing example: stock 1 cluster for t=3, the oracle's least threshold gives 3, the enabled call 3;
    (2) seeded fuzz, n = 3..41, 7 linkage methods, ties, 5 kinds of monocrit, two values of t per tree: the guard
    accepts every case, the enabled call gives the oracle's partition on every case and the identical array (values,
    dtype, shape) to stock wherever stock's partition is the oracle's; no warning, arguments unchanged; stock wrong on
    at least one case;
    (3) the cases the hostile checks broke: a mock spy on _hierarchy_impl.fcluster (one call reaches the spy once and
    counts as one 'replaced'), a tree-shaped Z with a negative distance (stock's own error, counted as
    replacement_raised_like_stock), the fractional-child example, a keyword 'maxclust' call and a t of an int subclass
    (stock's array, counted as fallback, the subclass's __int__ run as often as by stock), one-row Z, fractional mutants of fuzz trees and random malformed calls (the guard refuses or only
    answers, never raising or warning; no stock call is made on these: stock reads out of bounds on some)."""
    import numpy as np
    from unittest import mock
    from scipy.cluster import hierarchy as H
    import scipy.cluster.hierarchy._hierarchy_impl as impl
    stock = _stock()
    Z = H.linkage(np.array(MINIMAL_X), "average")
    MI = H.maxinconsts(Z, H.inconsistent(Z, 2))
    _, part_min = oracle(Z, MI, 3)
    s_min = stock(Z, 3, CRITERION, monocrit=MI)
    if not (guard(Z, 3, CRITERION, monocrit=MI)[0] and len(set(s_min.tolist())) == 1 and len(set(part_min)) == 3):
        return CertResult(False, f"minimal example not reproduced: stock {s_min.tolist()}, oracle {part_min}")
    z, m, tf, expect = FRACTIONAL_BROKE
    frac = ((np.array(z, dtype=np.float64), tf, CRITERION), {"monocrit": np.array(m)})
    Zneg = Z.copy()
    Zneg[1, 2] = -1.0
    fallbacks = [frac, ((Z, 3), {"criterion": "maxclust"}), ((Z, _CountInt(3), CRITERION), {"monocrit": MI})]
    raising = ((Zneg, 3, CRITERION), {"monocrit": MI})
    _CountInt.calls = 0
    s_fb = [_record(stock, a, k) for a, k in fallbacks]
    s_int = _CountInt.calls
    s_raise = _record(stock, *raising)
    if s_fb[0][0] is None or s_fb[0][0].tolist() != expect or s_raise[1] is None:
        return CertResult(False, f"broken examples not reproduced: fractional {s_fb[0]}, negative distance {s_raise}")

    rng = np.random.default_rng(seed)
    methods = ("single", "complete", "average", "weighted", "centroid", "median", "ward")
    fz, kept = [], []
    guard_no = 0
    for k in range(n_trees):
        n = 3 + k % 39
        Xk = rng.standard_normal((n, 1 + k % 3))
        if k % 4 == 3:
            Xk = np.round(Xk)                        # ties in the linkage
        Zk = H.linkage(Xk, methods[k % 7])
        MC = np.asarray(_monocrits(Zk, rng, k % 5), dtype=np.float64)
        if k % 3 == 0:
            kept.append((Zk, MC))
        for t in sorted({int(rng.integers(1, n)), int(rng.integers(1, n))}):
            if not guard(Zk, t, CRITERION, monocrit=MC)[0]:
                guard_no += 1
                continue
            fz.append((Zk, t, MC, Zk.copy(), MC.copy(), oracle(Zk, MC, t)[1], _record(stock, (Zk, t, CRITERION),
                                                                                        {"monocrit": MC})))
    if guard_no or len(fz) < 2000:
        return CertResult(False, f"fuzz: guard refused {guard_no} real cases, {len(fz)} accepted")

    rep_wrong = stock_wrong = not_identical = other = 0
    with core.enabled(PID, certify=False):
        before = core.stats(PID)
        f = H.fcluster                               # the public alias, now the enabled wrapper
        g_min = _record(f, (Z, 3, CRITERION), {"monocrit": MI})
        if g_min[0] is None or tuple(_canon(g_min[0]).tolist()) != part_min or g_min[2]:
            return CertResult(False, f"minimal example through the wrapper: {g_min}")
        for Zk, t, MC, Z0, M0, part, (s, s_err, s_w) in fz:
            new, err, w = _record(f, (Zk, t, CRITERION), {"monocrit": MC})
            if err is not None or s_err is not None or w != s_w or not (np.array_equal(Zk, Z0) and
                                                                      np.array_equal(MC, M0)):
                other += 1
                continue
            if tuple(_canon(new).tolist()) != part:
                rep_wrong += 1
            if tuple(_canon(s).tolist()) != part:
                stock_wrong += 1
            elif not equal(s, new, (), {}):
                not_identical += 1
        _CountInt.calls = 0
        g_fb = [_record(f, a, k) for a, k in fallbacks]
        g_int = _CountInt.calls
        g_raise = _record(f, *raising)
        with mock.patch.object(impl, "fcluster", wraps=impl.fcluster) as spy:
            g_spy = _record(impl.fcluster, (Z, 3, CRITERION), {"monocrit": MI})
            spy_calls = spy.call_count
        delta = {c: v - before.get(c, 0) for c, v in core.stats(PID).items() if v != before.get(c, 0)}
    if rep_wrong or not_identical or other or stock_wrong == 0:
        return CertResult(False, f"fuzz {len(fz)} cases through the wrapper: wrong {rep_wrong}, differs from right "
                                 f"stock {not_identical}, error/warning/argument differences {other}, stock wrong "
                                 f"{stock_wrong}")
    for (s, s_err, s_w), (g, g_err, g_w) in zip(s_fb, g_fb):
        if s_err != g_err or s_w != g_w or not (type(s) is type(g) and s.dtype == g.dtype and np.array_equal(s, g)):
            return CertResult(False, f"a fall-back call differs from stock: {g} vs {s}")
    if g_raise[1:] != s_raise[1:] or g_raise[0] is not None:
        return CertResult(False, f"negative distance: enabled {g_raise[1:]}, stock {s_raise[1:]}")
    if spy_calls != 1 or g_spy[0] is None or tuple(_canon(g_spy[0]).tolist()) != part_min:
        return CertResult(False, f"spy on the target: called {spy_calls} times for one call, result {g_spy}")
    if g_int != s_int:
        return CertResult(False, f"t of an int subclass: __int__ ran {g_int} times enabled, {s_int} in stock")
    want = {"replaced": len(fz) + 2, "fallback": 3, "replacement_raised_like_stock": 1}
    if delta != want:
        return CertResult(False, f"counters {delta}, expected {want}")
    n_broke, n_garbage, bad = _broken_cases(rng, kept)
    if bad:
        return CertResult(False, f"broken cases: {len(bad)} of {n_broke + n_garbage} not answered cleanly, "
                                 f"first {bad[0]}")
    return CertResult(True, f"through the enabled wrapper: minimal example stock 1 cluster, enabled 3 = oracle; fuzz "
                            f"{len(fz)} (tree, t) cases = exact oracle, identical to stock on all "
                            f"{len(fz) - stock_wrong} where stock is right, stock wrong on {stock_wrong}, warnings and "
                            f"arguments as stock; spy on the target called once; invalid Z raises stock's error; "
                            f"fall-backs equal stock (t of an int subclass included, its __int__ run as often as by stock); {n_broke} broken inputs refused and {n_garbage} malformed calls "
                            f"answered by the guard without raising or warning")


def bench_workloads():
    """(name, args, kwargs) for bench.py: a tiny, an ordinary and a large call inside the guard (average linkage of
    random 5-D normal points), and calls that fall back to stock (keyword and positional 'maxclust', a non-monotone
    monocrit). t is always positional (report() reads args[1])."""
    import numpy as np
    from scipy.cluster import hierarchy as H

    def tree(n):
        return H.linkage(np.random.default_rng(n).standard_normal((n, 5)), "average")
    Zt = H.linkage(np.array(MINIMAL_X), "average")
    MIt = H.maxinconsts(Zt, H.inconsistent(Zt, 2))
    Zo = tree(200)
    MDo = H.maxdists(Zo)
    Zl = tree(5000)
    MCl = _monocrits(Zl, np.random.default_rng(1), 3)  # random values made monotone along the tree
    nonmono = MDo.copy()
    nonmono[-1] = nonmono.min() - 1.0                # root below its children: outside the guard
    return [
        ("tiny: the minimal example (maxinconsts), 6 points, t=3", (Zt, 3, CRITERION), {"monocrit": MIt}),
        ("ordinary: maxdists, 200 points, t=8", (Zo, 8, CRITERION), {"monocrit": MDo}),
        ("ordinary, keywords: maxdists, 200 points, t=8", (Zo, 8), {"criterion": CRITERION, "monocrit": MDo}),
        ("large: tree-monotone random monocrit, 5000 points, t=20", (Zl, 20, CRITERION), {"monocrit": MCl}),
        ("falls back: criterion='maxclust' as keyword, 200 points", (Zo, 8), {"criterion": "maxclust"}),
        ("falls back: 'maxclust' positional, 200 points", (Zo, 8, "maxclust"), {}),
        ("falls back: non-monotone monocrit, 200 points", (Zo, 8, CRITERION), {"monocrit": nonmono}),
    ]


# Target pins the core requires (the target's source text AND its code object), from core.target_pins().
PINS["1.18.1"].update({   # scipy-fcluster-monocrit: scipy 1.18.1, target kind: function
    "target function source text (inspect.getsource)":
        "6151837667b788bc1302faf3172085fe021e8f8c6750a621e69dbdc82e3595f9",
    "target function code object, defaults, closure (cpython-313)":
        "f564390caef3fd1a893eb8145d911eb9f553fd1793a7c87347535eb9566a8a3d",
})

PATCH = Patch(
    id="scipy-fcluster-monocrit",
    kind=WRONG_ANSWER_FIXED,
    module="scipy.cluster.hierarchy._hierarchy_impl",
    qualname="fcluster",
    distribution="scipy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("For a real tree linkage Z (plain native float64 ndarray, at least two rows, whole-number child indices, "
           "finite, valid for scipy), a plain native float64 monocrit of length exactly n-1 that is finite and monotone along the tree, a t of "
           "exact type int or one of numpy's own integer scalar types with 1 <= t <= n-1, and depth and R at their "
           "defaults, fcluster(criterion='maxclust_monocrit') returns the exact least-threshold clustering, where stock can "
           "return fewer clusters than that; wherever stock is already right, it returns stock's own array."),
    limits=("Only criterion='maxclust_monocrit' with a plain float64 numpy Z of at least two rows that is a real "
            "tree (whole-number child indices c with 0 <= c < n + row, each node used exactly once), all values "
            "finite, a plain float64 numpy monocrit of length n-1 that is finite and monotone along the tree, a t "
            "whose type is exactly int or a numpy integer type with 1 <= t <= n-1, and depth/R at their defaults. "
            "Inputs that are not of exact plain types go to stock: subclasses of int, of numpy integers or of "
            "ndarray included. Every other call runs stock unchanged, and stock can still be wrong or read out of "
            "bounds on some of them: one-row Z, fractional or out-of-range child indices, other criteria, lists, "
            "float32, big-endian, subclasses, array-API or lazy inputs, non-monotone monocrit, t <= 0 or t >= n. "
            "A tree-shaped Z with invalid distances or counts raises "
            "stock's own error: the replacement's first step is the stock call, which rejects it, and the core then "
            "runs stock again, so stock runs twice and the call is counted as replacement_raised_like_stock, not as "
            "replaced. The compiled cluster_maxclust_monocrit itself is not replaced: code that calls "
            "scipy.cluster.hierarchy._hierarchy directly is not covered, nor are names bound by "
            "'from scipy.cluster.hierarchy import fcluster' before enable(). The extension is pinned by its file "
            "hash, so only this exact build is accepted. A replaced call runs stock and then the compiled monocrit "
            "routine, and the guard's checks run before every 'maxclust_monocrit' call, so the enabled path costs "
            "more than stock; run knownwrong bench."),
    cert_test="tests/test_patch_scipy_fcluster_monocrit.py",
    verify_quote="For criterion='maxclust_monocrit' with a plain native float64 ndarray Z that is a valid tree linkage of at least two rows, a finite plain float64 monocrit of length n-1 that is monotone along the tree, t of exact type int or a numpy integer scalar with 1<=t<=n-1, and depth/R at their defaults, the enabled fcluster returns the exact least-threshold clustering. Where stock is already right, it returns stock's own array. Every other call runs stock unchanged.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
    opt_in=False,
    aliases=(("scipy.cluster.hierarchy", "fcluster"),),
    on_fallback=None,
    notes=("fclusterdata passes no monocrit, so its 'maxclust_monocrit' calls go to stock and raise stock's error. "
           "No warning is added on fall-back."),
    bench=bench_workloads,
    report=lambda so, no, args, kw: (f"clusters stock {len(set(so.tolist()))}, enabled {len(set(no.tolist()))} "
                                     f"(t={args[1]})"),
)
