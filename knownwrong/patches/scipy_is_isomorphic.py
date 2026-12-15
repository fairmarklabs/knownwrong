"""Patch: scipy.cluster.hierarchy.is_isomorphic says True for flat clusterings that are not the same partition.

Kind WRONG_ANSWER_FIXED. Cause, read from the stock source (scipy 1.18.1, _hierarchy_impl.py, is_isomorphic):
stock sorts both label arrays by T1 and then compares, position by position, the cyclic change flags
"T1[i] != T1[i+1]" with "T2[i] != T2[i+1]". That proves every T1 cluster carries one T2 label, and that T2 labels
differ between T1 clusters that sit next to each other in sorted order (plus the last/first wrap pair), but it never
checks that T1 clusters which are NOT neighbours get different T2 labels. So ([0,1,2,3], [0,1,0,1]) passes: the map
0->0, 1->1, 2->0, 3->1 changes at every step, yet it is not one-to-one and the two partitions differ.

Consequence used by the proof: when the two partitions ARE the same, every flag pair agrees (inside a cluster both
are False, at every boundary and at the wrap both are True), so stock answers True. Stock can only be wrong by saying
True where the answer is False. The replacement computes the exact answer (one sort by T1, the T2 label is constant
on each T1 cluster, and the T2 labels of the clusters are pairwise distinct) and returns it as numpy.bool, the type
stock returns, so wherever stock is right the two are identical.

Lists/tuples: numpy's conversion can change values (distinct ints above 2**53 collapse when they become float64),
and then stock and any replacement answer about different labels than the user passed, wrong in both directions.
The guard therefore admits a list only when its conversion keeps every value exactly.
"""
from __future__ import annotations

import threading
import time

from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source


def pin_values(stock) -> dict:
    import scipy.cluster.hierarchy._hierarchy_impl as impl
    return {
        "is_isomorphic (inspect.getsource)": sha256_source(stock),
        # the helpers stock runs first; the guard relies on what they do for plain numpy/list input
        "scipy._lib._array_api._asarray (inspect.getsource)": sha256_source(impl._asarray),
        "array_namespace (inspect.getsource)": sha256_source(impl.array_namespace),
    }


# proven on scipy 1.18.1 (CPython 3.13, numpy 2.5.3). The three pinned functions are pure Python. numpy's compiled
# sort and comparisons, which stock and the replacement both run, are not pinned.
PINS = {
    "1.18.1": {
        "is_isomorphic (inspect.getsource)":
            "e94b6d3363e1009130dc98b8caa889c1c2485cdfacdbc5c05c6452f44ae51835",
        "scipy._lib._array_api._asarray (inspect.getsource)":
            "1a997f4457c0435403e51ade6cb92d49dba9fac4ce23c640931ccb2a2505264b",
        "array_namespace (inspect.getsource)":
            "7779506a77c2b6a9d8a87271935fb52bc4d890ecaf780676b320ed02f4f55d59",
    }
}

# dtype characters the proof covers: bool, all fixed-width integers, float16/32/64. Not longdouble, complex,
# strings, objects, datetimes, structured.
_DTYPE_CHARS = "?bBhHiIlLqQnNpPefd"


# Every type test below is by identity (core.exact_type / core.all_exact, "is" on type objects): no hashing and
# no == on a type, so no metaclass code of the caller runs, and a subclass never passes for its base.
_SCALARS = None         # tuple of the exact element types a list/tuple may hold (kept referenced)
_FLOATS = None          # the float types among them


def _scalar_types():
    import numpy as np
    return (bool, int, float, np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32,
            np.uint64, np.intc, np.uintc, np.long, np.ulong, np.longlong, np.ulonglong, np.float16, np.float32,
            np.float64)


def _lossless(T, a) -> bool:
    """True when every element of the list/tuple T equals, exactly, the value numpy stored for it in a.
    Every element is already of an exact type in _SCALARS. Python's == between int and float compares the exact
    values (no rounding); numpy scalars are first turned into Python scalars with .item(), which is exact for
    every type in _SCALARS. NaN never passes (NaN != NaN)."""
    orig = [x if (type(x) is int or type(x) is bool or type(x) is float) else x.item() for x in T]
    return orig == a.tolist()


def _one_type(T) -> bool:
    """All elements of the list/tuple T have the same exact type (identity test)."""
    if not T:
        return True
    t0 = type(T[0])
    for x in T:
        if type(x) is not t0:
            return False
    return True


def _label_array(T):
    """(array, "") when T is in the proven domain, else (None, reason). Plain ndarray, or a list/tuple of plain
    Python/numpy scalars whose numpy conversion keeps every value exactly; 1-D; native byte order; dtype in
    _DTYPE_CHARS; floats without NaN."""
    global _SCALARS, _FLOATS
    import numpy as np
    from ..core import all_exact, exact_type
    if exact_type(T, np.ndarray):
        a = T
    elif exact_type(T, list, tuple):
        if _SCALARS is None:
            _FLOATS = (float, np.float16, np.float32, np.float64)
            _SCALARS = _scalar_types()
        if not all_exact(T, *_SCALARS):
            return None, "a list/tuple holding something other than plain bool/int/float scalars"
        try:
            a = np.asarray(T)
        except Exception as e:  # e.g. an int that fits no numpy integer: stock gives its own answer or error
            return None, f"numpy cannot convert the list ({type(e).__name__})"
        # The conversion can lose information: ints above 2**53 next to floats, negatives next to ints >= 2**63,
        # np.int64 next to np.uint64 all become float64, and distinct ints can collapse to one float. Only a
        # list of one element type whose values land in that type's own kind is exact without looking; anything
        # else is compared value by value with its original, and any change sends the call to stock.
        if a.dtype.kind in "biu" or (a.dtype.kind == "f" and all_exact(T, *_FLOATS)):
            if not _one_type(T) and not _lossless(T, a):
                return None, "the list's numpy conversion changes a value (outside the proven domain)"
        elif a.dtype.kind == "f":
            if not _lossless(T, a):
                return None, ("the list's numpy conversion changes a value (for example an int above 2**53 "
                              "turned into float64); outside the proven domain")
    else:
        return None, ("not a plain numpy array or list/tuple (subclasses, array-API, lazy and other inputs go "
                      "to stock)")
    d = a.dtype
    if d.char not in _DTYPE_CHARS or d.fields is not None or not d.isnative:
        return None, f"dtype {d} is outside the proven domain"
    if a.ndim != 1:
        return None, "not one-dimensional (stock raises its own ValueError)"
    if d.kind == "f" and a.size and np.isnan(a).any():
        return None, "NaN labels (NaN is unequal to itself; outside the proven domain)"
    return a, ""


# The guard hands its converted arrays to the replacement that the wrapper calls right after it, in the same
# thread, with the same objects, so list/tuple input is converted once when the call is replaced. A list that
# falls back can be converted by the guard and then again by stock.
_HANDOFF = threading.local()


def _guard(*args, **kwargs):
    if kwargs:
        if len(args) == 0 and set(kwargs) == {"T1", "T2"}:
            T1, T2 = kwargs["T1"], kwargs["T2"]
        elif len(args) == 1 and set(kwargs) == {"T2"}:
            T1, T2 = args[0], kwargs["T2"]
        else:
            return False, "extra or unknown arguments (stock raises its own TypeError)"
    elif len(args) == 2:
        T1, T2 = args
    else:
        return False, "not exactly two arguments (stock raises its own TypeError)"
    a, why = _label_array(T1)
    if a is None:
        return False, "T1: " + why
    b, why = _label_array(T2)
    if b is None:
        return False, "T2: " + why
    if a.shape != b.shape:
        return False, "T1 and T2 differ in length (stock raises its own ValueError)"
    if a is not T1 or b is not T2:
        _HANDOFF.last = (T1, T2, a, b, len(T1), len(T2))
    return True, ""


def guard(*args, **kwargs):
    """Never raises: any error inside the checks sends the call to stock."""
    _HANDOFF.last = None
    try:
        return _guard(*args, **kwargs)
    except Exception as e:
        _HANDOFF.last = None
        return False, f"guard error: {type(e).__name__}: {e}"


def _same_partition(a, b):
    """Exact test on two 1-D label arrays of equal length: does T1[i]==T1[j] <-> T2[i]==T2[j] hold for all i, j?
    Returns numpy.bool."""
    import numpy as np
    if a.shape[0] < 2:
        return np.True_
    idx = np.argsort(a, kind="stable")
    s1 = a[idx]
    s2 = b[idx]
    new1 = s1[1:] != s1[:-1]                   # a new T1 cluster starts at i+1
    if (s2[1:] != s2[:-1])[~new1].any():       # T2 label changes inside a T1 cluster: not a function T1 -> T2
        return np.False_
    reps = np.sort(np.concatenate((s2[:1], s2[1:][new1])))   # the T2 label of each T1 cluster
    return np.all(reps[1:] != reps[:-1])        # pairwise distinct: the map is one-to-one


def replacement(*args, **kwargs):
    import numpy as np
    if kwargs:
        T1 = kwargs["T1"] if "T1" in kwargs else args[0]
        T2 = kwargs["T2"]
    else:
        T1, T2 = args
    last = getattr(_HANDOFF, "last", None)
    _HANDOFF.last = None
    if (last is not None and last[0] is T1 and last[1] is T2 and last[4] == len(T1) and last[5] == len(T2)):
        return _same_partition(last[2], last[3])
    return _same_partition(np.asarray(T1), np.asarray(T2))


def _raw(seq) -> list:
    """The raw label values as exact Python scalars (numpy scalars via .item(), which is exact)."""
    import numpy as np
    if hasattr(seq, "tolist") and not isinstance(seq, (list, tuple)):
        return seq.tolist()
    return [x.item() if isinstance(x, np.generic) else x for x in seq]


def oracle(T1, T2) -> bool:
    """Exact, independent of numpy's sort and of numpy's list conversion: the label map must be a function in both
    directions (Python dicts over the exact raw values)."""
    l1 = _raw(T1)
    l2 = _raw(T2)
    if len(l1) != len(l2):
        raise ValueError("lengths differ")
    f, g = {}, {}
    for x, y in zip(l1, l2):
        if f.setdefault(x, y) != y or g.setdefault(y, x) != x:
            return False
    return True


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: same type and same truth value. A difference marks a call where stock said True wrongly."""
    return type(stock_out) is type(new_out) and bool(stock_out) == bool(new_out)


MINIMAL_EXAMPLE = ([0, 1, 2, 3], [0, 1, 0, 1])
AUDIT_EXAMPLE = ([0, 1, 2, 3], [0, 1, 0, 2])


def _stock():
    import scipy.cluster.hierarchy._hierarchy_impl as impl
    return getattr(impl.is_isomorphic, "__forge_stock__", impl.is_isomorphic)


def _fuzz_case(rng, t):
    """One seeded pair of label arrays. Mixes: same partition relabelled, one cluster split or merged, independent
    random labels; many dtypes; ndarray, list and tuple inputs; strided views."""
    import numpy as np
    n = int(rng.integers(0, 41)) if t % 7 else int(rng.integers(0, 6))
    k = int(rng.integers(1, 9))
    a = rng.integers(0, k, n)
    mode = t % 4
    if mode in (0, 1):                      # same partition, relabelled by a random one-to-one map
        perm = rng.permutation(64)[:k] * int(rng.choice([1, -1, 3]))
        b = perm[a]
        if mode == 1 and n >= 2:            # then break it: merge two clusters or split one element off
            i, j = rng.integers(0, n, 2)
            if rng.random() < 0.5:
                b = np.where(b == b[i], b[j], b)
            else:
                b = b.copy()
                b[i] = 1000 + int(rng.integers(0, 3))
    elif mode == 2:                         # independent labels, few values (where stock fails most)
        b = rng.integers(0, int(rng.integers(1, 5)), n)
    else:                                   # cluster-sized relabel with non-adjacent collisions
        m = rng.integers(0, max(1, k // 2) + 1, k)
        b = m[a]
    dts = (np.int64, np.int32, np.int8, np.uint8, np.uint16, np.uint64, np.int16, np.float64, np.float32,
           np.float16, np.bool_)
    da, db = dts[int(rng.integers(0, len(dts)))], dts[int(rng.integers(0, len(dts)))]
    if da is np.bool_:
        a = a % 2
    if db is np.bool_:
        b = np.abs(b) % 2
    if np.dtype(da).kind == "u":
        a = np.abs(a)
    if np.dtype(db).kind == "u":
        b = np.abs(b)
    A = np.asarray(a).astype(da)
    B = np.asarray(b).astype(db)
    form = t % 5
    if form == 1:
        A, B = A.tolist(), B.tolist()
    elif form == 2:
        A, B = tuple(A.tolist()), B
    elif form == 3:                         # strided views
        A = np.repeat(A, 2)[::2]
        B = np.repeat(B, 2)[::2]
    return A, B


def _broken_cases():
    """The hostile check's cases where numpy's list conversion loses information (stock wrong both ways)."""
    import numpy as np
    return [([2**53, 2**53 + 1, 0.5], [0, 0, 1]),                                # truth False, stock True
            ([2**53, 2**53 + 1, 1.0], [0, 1, 2]),                                # truth True, stock False
            ([np.uint64(2**63), np.uint64(2**63 + 1), np.int64(0)], [0, 0, 1]),  # truth False, stock True
            ([-1, 2**63, 2**63 + 1], [0, 1, 1])]                                 # truth False, stock True


def _hostile_list(rng, mode, n):
    """One list from a family where numpy's conversion can be lossy."""
    import numpy as np
    big = [2**53 - 1, 2**53, 2**53 + 1, 2**53 + 2, 2**62 + 1, 2**63 - 1, 2**63, 2**63 + 1, 2**64 - 1]
    pick = lambda pool: pool[int(rng.integers(0, len(pool)))]
    out = []
    for _ in range(n):
        r = int(rng.integers(0, 4))
        if mode == 0:       # Python ints near/above 2**53 mixed with Python floats
            out.append(pick(big[:5]) if r < 2 else pick([0.5, 1.0, -0.0, 2.0**53, 0.1]) if r == 2 else pick([0, 1, 2]))
        elif mode == 1:     # Python ints only: negatives next to ints >= 2**63
            out.append(pick(big[5:]) if r < 2 else pick([-1, -2**63, 0, 1]))
        elif mode == 2:     # np.int64 next to np.uint64 scalars
            out.append(np.uint64(pick(big)) if r < 2 else np.int64(pick([-1, 0, 1, 2**53 + 1, 2**62 + 1])))
        elif mode == 3:     # float16/float32 scalars next to Python ints and floats
            out.append(pick([np.float16(0.5), np.float32(0.1), np.float16(2048)]) if r == 0
                       else pick([2049, 2050, 16777217, 16777216]) if r < 3 else pick([0.1, 0.5]))
        else:               # bool/int/float, small values (all exact): the guard should keep these
            out.append(pick([True, False, 0, 1, 2, 0.0, 1.0, 2.5, np.int8(1), np.uint8(2), np.float32(2.5)]))
    return out


def _value_changed(T) -> bool | None:
    """Independent of the guard: does numpy's conversion of the list change any value (exact Fractions)?
    None when the result is outside the bool/int/float dtypes (the dtype rule refuses those)."""
    import fractions
    import numpy as np
    try:
        a = np.asarray(T)
    except Exception:
        return None
    if a.dtype.kind not in "biuf":
        return None
    return any(fractions.Fraction(x) != fractions.Fraction(y) for x, y in zip(_raw(T), a.tolist()))


def _hostile_lists(stock, n_cases, seed):
    """(ok, detail, counts) for the lossy-conversion families: accepted -> exact and lossless; lossy -> refused."""
    import numpy as np
    rng = np.random.default_rng(seed)
    c = dict(cases=0, accepted=0, refused=0, lossy=0, stock_wrong_lossy=0, stock_wrong_accepted=0)
    for t in range(n_cases):
        mode = t % 5
        n = int(rng.integers(0, 10))
        L = _hostile_list(rng, mode, n)
        raw = _raw(L)
        kind = t % 3
        if kind == 0:       # T2 = the partition of the raw values (truth True)
            first = {}
            M = [first.setdefault(v, len(first)) for v in raw]
        elif kind == 1:     # T2 = the partition numpy sees after conversion (truth False when it collapsed)
            try:
                conv = np.asarray(L).tolist()
            except Exception:
                conv = raw
            first = {}
            M = [first.setdefault(v, len(first)) for v in conv]
        else:
            M = rng.integers(0, 3, n).tolist()
        T1, T2 = (L, M) if t % 2 == 0 else (M, L)
        c["cases"] += 1
        truth = oracle(T1, T2)
        try:
            s = stock(T1, T2)
        except Exception as e:
            s = e
        lossy = _value_changed(L)
        ok, why = guard(T1, T2)
        if lossy:
            c["lossy"] += 1
            if not isinstance(s, Exception) and bool(s) != truth:
                c["stock_wrong_lossy"] += 1
            if ok:
                return False, f"hostile case {t} ({L!r}): conversion is lossy but the guard let it through", c
        if not ok:
            c["refused"] += 1
            continue
        c["accepted"] += 1
        r = replacement(T1, T2)
        if type(r) is not np.bool_ or bool(r) != truth:
            return False, f"hostile case {t} ({T1!r}, {T2!r}): replacement {r}, truth {truth}", c
        if isinstance(s, Exception) or bool(s) != truth:
            c["stock_wrong_accepted"] += 1
        elif type(s) is not type(r):
            return False, f"hostile case {t}: type differs from stock where stock is right", c
    return True, "", c


def certificate(n_fuzz: int = 3000, seed: int = 20261207, n_hostile: int = 2000) -> CertResult:
    """(1) the minimal failing example and the audit example: stock True, oracle False, replacement False;
    (2) every pair of int64 label arrays of length 1-4 over labels 0-3: each inside the guard, replacement == oracle,
        replacement identical to stock (type and value) wherever stock == oracle, stock wrong on some;
    (3) n_fuzz seeded random pairs (lengths 0-40, 11 dtypes, ndarray/list/tuple/strided): each inside the guard,
        replacement == oracle, identical to stock wherever stock == oracle;
    (4) the hostile check's lossy-conversion cases (stock wrong in both directions) are outside the guard, and
        n_hostile seeded lists from those families (big ints next to floats, negatives next to ints >= 2**63,
        int64 next to uint64, float16/32 next to ints, small bool/int/float mixes): every list whose conversion
        changes a value (judged with exact Fractions) is refused; every accepted one gives the raw-value answer."""
    import itertools
    import numpy as np
    t0 = time.perf_counter()
    stock = _stock()
    for T1, T2 in (MINIMAL_EXAMPLE, AUDIT_EXAMPLE):
        s, r, o = stock(T1, T2), replacement(T1, T2), oracle(T1, T2)
        if not (bool(s) is True and o is False and type(r) is np.bool_ and bool(r) is False):
            return CertResult(False, f"example {T1}, {T2}: stock {s}, replacement {r}, oracle {o}")
        if not guard(T1, T2)[0]:
            return CertResult(False, f"example {T1}, {T2} is outside the guard")
    # (2) exhaustive small sweep
    ex_pairs = ex_stock_bad = 0
    for n in range(1, 5):
        seqs = [np.array(s, dtype=np.int64) for s in itertools.product(range(4), repeat=n)]
        for A in seqs:
            for B in seqs:
                ex_pairs += 1
                if not guard(A, B)[0]:
                    return CertResult(False, f"exhaustive pair {A.tolist()}, {B.tolist()} is outside the guard")
                o, s, r = oracle(A, B), stock(A, B), replacement(A, B)
                if type(r) is not np.bool_ or bool(r) != o:
                    return CertResult(False, f"replacement wrong on {A.tolist()}, {B.tolist()}: {r}, oracle {o}")
                if bool(s) != o:
                    ex_stock_bad += 1
                    if o:   # the proof says stock is never wrong when the answer is True
                        return CertResult(False, f"stock said False on a same partition {A.tolist()}, {B.tolist()}")
                elif type(s) is not type(r):
                    return CertResult(False, f"type differs from stock on {A.tolist()}, {B.tolist()}")
    if ex_stock_bad == 0:
        return CertResult(False, "stock was right on every exhaustive pair: the fault is not present here")
    # (3) seeded fuzz through the public signature (guard + replacement)
    rng = np.random.default_rng(seed)
    fz_stock_bad = fz_same = fz_true = 0
    for t in range(n_fuzz):
        A, B = _fuzz_case(rng, t)
        ok, why = guard(A, B)
        if not ok:
            return CertResult(False, f"fuzz case {t} fell outside the guard ({why})")
        o, s, r = oracle(A, B), stock(A, B), replacement(A, B)
        fz_true += o
        if type(r) is not np.bool_ or bool(r) != o:
            return CertResult(False, f"fuzz case {t}: replacement {r}, oracle {o}")
        if bool(s) != o:
            fz_stock_bad += 1
        elif type(s) is not type(r) or bool(s) != bool(r):
            return CertResult(False, f"fuzz case {t}: differs from stock where stock is right")
        else:
            fz_same += 1
    if fz_stock_bad == 0:
        return CertResult(False, "stock was right on every fuzz case: the fault is not present here")
    # (4) the hostile check's lossy-conversion cases: stock is wrong there (both directions) and the guard must
    #     send every one to stock; then seeded lists from the same families
    for T1, T2 in _broken_cases():
        o, s = oracle(T1, T2), stock(T1, T2)
        if bool(s) == o:
            return CertResult(False, f"lossy case {T1!r}, {T2!r}: stock was right ({s}); the case is not present")
        for x, y in ((T1, T2), (T2, T1)):
            ok, why = guard(x, y)
            if ok:
                return CertResult(False, f"lossy case {x!r}, {y!r} is inside the guard")
    ok, why, hc = _hostile_lists(stock, n_hostile, seed + 1)
    if not ok:
        return CertResult(False, why)
    if hc["lossy"] == 0 or hc["stock_wrong_lossy"] == 0 or hc["accepted"] == 0:
        return CertResult(False, f"hostile list families did not exercise both sides: {hc}")
    return CertResult(True, f"minimal example ([0,1,2,3],[0,1,0,1]) and audit example: stock True, oracle False, "
                            f"replacement False; exhaustive n 1-4 over 4 labels: {ex_pairs} pairs, replacement == "
                            f"oracle on all, stock wrong on {ex_stock_bad}, identical to stock on the other "
                            f"{ex_pairs - ex_stock_bad}; fuzz {n_fuzz} seeded pairs ({fz_true} same partition): "
                            f"replacement == oracle on all, stock wrong on {fz_stock_bad}, identical to stock on "
                            f"{fz_same}; the check's {len(_broken_cases())} lossy-conversion cases (stock wrong both "
                            f"ways) all sent to stock; {hc['cases']} seeded hostile lists: {hc['lossy']} lossy (stock "
                            f"wrong on {hc['stock_wrong_lossy']}), all refused; {hc['accepted']} accepted, replacement "
                            f"== raw-value oracle on all (stock wrong on {hc['stock_wrong_accepted']}) "
                            f"({time.perf_counter() - t0:.1f} s)")


def bench_workloads():
    """(name, args, kwargs) for bench.py. Every pair is the same partition relabelled, so stock is right and the
    answers must match. Inside the guard: a tiny, an ordinary and a large ndarray call, a one-type list and a mixed
    bool+int list with many clusters. Outside it ('falls back: ...'): a lossy list and an object array."""
    import numpy as np

    def same_partition(n, k, dtype, seed):
        rng = np.random.default_rng(seed)
        a = rng.integers(1, k + 1, n).astype(dtype)
        b = (rng.permutation(k) + 1)[a.astype(np.int64) - 1].astype(dtype)
        return a, b

    out = []
    a, b = same_partition(10, 3, np.int64, 10)
    out.append(("tiny: 10 int64 labels, 3 clusters", (a, b), {}))
    a, b = same_partition(1000, 10, np.int32, 1000)
    out.append(("ordinary: 1000 int32 labels, 10 clusters (fcluster output)", (a, b), {}))
    out.append(("ordinary, keywords: the same call as T1=, T2=", (), {"T1": a, "T2": b}))
    a, b = same_partition(1_000_000, 200, np.int32, 1_000_000)
    out.append(("large: 1000000 int32 labels, 200 clusters", (a, b), {}))
    a, b = same_partition(1000, 50, np.int64, 7)
    out.append(("one-type list: 1000 Python ints, 50 clusters", (a.tolist(), b.tolist()), {}))
    # bool+int: True/False share the clusters of 1/0 (exact in numpy and in Python); many clusters
    a, b = same_partition(2000, 1000, np.int64, 11)
    A = [bool(x) if x in (0, 1) and i % 2 else int(x) for i, x in enumerate((a - 1).tolist())]
    out.append(("mixed bool+int list: 2000 labels, 1000 clusters", (A, b.tolist()), {}))
    # ints above 2**53 next to a float: numpy's conversion changes every value (each rounds to a distinct float64,
    # so stock is still right here), and the guard sends the call to stock
    big = [2**60 + 4096 * int(x) + 1 for x in a.tolist()]
    out.append(("falls back: lossy list, 2000 ints above 2**53 next to a float",
                (big[:-1] + [0.5], b[:-1].tolist() + [-1]), {}))
    a, b = same_partition(1000, 10, np.int64, 3)
    out.append(("falls back: object array, 1000 labels", (a.astype(object), b), {}))
    return out


VERIFY_QUOTE = ""

# Target pins required by the core's hardened identity rule (the target's source text AND its code object),
# recorded with core.target_pins() on CPython 3.13.
PINS["1.18.1"].update({   # scipy-is-isomorphic: scipy 1.18.1, target kind: function
    "target function source text (inspect.getsource)":
        "e94b6d3363e1009130dc98b8caa889c1c2485cdfacdbc5c05c6452f44ae51835",
    "target function code object, defaults, closure (cpython-313)":
        "7b567b206aaadf704e3a671c7012f7d23b155dcb8b6ce450b18b24688f3fb8d0",
})

PATCH = Patch(
    id="scipy-is-isomorphic",
    kind=WRONG_ANSWER_FIXED,
    module="scipy.cluster.hierarchy._hierarchy_impl",
    qualname="is_isomorphic",
    distribution="scipy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("scipy.cluster.hierarchy.is_isomorphic returns True for flat clusterings that are not the same "
           "partition (for example [0,1,2,3] against [0,1,0,1]). When T1 and T2 are each a plain, "
           "native-byte-order 1-D ndarray of bool, fixed-width integer or float16/32/64 labels without NaN, or a "
           "list/tuple of exact Python bool/int/float or numpy bool/integer/float16-64 scalars, without NaN, whose "
           "numpy conversion keeps every value "
           "exactly, the enabled call returns the exact same-partition answer as numpy.bool. Only stock's wrong "
           "True answers change; every other answer is stock's."),
    limits=("Covered: T1 and T2 each a 1-D numpy.ndarray of exactly that type with dtype bool, int8-int64, "
            "uint8-uint64 or float16/32/64 in native byte order and no NaN, or a list/tuple of exactly that type "
            "whose elements are all of exact type bool, int, float or a numpy bool/integer/float16-64 scalar and "
            "whose numpy conversion keeps every value exactly; equal length; passed as (T1, T2), (T1, T2=) or "
            "T1=, T2=. Inputs that are not of exact plain types go to stock and stay wrong there: subclasses of "
            "ndarray, list, tuple, int or float (IntEnum members, masked arrays), and any other argument type. Also to stock, fault included: lists whose conversion changes a value (ints above 2**53 next "
            "to floats, negatives next to ints >= 2**63, np.int64 next to np.uint64; wrong there in both "
            "directions), byte-swapped arrays, string, object, complex, longdouble or datetime labels, NaN labels. "
            "Invalid input goes to stock, which raises its own error. Names bound by 'from scipy.cluster.hierarchy "
            "import is_isomorphic' before enable() keep stock. Run knownwrong bench to measure the cost on "
            "your machine, fallbacks included."),
    cert_test="tests/test_patch_scipy_is_isomorphic.py",
    verify_quote="For T1 and T2 of equal length that are each a plain, native-byte-order 1-D ndarray (bool, int8-uint64, float16/32/64, no NaN), or a plain list/tuple of exact bool/int/float or numpy bool/integer/float16-64 scalars without NaN whose numpy conversion keeps every value, the enabled call returns the exact same-partition answer as numpy.bool. Only stock's wrong True answers change.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
    opt_in=False,
    aliases=(("scipy.cluster.hierarchy", "is_isomorphic"),),
    notes=("List/tuple input is converted to an array once when the call is replaced; a list that falls back can be "
           "converted by the guard and again by stock."),
    bench=bench_workloads,
)
