"""Patch: numpy.strings.partition matches a separator that is longer than the strings (audit r2_07).

Kind WRONG_ANSWER_FIXED. Cause, read in numpy 2.5.3 numpy/_core/strings.py: partition() and rpartition() run
``sep = sep.astype(a.dtype, copy=False)`` before searching, and for the fixed-width dtypes (str_ 'U', bytes_ 'S')
that cast silently cuts the separator to the array's item width, so partition(['b'], 'bc') searches for 'b'.
The cut separator can then be found where the real one cannot be (a separator longer than the item width is longer
than every element, so Python's str.partition never finds it), and the result shows the cut separator as found.

The guard lets a call through only when the cast would cut the separator: a plain Python str/bytes separator,
without NUL, longer than the item width of a native ndarray of dtype char exactly 'U' (or 'S'), or of a non-empty
flat list/tuple whose items are all exactly str (or bytes). There every element is "not found", and the
replacement builds that answer with stock's own output layout (one structured buffer, three field views, the widths
stock picks when nothing is found). Every other call goes to stock untouched.

The guard tests the types of its arguments first, by identity (core.exact_type, core.all_exact); an argument that
is not of an exact plain type goes to stock. Calls that do not bind to stock's signature (a, sep) are sent to stock
by the core's bind step before the guard runs; the guard's own binding (_bind) also sends any other call shape to
stock.

One file defines one PATCH: PATCH is numpy.strings.partition (also numpy.char.partition, which calls it through the
name strings_partition). RPARTITION_PATCH is the same fix for numpy.strings.rpartition and numpy.char.rpartition;
the one-line file numpy_strings_rpartition.py registers it.
"""
from __future__ import annotations

import contextlib

from .. import core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source

MODULE = "numpy._core.strings"


# ------------------------------------------------------------------------------------------------ pins
def pin_values(stock) -> dict:
    return {stock.__name__ + " (inspect.getsource)": sha256_source(stock)}


# proven on numpy 2.5.3 (CPython 3.13, win-amd64). Pure-Python functions: the source text pins the cause and the
# layout the replacement copies; the compiled ufuncs it relies on (str_len, field views) are exercised by the
# certificate on every machine.
PINS_PARTITION = {"2.5.3": {"partition (inspect.getsource)":
                            "5df8874d01c4844b294c766adef69767cad532ae79f97c379792be2d0475bd49"}}
PINS_RPARTITION = {"2.5.3": {"rpartition (inspect.getsource)":
                             "989280c2390d10f30c4f885df9ecaede5bc269896352bd3cd1af47aa90ab7acc"}}


# ------------------------------------------------------------------------------------------------ guard
def _bind(args, kwargs):
    """Bind stock's signature (a, sep) by hand; None for any other arity or keyword set (the call goes to stock)."""
    n = len(args)
    if n == 2 and not kwargs:
        return args
    if n == 1 and len(kwargs) == 1 and "sep" in kwargs:
        return args[0], kwargs["sep"]
    if n == 0 and len(kwargs) == 2 and "a" in kwargs and "sep" in kwargs:
        return kwargs["a"], kwargs["sep"]
    return None


def guard(*args, **kwargs):
    """(True, "") only when stock's ``sep.astype(a.dtype)`` would cut ``sep``; otherwise (False, reason).
    Never raises: any exception inside returns (False, "guard error: ...") and the call goes to stock."""
    try:
        b = _bind(args, kwargs)
        if b is None:
            return False, "not a (a, sep) call: stock raises its own error"
        return _guard(*b)
    except Exception as e:  # noqa: BLE001 - a guard must never raise
        return False, f"guard error: {type(e).__name__}: {e}"


def _guard(a, sep):
    import numpy as np
    exact_type, all_exact = core.exact_type, core.all_exact      # type tests by identity (contract point d)
    if exact_type(sep, str):
        kind, item = "U", str
    elif exact_type(sep, bytes):
        kind, item = "S", bytes
    else:
        return False, "sep is not a plain Python str or bytes (arrays, numpy scalars, subclasses go to stock)"
    n = len(sep)
    if exact_type(a, np.ndarray):
        dt = a.dtype
        # dtype char exactly 'U' or 'S': the 'c' dtype also has kind 'S' and goes to stock
        if dt.char != kind or dt.kind != kind or dt.fields is not None or not dt.isnative:
            return False, "a is not a native 'U' array with a str sep (or 'S' with bytes)"
        w = dt.itemsize // 4 if kind == "U" else dt.itemsize
        if n <= w:
            return False, "sep fits the array width: no cut, stock is right here"
        if w == 0 or a.size == 0:
            return False, "zero-width or empty array (stock raises its own error)"
    elif exact_type(a, list, tuple):
        if not a:
            return False, "empty list"
        if not all_exact(a, item):
            return False, "list items are not all plain " + item.__name__ + " (nested, mixed or subclass items go to stock)"
        w = max(1, max(map(len, a)))       # numpy's width for a list of plain str/bytes (at least 1)
        if n <= w:
            return False, "sep fits the array width: no cut, stock is right here"
    else:
        return False, "a is not a plain numpy array, list or tuple (subclasses, array-API, lazy inputs go to stock)"
    if (b"\x00" if kind == "S" else "\x00") in sep:
        return False, "sep holds NUL (numpy drops trailing NULs; outside the proof)"
    return True, ""


# ------------------------------------------------------------------------------------------------ replacement
def _not_found(a, right):
    """Stock's not-found result: widths (max len, 1, 0) for partition, (0, 1, max len) for rpartition."""
    import numpy as np
    from numpy._core.umath import str_len
    a = np.asanyarray(a)
    c = a.dtype.char
    m = str_len(a).max()
    widths = (0, 1, m) if right else (m, 1, 0)
    out_dtype = ",".join(f"{c}{n}" for n in widths)
    out = np.empty_like(a, shape=a.shape, dtype=out_dtype)
    f0, f1, f2 = out["f0"], out["f1"], out["f2"]
    empty = "" if c == "U" else b""
    (f2 if right else f0)[...] = a
    (f0 if right else f2)[...] = empty
    f1[...] = empty
    return (f0, f1, f2)


def replacement(*args, **kwargs):
    """In the guard's domain sep is longer than every element, so it is never found (str.partition: (s, '', '')).
    Changes no argument and emits no warning."""
    a, _sep = _bind(args, kwargs)
    return _not_found(a, right=False)


def replacement_r(*args, **kwargs):
    """rpartition counterpart: ('', '', s) for every element."""
    a, _sep = _bind(args, kwargs)
    return _not_found(a, right=True)


# ------------------------------------------------------------------------------------------------ equality
def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: three arrays with the same dtype, shape and values."""
    try:
        return len(stock_out) == len(new_out) == 3 and all(
            type(s) is type(n) and s.dtype == n.dtype and s.shape == n.shape and s.tolist() == n.tolist()
            for s, n in zip(stock_out, new_out))
    except Exception:
        return False


def _identical(s, n) -> bool:
    """Bit-for-bit the same answer: types, dtypes, shapes, strides, values, and one shared buffer."""
    return equal(s, n, (), {}) and all(x.strides == y.strides for x, y in zip(s, n)) and \
        (s[0].base is s[1].base) == (n[0].base is n[1].base)


# ------------------------------------------------------------------------------------------------ oracle
def oracle(a, sep, right=False):
    """Python str.partition / rpartition on every element as numpy stores it, plus numpy's documented dtypes
    (str_ / bytes_ of the smallest width; the separator field is width 1 when nothing is found)."""
    import numpy as np
    arr = np.asanyarray(a)
    flat = arr.ravel().tolist()
    parts = [(s.rpartition(sep) if right else s.partition(sep)) for s in flat]
    c = arr.dtype.char
    found = any(p[1] for p in parts)
    widths = (max(len(p[0]) for p in parts), len(sep) if found else 1, max(len(p[2]) for p in parts))
    return arr.shape, [[p[k] for p in parts] for k in range(3)], [np.dtype(f"{c}{w}") for w in widths]


def _matches(res, orc) -> bool:
    import numpy as np
    shape, vals, dts = orc
    return (isinstance(res, tuple) and len(res) == 3 and
            all(type(r) is np.ndarray and r.shape == shape and r.dtype == d and r.ravel().tolist() == v
                for r, v, d in zip(res, vals, dts)))


def _oracle_stacked(orc):
    """What numpy.char.(r)partition returns for the oracle's three parts: np.stack(parts, axis=-1)."""
    import numpy as np
    shape, vals, dts = orc
    return np.stack([np.array(v, dtype=d).reshape(shape) for v, d in zip(vals, dts)], axis=-1)


def _same_array(x, y) -> bool:
    import numpy as np
    return (type(x) is type(y) is np.ndarray and x.dtype == y.dtype and x.shape == y.shape and
            x.tolist() == y.tolist())


# ------------------------------------------------------------------------------------------------ certificate
MINIMAL = {"partition": (["b"], "bc"), "rpartition": (["ab"], "aba")}


def _case(rng):
    """One random call: str_ or bytes_ data, 0-d/1-d/2-d/strided array or flat list, separators that fit, are
    longer than the width, or are an element's tail plus extra characters (the ones stock finds by mistake)."""
    import numpy as np
    uni = rng.random() < 0.65
    alpha = ["a", "b", "c", "é", "中", "\U0001F600"] if uni else [b"a", b"b", b"c", b"\xff"]
    join = "".join if uni else b"".join
    k = 2 if rng.random() < 0.6 else len(alpha)

    def word(lo, hi):
        return join(alpha[int(i)] for i in rng.integers(0, k, int(rng.integers(lo, hi + 1))))

    n = int(rng.integers(1, 7))
    strs = [word(0, 5) for _ in range(n)]
    if all(len(s) == 0 for s in strs):
        strs[0] = word(1, 3)
    form = int(rng.integers(0, 6))
    extra = int(rng.integers(1, 3)) if rng.random() < 0.25 else 0
    dt = None
    if extra:
        dt = ("U" if uni else "S") + str(max(len(s) for s in strs) + extra)
    if form == 0:
        a = list(strs)
    elif form == 1:
        a = np.array(strs[0], dtype=dt)
    elif form == 2 and n % 2 == 0:
        a = np.array(strs, dtype=dt).reshape(2, n // 2)
    elif form == 3:
        a = np.array(strs + strs, dtype=dt)[::2]                    # strided view
    elif form == 4 and n % 2 == 0:
        a = np.asfortranarray(np.array(strs, dtype=dt).reshape(2, n // 2))
    else:
        a = np.array(strs, dtype=dt)
    arr = np.asarray(a)
    w = arr.dtype.itemsize // 4 if uni else arr.dtype.itemsize
    vals = arr.ravel().tolist()                                     # the elements actually in the call
    mode = rng.random()
    if mode < 0.4:                                                  # an element's tail + extra chars: cut = found
        s = vals[int(rng.integers(0, len(vals)))]
        cut = int(rng.integers(0, len(s) + 1))
        sep = s[cut:] + word(1, 3)
        if len(sep) <= w:
            sep = sep + word(w - len(sep) + 1, w - len(sep) + 2)
    elif mode < 0.55:                                               # an element's head, extended to the right
        s = vals[int(rng.integers(0, len(vals)))]
        sep = s + word(w - len(s) + 1, w - len(s) + 2) if s else word(w + 1, w + 2)
    else:                                                           # any length 1 .. w+3 (fits or is cut)
        sep = word(1, w + 3)
    if form == 0 and rng.random() < 0.3:
        a = tuple(a)
    return a, sep


def _outcome(f, args, kwargs):
    """('ok', result) or ('raise', type, message)."""
    try:
        return ("ok", f(*args, **kwargs))
    except Exception as e:  # noqa: BLE001
        return ("raise", type(e), str(e))


def _call_forms(a, sep):
    """The three correct call forms of (a, sep)."""
    return [((a, sep), {}), ((a,), {"sep": sep}), ((), {"a": a, "sep": sep})]


def _bad_arity_forms(a, sep):
    """Wrong-arity / wrong-keyword calls: stock raises TypeError."""
    return [((), {}), ((a,), {}), ((), {"a": a}), ((), {"sep": sep}), ((a, sep), {"a": a}),
            ((a, sep, 0), {}), ((a, sep), {"like": None}), ((), {"a": a, "sep": sep, "x": 1}),
            ((a,), {"a": a}), ((sep,), {"a": a})]


def _odd_inputs(np, uni):
    """Inputs the guard must send to stock (stock is wrong on several; see LIMITS), and inputs on which a guard
    could crash: Python str/numpy-scalar a, lists of numpy scalars, array/numpy-scalar/mixed separators,
    big-endian, chararray, masked, nested lists, objects whose len() or iteration raises."""
    s, t = ("b", "bc") if uni else (b"b", b"bc")
    S = np.str_ if uni else np.bytes_

    class BadLen(str if uni else bytes):
        def __len__(self):
            raise RuntimeError("len fails")

    class Duck:
        def __array_function__(self, func, types, args, kwargs):
            return NotImplemented

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)          # chararray is deprecated in numpy 2.5
        chararr = np.array([s]).view(np.char.chararray)
    return [(s, t), (S(s), t), ([S(s)], t), ([s, S(s)], t), (np.array([s]), np.array(t)), (np.array([s]), S(t)),
            (np.array([s]), t.encode() if uni else t.decode()), (np.array([s]).astype(">U1"), t),
            (chararr, t), (np.ma.array([s]), t), ([[s]], t), ([s, 1], t),
            (np.array([s]), BadLen(t)), ([s], 7), (Duck(), t), (None, t)] + _c_dtype_inputs(np)


def _c_dtype_inputs(np):
    """Arrays of numpy's 'c' dtype (kind 'S', item size 1) with a longer bytes separator: 1-d, 0-d, 2-d. The guard
    must say no; stock raises TypeError, and the enabled call must raise exactly stock's error."""
    return [(np.array([b"a", b"b"], dtype="c"), b"ab"), (np.array(b"a", dtype="c"), b"ab"),
            (np.array([[b"a", b"b"], [b"b", b"a"]], dtype="c"), b"ab")]


def _meta_hash_inputs(uni):
    """Lists/tuples of str (bytes) subclasses whose metaclass __hash__ warns. The guard must not run that code:
    the enabled call gives exactly stock's warnings."""
    import warnings
    base = str if uni else bytes

    class Meta(type):
        def __hash__(cls):
            warnings.warn("metaclass hash ran", UserWarning)
            return type.__hash__(cls)
    MS = Meta("MS", (base,), {})
    x, y = ("ab", "cd") if uni else (b"ab", b"cd")
    long_sep, short_sep = ("abcd", "b") if uni else (b"abcd", b"b")
    out = []
    for a in ([MS(x), MS(y)], (MS(x),), [x, MS(y)], [MS(x)] * 5):
        out += [(a, long_sep), (a, short_sep)]
    return out


@contextlib.contextmanager
def _real_wrapper(p: Patch):
    """The core's real enabled wrapper around p's target, for the duration of the block. A registered patch is
    switched on with core.enabled(p.id, certify=False); a patch object that is not registered is installed the same
    way enable() installs a patch (core.install_wrapper + core._make_wrapper) and removed after. Yields False when the patch is
    already active in another mode (shadow), where the certificate cannot run."""
    a = core._ACTIVE.get(p.id)
    if a is not None:
        yield getattr(a.inner, "__forge_layer__", None) == p.id     # already enabled: certify through it
        return
    if core.patches().get(p.id) is p:
        with core.enabled(p.id, certify=False):
            yield True
        return
    core.install_wrapper(p, lambda stock, stats: core._make_wrapper(p, stock, stats))
    try:
        yield True
    finally:
        core._disable([p.id])


def _certify(p: Patch, name: str, n_cases: int = 2400, seed: int = 20261207) -> CertResult:
    """Everything below calls the public names numpy.strings.<name> and numpy.char.<name> through the core's real
    enabled wrapper; stock is core.stock_callable(p.id).
    (1) minimal example: stock wrong, the enabled call right, right answer from Python str.(r)partition;
    (2) seeded fuzz in the three correct call forms (positional, sep=, a=/sep=), on arrays, lists and tuples: the
    enabled call equals the oracle on every case (numpy.char route: the stacked oracle), equals stock bit for bit
    wherever stock equals the oracle, and stock is wrong only inside the guard;
    (3) wrong-arity calls raise exactly stock's exception (type and message);
    (4) odd inputs: the guard says no and never raises, and the enabled call gives stock's result or exception;
    (5) metaclass-hash lists: the enabled call gives stock's result and the same number of
    warnings;
    (6) the core counted no guard error and no replacement failure."""
    import warnings
    import numpy as np
    right = name == "rpartition"
    with _real_wrapper(p) as usable:
        if not usable:
            return CertResult(False, f"{p.id} is active in another mode (shadow); certify it outside that mode")
        stock = core.stock_callable(p.id)
        before = core.stats(p.id)
        pub = getattr(np.strings, name)
        if getattr(pub, "__forge_layer__", None) != p.id:
            return CertResult(False, f"numpy.strings.{name} is not the enabled wrapper of {p.id}")

        def f_strings(*args, **kwargs):
            return getattr(np.strings, name)(*args, **kwargs)

        def f_char(*args, **kwargs):
            return getattr(np.char, name)(*args, **kwargs)

        a, sep = MINIMAL[name]
        orc = oracle(a, sep, right)
        s_out, n_out = stock(a, sep), f_strings(a, sep)
        if _matches(s_out, orc) or not _matches(n_out, orc) or not _same_array(f_char(a, sep), _oracle_stacked(orc)):
            return CertResult(False, f"{name} minimal example: stock {[x.tolist() for x in s_out]}, enabled "
                                     f"{[x.tolist() for x in n_out]}, oracle {orc[1]}")
        rng = np.random.default_rng(seed + (7 if right else 0))
        frng = np.random.default_rng(seed + 1000 + (7 if right else 0))    # call forms; keeps the case stream stable
        c = dict(cases=0, in_guard=0, in_guard_stock_wrong=0, in_guard_stock_right=0, fallback=0, bad_new=0,
                 not_identical=0, fallback_stock_wrong=0, kw_forms=0, char_bad=0, tuples=0)
        arity_cases = arity_diff = odd_cases = odd_bad = meta_cases = meta_bad = 0
        for i in range(n_cases):
            a, sep = _case(rng)
            c["tuples"] += type(a) is tuple
            orc = oracle(a, sep, right)
            try:
                s_out = stock(a, sep)
                s_ok = _matches(s_out, orc)
            except Exception:
                s_out, s_ok = None, False
            c["cases"] += 1
            args, kwargs = _call_forms(a, sep)[int(frng.integers(0, 3))]
            c["kw_forms"] += bool(kwargs)
            g, _ = guard(*args, **kwargs)
            if g:
                c["in_guard"] += 1
                c["in_guard_stock_right" if s_ok else "in_guard_stock_wrong"] += 1
            else:
                c["fallback"] += 1
                c["fallback_stock_wrong"] += not s_ok
            o = _outcome(f_strings, args, kwargs)
            n_out = o[1] if o[0] == "ok" else None
            if n_out is None or not _matches(n_out, orc):
                c["bad_new"] += 1
            elif s_ok and not _identical(s_out, n_out):
                c["not_identical"] += 1
            if i % 3 == 0:                                   # numpy.char route
                oc = _outcome(f_char, args, kwargs)
                if oc[0] != "ok" or not _same_array(oc[1], _oracle_stacked(orc)):
                    c["char_bad"] += 1
            if i % 8 == 0:                                   # wrong-arity calls built from this case
                for bargs, bkw in _bad_arity_forms(a, sep):
                    arity_cases += 1
                    gb = guard(*bargs, **bkw)
                    s_o, n_o = _outcome(stock, bargs, bkw), _outcome(f_strings, bargs, bkw)
                    if gb[0] or s_o[0] != "raise" or s_o != n_o:
                        arity_diff += 1
        for uni in (True, False):
            for a, sep in _odd_inputs(np, uni):              # odd inputs: guard says no, never raises; stock's answer
                odd_cases += 1
                try:
                    gb = guard(a, sep)
                    bad = gb[0] or not gb[1]
                except Exception:
                    bad = True
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    s_o, n_o = _outcome(stock, (a, sep), {}), _outcome(f_strings, (a, sep), {})
                if s_o[0] != n_o[0] or (s_o[0] == "raise" and s_o != n_o) or \
                        (s_o[0] == "ok" and not _identical(s_o[1], n_o[1])):
                    bad = True
                odd_bad += bad
            for a, sep in _meta_hash_inputs(uni):            # no extra warnings
                meta_cases += 1
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter("always")
                    s_o = _outcome(stock, (a, sep), {})
                with warnings.catch_warnings(record=True) as wn:
                    warnings.simplefilter("always")
                    n_o = _outcome(f_strings, (a, sep), {})
                if len(ws) != len(wn) or s_o[0] != n_o[0] or (s_o[0] == "raise" and s_o != n_o) or \
                        (s_o[0] == "ok" and not _identical(s_o[1], n_o[1])):
                    meta_bad += 1
        after = core.stats(p.id)
    core_bad = sum(after.get(k, 0) - before.get(k, 0)
                   for k in ("guard_raised", "replacement_failed", "replacement_raised_like_stock"))
    replaced = after.get("replaced", 0) - before.get("replaced", 0)
    good = (c["bad_new"] == 0 and c["not_identical"] == 0 and c["fallback_stock_wrong"] == 0 and
            c["char_bad"] == 0 and c["in_guard_stock_wrong"] > 0 and c["in_guard_stock_right"] > 0 and
            c["fallback"] > 0 and c["kw_forms"] > 0 and c["tuples"] > 0 and arity_cases > 0 and arity_diff == 0 and
            odd_bad == 0 and meta_cases > 0 and meta_bad == 0 and core_bad == 0 and replaced > 0)
    detail = (f"{name} through the enabled wrapper: minimal example stock wrong, enabled = str.{name}; fuzz "
              f"{c['cases']} cases ({c['kw_forms']} called with keywords, {c['tuples']} tuples): {c['in_guard']} in "
              f"guard (stock wrong {c['in_guard_stock_wrong']}, stock right {c['in_guard_stock_right']} and "
              f"identical), {c['fallback']} to stock (stock wrong there {c['fallback_stock_wrong']}); enabled off the "
              f"oracle {c['bad_new']}, not identical to right stock {c['not_identical']}, numpy.char route off "
              f"{c['char_bad']}; wrong-arity calls {arity_cases}, exception not identical to stock {arity_diff}; odd "
              f"inputs {odd_cases}, guard admitted/raised or answer not stock's {odd_bad}; metaclass-hash lists "
              f"{meta_cases}, warnings or result not stock's {meta_bad}; core guard errors and replacement "
              f"failures {core_bad}")
    return CertResult(good, detail)


def certificate() -> CertResult:
    return _certify(PATCH, "partition")


def certificate_r() -> CertResult:
    return _certify(RPARTITION_PATCH, "rpartition")


# ------------------------------------------------------------------------------------------------ bench
def bench_workloads():
    """(name, args, kwargs): tiny, ordinary and large calls in the guard, a keyword call, and calls that fall back."""
    import numpy as np
    rng = np.random.default_rng(5)
    words = np.array(["".join(rng.choice(list("abcde "), 8)) for _ in range(100_000)])
    ten = words[:10].copy()
    lst = words[:1000].tolist()
    return [("large: 100k U8 array, sep 10 chars (stock cuts it)", (words, "abcde abcd"), {}),
            ("tiny: 1 str in a list, sep 2 chars", (["b"], "bc"), {}),
            ("ordinary: 10-item U8 array, sep 10 chars", (ten, "abcde abcd"), {}),
            ("ordinary: list of 1,000 str, sep 10 chars", (lst, "abcde abcd"), {}),
            ("keywords: 10-item U8 array, a= and sep=", (), {"a": ten, "sep": "abcde abcd"}),
            ("falls back: 100k U8 array, sep ' ' fits", (words, " "), {}),
            ("falls back: 10-item U8 array, sep ' ' fits", (ten, " "), {}),
            ("falls back: list of 1,000 str, sep ' ' fits", (lst, " "), {}),
            ("falls back: 10-item U8 array, sep= ' ' by keyword", (ten,), {"sep": " "})]


def bench_workloads_r():
    return bench_workloads()


# ------------------------------------------------------------------------------------------------ records
def _limits(name: str, other: str) -> str:
    return (f"Only calls (a, sep), (a, sep=) or (a=, sep=) with a plain Python str separator and a native numpy "
            f"array of dtype char 'U', or bytes with a native 'S' array, or a non-empty flat list/tuple whose items "
            f"are all exactly str (or bytes), and only when the separator, without NUL, is longer than the item "
            f"width, which is exactly when stock cuts it. Every other call goes to stock untouched, including every "
            f"argument that is not of an exact plain type (subclasses of str, bytes, list, tuple or ndarray), and "
            f"stock stays wrong or raises on several of them: array or numpy-scalar separators (cut by the same "
            f"cast), a Python str or numpy scalar given as a, lists of numpy scalars or of str subclasses, mixed or "
            f"nested lists, arrays of the 'c' dtype, StringDType, subclasses such as chararray (chararray.{name} "
            f"stays wrong) or masked arrays, non-native byte order, empty arrays, separators with NUL. Calls that do "
            f"not bind to (a, sep) go to stock and raise stock's own TypeError. numpy.strings.{other} and "
            f"numpy.char.{other} are not changed by this patch (patch numpy-strings-{other} fixes them). While "
            f"enabled, numpy.strings.{name} is a plain function, not a numpy._ArrayFunctionDispatcher: its "
            f"_implementation is stock's (a call through _implementation runs stock's unfixed code), and a NEP-18 "
            f"__array_function__ handler keyed on the name looked up while the patch is on is not found (handlers "
            f"keyed on the stock object work). Names bound by 'from numpy.strings import {name}' before enable() "
            f"keep the stock function. numpy.char.{name} is covered because it looks up strings_{name} at call "
            f"time. Calls that go to stock also pay for the wrapper and the guard; run knownwrong bench.")


LIMITS = _limits("partition", "rpartition")

NOTES = ("Cost is not stated here: run knownwrong bench numpy-strings-partition. "
         "numpy-strings-rpartition is the same fix for rpartition, as a separate patch id.")

# Target pins the core requires (the target's source text AND its code object), recorded with core.target_pins()
# (CPython 3.13). The patch's own pins are above.
PINS_PARTITION["2.5.3"].update({   # numpy-strings-partition: numpy 2.5.3, target kind: numpy dispatcher
    "target numpy dispatcher _implementation source text (inspect.getsource)":
        "5df8874d01c4844b294c766adef69767cad532ae79f97c379792be2d0475bd49",
    "target numpy dispatcher _implementation code object, defaults, closure (cpython-313)":
        "5b5348c7c17b354d5f94076cc268393233c04749bcedc3d0b8e43a697b045150",
})
PINS_RPARTITION["2.5.3"].update({   # numpy-strings-rpartition: numpy 2.5.3, target kind: numpy dispatcher
    "target numpy dispatcher _implementation source text (inspect.getsource)":
        "989280c2390d10f30c4f885df9ecaede5bc269896352bd3cd1af47aa90ab7acc",
    "target numpy dispatcher _implementation code object, defaults, closure (cpython-313)":
        "217c31ca770266b90012d18a83e9c5f0b3d4efcf1c0e0f90d45c6e48ff55be81",
})

PATCH = Patch(
    id="numpy-strings-partition",
    kind=WRONG_ANSWER_FIXED,
    module=MODULE,
    qualname="partition",
    distribution="numpy",
    pins=PINS_PARTITION,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("numpy.strings.partition and numpy.char.partition cut a plain str/bytes separator to the item width of "
           "a native 'U'/'S' array or flat list/tuple of plain str/bytes, so a separator longer than every "
           "element can be reported as found (partition(['b'], 'bc') gives ('', 'b', '')). Enabled, such calls "
           "(a, sep), (a, sep=) or (a=, sep=) with a separator without NUL return what str.partition gives, "
           "('b', '', ''), with stock's dtypes and layout."),
    limits=LIMITS,
    cert_test="tests/test_patch_numpy_strings_partition.py",
    verify_quote="Enabled, numpy.strings/numpy.char (r)partition with a plain str (bytes) separator without NUL, longer than the item width of a non-empty native 'U' ('S') array or a flat list/tuple of plain str (bytes), return str.(r)partition's answer on each element as numpy stores it. Dtypes and layout are stock's. Every other call, 'c' arrays included, goes to stock unchanged.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026, verdict HOLDS)",   # audit origin: "knownwrong/checks/r2_07_np_strings_partition.py (audit check, reproduced on numpy 2.5.3)"
    opt_in=False,
    # defchararray first: importing it binds strings_partition from numpy.strings, so it must be imported while that
    # name is still stock, or it would keep the wrapper after disable() (seen when numpy.char was not yet imported)
    aliases=(("numpy._core.defchararray", "strings_partition"), ("numpy.char", "strings_partition"),
             ("numpy.strings", "partition")),
    notes=NOTES,
    bench=bench_workloads,
)

RPARTITION_PATCH = Patch(
    id="numpy-strings-rpartition",
    kind=WRONG_ANSWER_FIXED,
    module=MODULE,
    qualname="rpartition",
    distribution="numpy",
    pins=PINS_RPARTITION,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement_r,
    certificate=certificate_r,
    equal=equal,
    claim=("numpy.strings.rpartition and numpy.char.rpartition cut a plain str/bytes separator to the item width "
           "of a native 'U'/'S' array or flat list/tuple of plain str/bytes, so a separator longer than every "
           "element can be reported as found (rpartition(['ab'], 'aba') gives ('', 'ab', '')). Enabled, such calls "
           "(a, sep), (a, sep=) or (a=, sep=) with a separator without NUL return what str.rpartition gives, "
           "('', '', 'ab'), with stock's dtypes and layout."),
    limits=_limits("rpartition", "partition"),
    cert_test="tests/test_patch_numpy_strings_partition.py",
    opt_in=False,
    # defchararray first: importing it binds strings_rpartition from numpy.strings, so it must be imported while that
    # name is still stock, or it would keep the wrapper after disable() (seen when numpy.char was not yet imported)
    aliases=(("numpy._core.defchararray", "strings_rpartition"), ("numpy.char", "strings_rpartition"),
             ("numpy.strings", "rpartition")),
    notes=("Cost is not stated here: run knownwrong bench numpy-strings-rpartition. "
           "numpy-strings-partition is the same fix for partition, as a separate patch id."),
    bench=bench_workloads_r,
    verify_quote="Enabled, numpy.strings/numpy.char (r)partition with a plain str (bytes) separator without NUL, longer than the item width of a non-empty native 'U' ('S') array or a flat list/tuple of plain str (bytes), return str.(r)partition's answer on each element as numpy stores it. Dtypes and layout are stock's. Every other call, 'c' arrays included, goes to stock unchanged.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026, verdict HOLDS)",
)
