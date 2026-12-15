"""Patch: numpy.strings.upper / lower / capitalize / swapcase / title (and numpy.char.*, the same objects) cut the
result to the input width when the case mapping makes a string longer: upper(['ß']) gives ['S'], not ['SS'].

Kind WRONG_ANSWER_FIXED. The exact oracle is Python's own str method applied element by element (the numpy docs say
"Calls str.upper element-wise"); stock is shown wrong by it, the replacement is shown equal to it.

Cause (numpy 2.5.3, numpy/_core/strings.py). Each of the five functions ends in
``return _vec_string(a_arr, a_arr.dtype, '<method>')``, so the output array is allocated with the INPUT dtype, e.g.
<U1 for ['ß']. The compiled _vec_string (numpy/_core/src/multiarray) then calls the Python str method on every
element and stores the result into that fixed-width output, which silently keeps only the first ``width`` code points.
Unicode case mappings are not length-preserving (ß -> SS, ŉ -> ʼN, ﬁ -> FI, ΐ -> Ϊ́ , İ.lower() -> i̇), so any element
whose mapping grows past the input width is truncated; ASCII-only data and bytes (S) arrays cannot grow and are right.

Target. The five public functions are separate objects but one Patch replaces one name, and the contract allows one
patch file. All five (and numpy.char.upper etc., which ARE the same objects, and chararray.upper etc., which call them)
reach the fault through the single module-global name ``numpy._core.strings._vec_string``. The patch replaces that
global in the numpy._core.strings namespace only (numpy._core.multiarray._vec_string, the compiled function itself,
is never touched). The guard lets through only the exact call shape the five functions make
(plain ndarray of a fixed-width str dtype, out dtype == that dtype, method name one of the five, no extra arguments);
every other use of _vec_string in numpy.strings (mod, encode, decode, join, split, ...) goes to stock.

Replacement. Call the stock compiled _vec_string exactly as numpy does (so every exception and warning is stock's own),
then, only for elements that contain a code point whose case mapping is longer than one character (103 code points,
listed in GROW_RANGES: ß, İ, ŉ, ǰ, և, ẖ-ẚ, ﬀ-ﬆ, ﬓ-ﬗ and these Greek letters: those with ypogegrammeni or
prosgegrammeni (iota subscript or adscript); small alpha, eta, iota, upsilon and omega with perispomeni alone; small
iota and upsilon with dialytika and an accent, ΐ and ΰ included; small upsilon with psili, alone or with an accent;
small rho with psili. Found with a 16-bit lookup table on the code points) or a code point above U+FFFF that shares its low 16 bits
with one of them, recompute the Python str method and
measure its length.
If nothing exceeds the input width the stock result object is returned unchanged (bit-identical, it IS stock's).
Otherwise the result is widened to the longest mapped length (same byte order) and the full strings are written in.
The replacement never changes its argument (it reads it, and works on stock's fresh output or a copy of it).

Core rules. The target is a C function (a builtin bound to numpy._core._multiarray_umath), so the core's target pin
is the bytes of that extension file, recorded below next to the patch's own pins (strings.py, the five function
sources, the same extension file). While installed, the replacement calls core.stock_callable(PID), the object
captured at install, never a name looked up at call time. When stock raises inside the replacement (invalid code
points above U+10FFFF: SystemError), the core runs stock again on the same array and, as the type is the same, the
replacement's exception (stock's own) propagates: stock runs twice on that error path, and the core counts
replacement_raised_like_stock. The replacement emits no warning of its own. If the widening step itself failed
(e.g. MemoryError), the core would return stock's cut result and count replacement_failed.
"""
from __future__ import annotations

import sysconfig

from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_file, sha256_source, stock_callable
from .. import core as _core

CASE_METHODS = frozenset(("upper", "lower", "capitalize", "swapcase", "title"))


# ------------------------------------------------------------------------------------------- pins
def _ext_path():
    import numpy._core._multiarray_umath as mu
    return mu.__file__


def pin_values(stock) -> dict:
    import numpy._core.strings as ns
    out = {"numpy/_core/strings.py module source (inspect.getsource)": sha256_source(ns)}
    for n in sorted(CASE_METHODS):
        out[f"numpy.strings.{n} source (inspect.getsource)"] = sha256_source(getattr(ns, n))
    out["compiled _multiarray_umath extension holding _vec_string (file bytes, " + sysconfig.get_platform() + ")"] = \
        sha256_file(_ext_path())
    return out


# proven on numpy 2.5.3, CPython 3.13, win-amd64 wheel. The extension hash pins this exact binary build.
PINS = {
    "2.5.3": {
        "numpy/_core/strings.py module source (inspect.getsource)":
            "725c16c3218fb3441b56465b94f08d5a84eea24669d3b9189ae45a6ab9aee332",
        "numpy.strings.capitalize source (inspect.getsource)":
            "100e45deab6bf5b8fe3ffbfd4d85151b8c5a1e82a76b260500eca3db3d73ec62",
        "numpy.strings.lower source (inspect.getsource)":
            "2dea74c5cb81a39700a12d0d6380f62c1e3ff02035dde5f9cb3419cdc85295f1",
        "numpy.strings.swapcase source (inspect.getsource)":
            "a4ffd96110bf79653912ed5a8a352fee5140a97e194143154b3fa96d9a69f756",
        "numpy.strings.title source (inspect.getsource)":
            "a3e260fc280d1e31c490fa38ec0c9055071a54604b6f576e5469cc1c5eb7860d",
        "numpy.strings.upper source (inspect.getsource)":
            "bb0e6ec8b2a0d81e598dcaa8cd992c5f390d78ff57b014bca534f67c97d6a875",
        "compiled _multiarray_umath extension holding _vec_string (file bytes, win-amd64)":
            "db35bf93aeb4bb054c87b525cc83e8dbcbf00c6555ab8599c5cb83f6b0662da9",
    }
}


# ------------------------------------------------------------------------------------------- guard
def guard(*args, **kwargs):
    try:
        return _guard(*args, **kwargs)
    except BaseException as e:                       # a guard never raises: anything odd goes to stock
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return False, f"guard error: {type(e).__name__}: {e}"


def _guard(*args, **kwargs):
    """Each argument's exact type is tested by identity (core.exact_type) before the argument is used: the method
    name must be a plain str, the array a plain ndarray, its dtype numpy's own StrDType."""
    import numpy as np
    if kwargs or len(args) != 3:
        return False, "not the (array, dtype, method) call the case functions make"
    a, dtype, method = args
    if not _core.exact_type(method, str) or method not in CASE_METHODS:
        return False, "not a case-mapping call (other numpy.strings functions also use _vec_string)"
    if not _core.exact_type(a, np.ndarray):
        return False, "not a plain numpy ndarray"
    dt = a.dtype
    if not _core.exact_type(dt, np.dtypes.StrDType):
        return False, ("not a fixed-width str (U) array: bytes cannot grow (ASCII mapping), StringDType is "
                       "variable-width, anything else stock rejects itself")
    if dtype is not dt:
        return False, "output dtype is not the input dtype object (not the call shape that was proven)"
    if dt.metadata is not None:
        return False, "dtype carries metadata"
    if dt.itemsize == 0:
        return False, "zero-width dtype"
    return True, ""


# ------------------------------------------------------------------------------------------- replacement
PID = "numpy-strings-case"


def _stock_vec_string():
    """The stock _vec_string the replacement hands its work to.
    Installed (enabled or shadow mode): core.stock_callable(PID), the object the core identified, pinned and captured
    at install; the target is never looked up by name at call time, so a spy or tracer put on top later is not
    called back. Not installed (the certificate, which check() runs before install, and direct calls in tests): the
    compiled function as numpy._core._multiarray_umath defines it, accepted only if it is a builtin bound to that
    loaded extension module and named _vec_string (else RuntimeError)."""
    s = stock_callable(PID)
    if s is not None:
        return s
    import sys
    import types
    mu = sys.modules.get("numpy._core._multiarray_umath")
    f = getattr(mu, "_vec_string", None)
    if type(f) is not types.BuiltinFunctionType or f.__self__ is not mu or f.__name__ != "_vec_string":
        raise RuntimeError("numpy._core._multiarray_umath._vec_string is not the compiled function")
    return f


# Code points whose str.upper/lower/title mapping is longer than one character (scan of all 0x110000 code points,
# CPython 3.13, unicodedata 15.1.0: 103 code points; swapcase/capitalize per character add none). In CPython the length
# of upper/lower/title/swapcase/capitalize of a string is the sum of the lengths of the per-character full mappings
# the context picks (final sigma picks between two 1:1 lower mappings; title/capitalize pick a character's title or
# lower mapping, e.g. 'Ss' or 'ß' for ß). A code point outside this set has upper, lower and title mappings of length
# one, so an element whose code points are all outside it keeps its length and stock's fixed-width output already
# holds it whole. The certificate re-scans
# all code points on the user's machine and refuses if the set differs; on another unicodedata version the set is
# computed by that scan instead of taken from this table.
GROW_RANGES_UNIDATA = "15.1.0"
GROW_RANGES = ((0xDF, 0xDF), (0x130, 0x130), (0x149, 0x149), (0x1F0, 0x1F0), (0x390, 0x390), (0x3B0, 0x3B0),
               (0x587, 0x587), (0x1E96, 0x1E9A), (0x1F50, 0x1F50), (0x1F52, 0x1F52), (0x1F54, 0x1F54),
               (0x1F56, 0x1F56), (0x1F80, 0x1FAF), (0x1FB2, 0x1FB4), (0x1FB6, 0x1FB7), (0x1FBC, 0x1FBC),
               (0x1FC2, 0x1FC4), (0x1FC6, 0x1FC7), (0x1FCC, 0x1FCC), (0x1FD2, 0x1FD3), (0x1FD6, 0x1FD7),
               (0x1FE2, 0x1FE4), (0x1FE6, 0x1FE7), (0x1FF2, 0x1FF4), (0x1FF6, 0x1FF7), (0x1FFC, 0x1FFC),
               (0xFB00, 0xFB06), (0xFB13, 0xFB17))


def scan_grow_set() -> frozenset:
    """Every code point c with len(m(c)) > 1 for any of the five str methods (exhaustive scan)."""
    out = []
    for cp in range(0x110000):
        ch = chr(cp)
        if len(ch.upper()) > 1 or len(ch.lower()) > 1 or len(ch.title()) > 1 \
                or len(ch.swapcase()) > 1 or len(ch.capitalize()) > 1:
            out.append(cp)
    return frozenset(out)


def table_grow_set() -> frozenset:
    return frozenset(cp for lo, hi in GROW_RANGES for cp in range(lo, hi + 1))


_LOOKUP = None   # (min grow code point, bool table over the low 16 bits)


def _lookup():
    global _LOOKUP
    if _LOOKUP is None:
        import unicodedata
        import numpy as np
        grow = table_grow_set() if unicodedata.unidata_version == GROW_RANGES_UNIDATA else scan_grow_set()
        tab = np.zeros(0x10000, dtype=bool)
        for cp in grow:
            tab[cp & 0xFFFF] = True          # low 16 bits: a superset of the grow set over all code points
        _LOOKUP = (min(grow) if grow else 0x110000, tab)
    return _LOOKUP


_TRIM_MIN = 4096    # code units; below this the trimming pass costs more than the columns it saves


def _scan_columns(cps, gmin):
    """(first, stop): the code-unit columns of the (elements x width) code point matrix that the table lookup must
    read. Sound: a column whose largest code point is below gmin (the smallest growing code point) holds no growing
    code point, so every element's growing code points lie in a column inside [first, stop). The trimming pass runs
    only when the last column holds nothing >= gmin in any element (the dtype is wider than the longest element, or
    the elements that fill it end below gmin); otherwise every column is looked up. The max passes (here and in
    _grow_rows) always read the full width; only the table lookup is limited to [first, stop)."""
    import numpy as np
    width = cps.shape[1]
    if width == 1 or int(cps[:, -1].max()) >= gmin:
        return 0, width
    big = np.flatnonzero(cps.max(axis=0) >= gmin)     # not empty: the caller saw cps.max() >= gmin
    return int(big[0]), int(big[-1]) + 1


def _grow_rows(a):
    """(flat C-order copy/view of a, indices of the elements that may grow). A row is listed when one of its code
    points has the low 16 bits of a growing code point: a superset of the elements that can grow (an extra row only
    costs one Python str call; the replacement then measures the real length).
    Only the code-unit columns [first, stop) returned by _scan_columns go through the table lookup; columns outside
    it hold only code points below the smallest growing code point (padding NULs, ASCII), which can neither grow nor
    hit the table."""
    import sys
    import numpy as np
    width = a.dtype.itemsize // 4
    c = np.ascontiguousarray(a).reshape(-1)
    cps = c.view(np.dtype(np.uint32).newbyteorder(a.dtype.byteorder)).reshape(c.size, width)
    gmin, tab = _lookup()
    if c.size == 0 or int(cps.max()) < gmin:       # ASCII and most Latin-1 text: nothing can grow
        return c, np.empty(0, dtype=np.intp)
    first, stop = (0, width) if cps.size < _TRIM_MIN else _scan_columns(cps, gmin)
    sub = cps[:, first:stop]
    if not sub.dtype.isnative:
        sub = sub.astype(np.uint32)                # native C-contiguous copy of the scanned columns only
    if sub.flags.c_contiguous:
        lo = sub.view(np.uint16).reshape(c.size, 2 * (stop - first))
        lo = lo[:, 0::2] if sys.byteorder == "little" else lo[:, 1::2]
    else:
        lo = np.bitwise_and(sub, 0xFFFF)           # strided column slice: low 16 bits as uint32 values
    hit = tab[lo]
    if not hit.any():
        return c, np.empty(0, dtype=np.intp)
    return c, np.flatnonzero(hit.any(axis=1))


def replacement(a, dtype, method):
    import numpy as np
    out = _stock_vec_string()(a, dtype, method)     # exceptions/warnings exactly as stock
    if a.size == 0:
        return out
    width = a.dtype.itemsize // 4
    c, rows = _grow_rows(a)
    if rows.size == 0:
        return out                                     # no element can grow: stock is right, return its object
    mapped = [getattr(s, method)() for s in c[rows].tolist()]
    longest = max(map(len, mapped))
    if longest <= width:
        return out                                     # nothing was cut: stock is right, return its object
    wide = np.dtype((np.str_, longest)).newbyteorder(a.dtype.byteorder)
    res = out.astype(wide)                             # C-contiguous like stock's fresh output
    flat = res.reshape(-1)
    flat[rows] = mapped
    return res


# ------------------------------------------------------------------------------------------- equality / oracle
def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: identical type, dtype (incl. width and byte order), shape and bytes."""
    import numpy as np
    return (type(stock_out) is type(new_out) and isinstance(new_out, np.ndarray)
            and stock_out.dtype == new_out.dtype and stock_out.dtype.str == new_out.dtype.str
            and stock_out.shape == new_out.shape and stock_out.tobytes() == new_out.tobytes())


def oracle(a, method):
    """Exact answer: Python's str method on each element (element = numpy's item value, trailing NULs dropped).
    Returns {index: str} and the width a right answer needs (at least the input width)."""
    import numpy as np
    exp = {}
    for idx in np.ndindex(a.shape):
        s = str(a[idx])
        exp[idx] = getattr(str, method)(s)
    need = max([len(v) for v in exp.values()] + [a.dtype.itemsize // 4])
    return exp, need


def _matches_oracle(r, a, exp, need, exact_width=True) -> bool:
    import numpy as np
    if type(r) is not np.ndarray or r.shape != a.shape or r.dtype.kind != "U":
        return False
    if (r.dtype.byteorder == ">") != (a.dtype.byteorder == ">"):
        return False
    w = r.dtype.itemsize // 4
    if (w != need) if exact_width else (w < need):
        return False
    return all(str(r[idx]) == v for idx, v in exp.items())


def _identical(x, y) -> bool:
    return (type(x) is type(y) and x.dtype.str == y.dtype.str and x.shape == y.shape and x.strides == y.strides
            and x.flags.c_contiguous == y.flags.c_contiguous and x.flags.f_contiguous == y.flags.f_contiguous
            and x.flags.writeable == y.flags.writeable and x.tobytes() == y.tobytes())


# ------------------------------------------------------------------------------------------- fuzz input
_ASCII = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -_.'"
_SPECIAL = ("ßẞŉǰΐΰﬀﬁﬂﬃﬄﬅﬆİı"
            "σςΣǄǅǆǇǈǊǋᾳᾼῳŸÿµ"
            "ſևẖẗᾀᾈ̇́éÉøæÅёЖ"
            "\U00010400\U00010428\U0001e900\U0001e922აᎠꭰⱥɐ")


def _rand_str(rng):
    n = int(rng.integers(0, 7))
    out = []
    for _ in range(n):
        u = rng.random()
        if u < 0.45:
            out.append(_ASCII[int(rng.integers(len(_ASCII)))])
        elif u < 0.88:
            out.append(_SPECIAL[int(rng.integers(len(_SPECIAL)))])
        elif u < 0.97:
            out.append(chr(int(rng.integers(0, 0x110000))))      # any code point, lone surrogates included
        else:
            out.append("\x00")                                   # embedded NUL
    return "".join(out)


def random_case(rng):
    """One random fixed-width str array: various widths, shapes, byte orders and memory layouts."""
    import numpy as np
    kind = rng.random()
    if kind < 0.06:
        strs, shape = [_rand_str(rng)], ()
    elif kind < 0.7:
        k = int(rng.integers(1, 9))
        strs, shape = [_rand_str(rng) for _ in range(k)], (k,)
    else:
        r, c = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        strs, shape = [_rand_str(rng) for _ in range(r * c)], (r, c)
    natural = max([len(s) for s in strs] + [1])
    w = natural + (int(rng.integers(0, 4)) if rng.random() < 0.4 else 0)
    bo = ">" if rng.random() < 0.15 else "<"
    a = np.array(strs, dtype=f"{bo}U{w}").reshape(shape)
    lay = rng.random()
    if len(shape) == 2 and lay < 0.25:
        a = np.asfortranarray(a)
    elif len(shape) == 1 and shape[0] > 2 and lay < 0.3:
        a = a[::2]
    return a


# ------------------------------------------------------------------------------------------- certificate
MINIMAL_EXAMPLES = (   # (data, stock answer seen on numpy 2.5.3); the right answer is computed by the oracle
    (["ß", "aß"], ["SS", "AS"]),       # the audit check r2_24: width U2, 'ASS' is cut to 'AS'
    (["ß"], ["S"]),                     # width U1, 'SS' is cut to 'S'
)


def _cyrillic_words(rng, n):
    import numpy as np
    al = np.array(list("абвгдежзийклмнопрстуфхцчшщ"))
    return ["".join(rng.choice(al, int(rng.integers(3, 10)))) for _ in range(n)]


def _checked_cases():
    """Inputs the hostile checks timed or reported: {name: (array, stock_cuts, untrimmed)}. untrimmed: the table lookup
    must read every column (an element fills the width with a code point >= U+00DF)."""
    import numpy as np
    rng = np.random.default_rng(31)
    cyr = _cyrillic_words(rng, 5000)
    long_word = "".join(rng.choice(np.array(list("абвгдежзийклмнопрстуфхцчшщ")), 64))
    german = [w[:2] + "ß" + w[2:] if i % 3 == 0 else w for i, w in enumerate(cyr)]
    greek = ["".join(rng.choice(np.array(list("αβγδεζηθικλμνξοπρστυφχψω")), int(rng.integers(3, 10))))
             for _ in range(5000)]
    return {
        "3 elements, stock cuts": (np.array(["aß", "b", "c"]), True, False),
        "Cyrillic + one 64-letter word, natural width": (np.array(cyr + [long_word]), False, True),
        "Greek + one 40-letter word, natural width": (np.array(greek + ["ω" * 40]), False, True),
        "Cyrillic, 1/3 with ß, + one long word ending in ß, natural width":
            (np.array(german + [long_word[:-1] + "ß"]), True, True),
        "Cyrillic, U64 (padding)": (np.array(cyr, dtype="U64"), False, False),
        "Cyrillic, big-endian, + one long word": (np.array(cyr + [long_word]).astype(">U64"), False, True),
    }


def certificate(n_cases: int = 2500, seed: int = 20261207, n_big: int = 150) -> CertResult:
    """Every replaced call goes through the real enabled wrapper (core.enabled, public numpy.strings / numpy.char
    functions); stock is the compiled _vec_string called directly.
    (1) minimal examples upper(['ß','aß']) and upper(['ß']): stock ['SS','AS'] / ['S'], oracle ['SS','ASS'] /
    ['SS'], enabled = oracle; (2) n_cases seeded random arrays, each with all five methods: enabled == oracle (values,
    width = max(input width, longest mapping), shape, byte order) on every call; where stock == oracle the enabled
    result is identical to stock (dtype string, shape, strides, flags, bytes); stock must be wrong at least once;
    (3) all 1,114,112 code points re-scanned: the growing set equals the table and every member hits the prefilter;
    (4) family calls (Cyrillic, Greek, CJK, Norwegian, all-ß, growing Greek); (5) n_big random arrays tiled to at
    least _TRIM_MIN code units, about half at natural width and the rest widened by 1-40 padding columns, with all five methods (the
    padding-trim path): enabled == oracle, identical to stock where stock is right; (6) the inputs the hostile checks
    reported (3-element array where stock cuts, natural-width text with one long non-ASCII element, padded and
    big-endian text): enabled == oracle, identical to stock where nothing can grow, the untrimmed path taken where
    stated; calls outside the domain (dtype with metadata, bytes) go to stock and give stock's own result. Every
    domain call must be counted as replaced and every outside call as fallback by the core."""
    if _core.stock_callable(PID) is not None:
        return CertResult(False, "the certificate installs the enabled wrapper itself: run it with the patch off")
    stock = _stock_vec_string()
    with _core.enabled(PID, certify=False):
        if _core.stock_callable(PID) is not stock:
            return CertResult(False, "the installed stock is not the compiled _vec_string the certificate checked")
        return _certify_enabled(stock, n_cases, seed, n_big)


def _certify_enabled(stock, n_cases, seed, n_big) -> CertResult:
    import numpy as np
    methods = sorted(CASE_METHODS)
    mods = (np.strings, np.char)
    n_in = 0                                         # calls the core must count as replaced

    def call(a, m, i=0):
        nonlocal n_in
        n_in += 1
        return getattr(mods[i % 2], m)(a)
    for data, stock_seen in MINIMAL_EXAMPLES:
        a = np.array(data)
        exp, need = oracle(a, "upper")
        right = [exp[(i,)] for i in range(len(data))]
        s = stock(a, a.dtype, "upper")
        r = call(a, "upper")
        if s.tolist() != stock_seen or s.tolist() == right:
            return CertResult(False, f"minimal example {data!r} not reproduced: stock {s.tolist()!r}, oracle {right!r}")
        if not _matches_oracle(r, a, exp, need) or r.tolist() != right:
            return CertResult(False, f"minimal example {data!r}: enabled {r.tolist()!r} dtype {r.dtype}")
    rng = np.random.default_rng(seed)
    calls = stock_wrong = stock_right = bad_oracle = bad_identity = 0
    for _ in range(n_cases):
        a = random_case(rng)
        for m in methods:
            calls += 1
            exp, need = oracle(a, m)
            s = stock(a, a.dtype, m)
            r = call(a, m, calls)
            if not _matches_oracle(r, a, exp, need):
                bad_oracle += 1
            if _matches_oracle(s, a, exp, need, exact_width=False):
                stock_right += 1
                if not _identical(s, r):
                    bad_identity += 1
            else:
                stock_wrong += 1
    if bad_oracle or bad_identity or stock_wrong == 0:
        return CertResult(False, f"{calls} calls: enabled != oracle {bad_oracle}, differs from stock where stock "
                                 f"is right {bad_identity}, stock wrong {stock_wrong}")
    # (3) the prefilter's set: every code point re-scanned on this machine
    import unicodedata
    scanned = scan_grow_set()
    gmin, tab = _lookup()
    if unicodedata.unidata_version == GROW_RANGES_UNIDATA and scanned != table_grow_set():
        return CertResult(False, f"grow set on this Python ({len(scanned)} code points) differs from the table")
    if any(not tab[cp & 0xFFFF] for cp in scanned) or (scanned and gmin != min(scanned)):
        return CertResult(False, "prefilter table misses a code point whose case mapping grows")
    # (4) families: text that cannot grow must re-run no element and come back as stock's own result
    fam_calls = 0
    for name, (strs, can_grow) in _families().items():
        a = np.array(strs)
        if not can_grow and _grow_rows(a)[1].size:
            return CertResult(False, f"family {name}: an element that cannot grow would re-run the str method")
        for m in methods:
            fam_calls += 1
            exp, need = oracle(a, m)
            s = stock(a, a.dtype, m)
            r = call(a, m, fam_calls)
            if not _matches_oracle(r, a, exp, need):
                return CertResult(False, f"family {name}, {m}: enabled != oracle")
            if not can_grow and not _identical(s, r):
                return CertResult(False, f"family {name}, {m}: differs from stock where nothing can grow")
    # (5) the padding-trim path (arrays of at least _TRIM_MIN code units)
    big_calls = big_trimmed = big_wrong = 0
    for _ in range(n_big):
        a0 = random_case(rng).reshape(-1)
        if a0.size == 0:
            continue
        w0 = a0.dtype.itemsize // 4
        w = w0 + (0 if rng.random() < 0.5 else int(rng.integers(1, 41)))   # natural width: cut AND trimmed
        reps = -(-_TRIM_MIN // (a0.size * w)) + int(rng.integers(0, 3))
        a = np.tile(a0, reps).astype(np.dtype((np.str_, w)).newbyteorder(a0.dtype.byteorder))
        cps = np.ascontiguousarray(a).view(np.dtype(np.uint32).newbyteorder(a.dtype.byteorder)).reshape(a.size, w)
        if int(cps.max()) >= gmin and _scan_columns(cps, gmin) != (0, w):
            big_trimmed += 1
        for m in methods:
            big_calls += 1
            exp, need = oracle(a, m)
            s = stock(a, a.dtype, m)
            r = call(a, m, big_calls)
            if not _matches_oracle(r, a, exp, need):
                return CertResult(False, f"trim path, {m}, {a.dtype.str} x {a.size}: enabled != oracle")
            if _matches_oracle(s, a, exp, need, exact_width=False):
                if not _identical(s, r):
                    return CertResult(False, f"trim path, {m}: differs from stock where stock is right")
            else:
                big_wrong += 1
    if big_trimmed == 0 or big_wrong == 0:
        return CertResult(False, f"trim path not exercised (trimmed arrays {big_trimmed}, stock wrong {big_wrong})")
    # (6) the inputs the hostile checks reported
    chk_calls = 0
    for name, (a, can_grow, untrimmed) in _checked_cases().items():   # can_grow: stock cuts some element
        w = a.dtype.itemsize // 4
        cps = np.ascontiguousarray(a).view(np.dtype(np.uint32).newbyteorder(a.dtype.byteorder)).reshape(a.size, w)
        if untrimmed and _scan_columns(cps, gmin) != (0, w):
            return CertResult(False, f"checked case {name}: expected the untrimmed lookup")
        if not can_grow and _grow_rows(a)[1].size:
            return CertResult(False, f"checked case {name}: an element that cannot grow would re-run")
        cut = False
        for m in methods:
            chk_calls += 1
            exp, need = oracle(a, m)
            s = stock(a, a.dtype, m)
            r = call(a, m, chk_calls)
            if not _matches_oracle(r, a, exp, need):
                return CertResult(False, f"checked case {name}, {m}: enabled != oracle")
            if _matches_oracle(s, a, exp, need, exact_width=False):
                if not _identical(s, r):
                    return CertResult(False, f"checked case {name}, {m}: differs from stock where stock is right")
            else:
                cut = True
        if cut != can_grow:
            return CertResult(False, f"checked case {name}: stock cut {cut}, expected {can_grow}")
    n_out = 0
    for a in (np.array(["ß", "aß"], dtype=np.dtype("U2", metadata={"k": 1})), np.array([b"ab", b"c"])):
        for m in methods:
            n_out += 1
            s = stock(a, a.dtype, m)
            r = getattr(np.strings, m)(a)
            if not _identical(s, r):
                return CertResult(False, f"outside call {a.dtype}, {m}: not stock's result")
    st = _core.active()[PID]
    if st.get("replaced") != n_in or st.get("fallback") != n_out or len(st) != 2:
        return CertResult(False, f"core counters {st}, expected replaced {n_in}, fallback {n_out}")
    return CertResult(True, f"all through the enabled wrapper: minimal examples stock ['SS','AS'] / ['S'] vs oracle "
                            f"['SS','ASS'] / ['SS'] reproduced, enabled right; "
                            f"{n_cases} random arrays with all five methods = {calls} calls: enabled == oracle on all, "
                            f"stock wrong on {stock_wrong}, identical to stock on all {stock_right} where stock is right; "
                            f"grow set re-scanned over all 1114112 code points = {len(scanned)} code points, all in "
                            f"the prefilter; {fam_calls} family calls: right, no element re-run where nothing can "
                            f"grow; padding-trim path: {big_calls} calls ({big_trimmed} arrays trimmed, stock wrong on "
                            f"{big_wrong}): right; {chk_calls} calls on the inputs the hostile checks reported: right, "
                            f"untrimmed path where stated; {n_out} outside calls: stock's result; core counted "
                            f"replaced {n_in}, fallback {n_out}")


def _families():
    """Fixed inputs of the kinds the hostile check timed: {name: (strings, can_grow)}."""
    return {
        "Cyrillic": (["привет", "МИР", "ёлка", "Щука", "ъыьэюя", "ЁЖИК"], False),
        "Greek (final sigma, tonos)": (["λόγος", "ΣΟΦΙΑ", "άέήίόύώ", "ὈΔΥΣΣΕΎΣ", "ς", "Σ"], False),
        "CJK": (["的一是不了", "人我在有他", "中大来上国", "日本語", "한국어"], False),
        "Norwegian": (["blåbær", "ØL", "ærlig", "Ås", "abc"], False),
        "all with ß": (["straße", "ßa", "Fuß", "ß", "aßb"], True),
        "Greek with growing letters": (["ΐ", "ᾳ", "ῼ", "ὐ", "ᾀβ"], True),
    }


# ------------------------------------------------------------------------------------------- bench
def bench_workloads():
    """(name, args, kwargs) for knownwrong bench; args are what numpy.strings.upper passes to _vec_string. Covers a tiny
    call inside the guard where stock cuts, an ordinary one, large ones (ASCII, non-ASCII at natural width, with one
    long element so the padding skip does not apply, padded, with and without ß) and calls that fall back to stock."""
    import numpy as np
    rng = np.random.default_rng(7)
    letters = np.array(list("abcdefghijklmnopqrstuvwxyz"))
    words = ["".join(rng.choice(letters, int(rng.integers(3, 10)))) for _ in range(100_000)]
    ascii_u10 = np.array(words, dtype="U10")
    german = [w[:4] + "ß" + w[4:] if i % 3 == 0 else w for i, w in enumerate(words)]
    german_u12 = np.array(german, dtype="U12")          # wide enough: stock right, every ß element re-run
    german_nat = np.array(german)                        # natural width: stock cuts some elements
    cyr_words = _cyrillic_words(rng, 100_000)
    cyr = np.array(cyr_words)
    cyr_long = np.array(cyr_words + ["".join(rng.choice(np.array(list("абвгдежз")), 64))])
    cyr_u64 = np.array(cyr_words, dtype="U64")
    tiny = np.array(["aß", "b", "c"])
    ordinary = np.array(german[:1000])
    tiny_b = np.array([b"ab", b"c", b"d"])
    big_b = np.array([w.encode() for w in words])

    def w(name, a):
        return (name, (a, a.dtype, "upper"), {})
    return [w("upper, 3 words, one with ß (tiny, stock cuts)", tiny),
            w("upper, 1,000 words, 1/3 with ß, natural width (ordinary)", ordinary),
            w("upper, 100k ASCII words, U10", ascii_u10),
            w("upper, 100k Cyrillic words, natural width", cyr),
            w("upper, 100k Cyrillic words + one 64-letter word (no padding skip)", cyr_long),
            w("upper, 100k Cyrillic words, U64 (padding skipped)", cyr_u64),
            w("upper, 100k words, 1/3 with ß, U12 (stock right)", german_u12),
            w("upper, 100k words, 1/3 with ß, natural width (stock cuts)", german_nat),
            w("falls back: upper, 3 bytes (S) words", tiny_b),
            w("falls back: upper, 100k bytes (S) words", big_b)]


# Target pins required by the core's hardened identity rule, recorded on 7 Dec 2026 with core.target_pins() on this
# PC (CPython 3.13). The target is a C function (a builtin bound to numpy._core._multiarray_umath), so the core's pin
# is the bytes of that extension file: the same hash as the patch's own extension pin above, which is kept.
PINS["2.5.3"].update({   # numpy-strings-case: numpy 2.5.3, target kind: C function
    "file: compiled module _multiarray_umath.cp313-win_amd64.pyd that defines the target (bytes)":
        "db35bf93aeb4bb054c87b525cc83e8dbcbf00c6555ab8599c5cb83f6b0662da9",
})

PATCH = Patch(
    id=PID,
    kind=WRONG_ANSWER_FIXED,
    module="numpy._core.strings",
    qualname="_vec_string",
    distribution="numpy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("numpy.strings.upper, lower, capitalize, swapcase and title (numpy.char.* are the same objects; chararray "
           "methods call them) cut the result to the input width when a case mapping lengthens a string "
           "(upper(['ß']) gives ['S']). For plain fixed-width str (U) arrays without dtype metadata, given as "
           "ndarrays, chararrays or lists of str, the enabled functions return Python's full str-method result for "
           "every element in a str dtype just wide enough, byte order kept, and stock's own result object whenever "
           "nothing was cut."),
    limits=("Goes to stock unchanged: bytes (S) arrays (they cannot grow), StringDType arrays, U arrays whose dtype "
            "carries metadata (even metadata={}; these stay cut), every other numpy.strings function that uses "
            "_vec_string (mod, encode, decode, join, split, ...) and every call that is not (plain ndarray, its own dtype, "
            "method name). The guard tests the exact types of these arguments by identity; an argument of any other "
            "type goes to stock. Not reached at all: inputs that __array_function__ sends elsewhere (dask, cupy, "
            "...) and code that calls numpy._core.multiarray._vec_string itself. When an element grows, the result dtype is "
            "wider than the input; code that relies on the width staying fixed sees a different dtype. On invalid "
            "code points above U+10FFFF the caller gets stock's SystemError, and stock runs twice. If the widening "
            "step fails (e.g. MemoryError) the caller gets stock's cut result and core.active() counts "
            "replacement_failed. Proven only on numpy 2.5.3 win-amd64 (sources and extension file pinned); the "
            "table of growing code points is for unicodedata 15.1.0 and is re-scanned by the certificate (another "
            "version: full scan on first use). Cost: every replaced call runs stock and then scans every element's "
            "code points, so it costs more than stock; run knownwrong bench. The max passes of that scan "
            "always read the full dtype width; only the table lookup skips padding columns, and only in arrays of "
            "at least 4,096 code units where no element's last column holds a code point at or above U+00DF (the "
            "dtype is wider than the longest element, or the elements that fill it end in a lower code point). "
            "Elements holding one of the 103 code points whose case mapping is longer than one character, or a code "
            "point above U+FFFF that shares its low 16 bits with one of them, re-run the Python str method. The 103 "
            "(GROW_RANGES): ß, İ, ŉ, ǰ, և, ẖ-ẚ, ﬀ-ﬆ, ﬓ-ﬗ and these Greek letters: those with ypogegrammeni or "
            "prosgegrammeni (iota subscript or adscript); small alpha, eta, iota, upsilon and omega with perispomeni "
            "alone; small iota and upsilon with dialytika and an accent, ΐ and ΰ included; small upsilon with psili, "
            "alone or with an accent; small rho with psili."),
    cert_test="tests/test_patch_numpy_strings_case.py",
    opt_in=False,
    aliases=(),
    on_fallback=None,
    notes=("The target is the private module global numpy._core.strings._vec_string, which all five functions call; "
           "the guard admits only their exact call (array, its own dtype, method name). _vec_string has no "
           "signature Python can read, so the core has no binding step for it and the guard sends every other call "
           "shape to stock. Python's str methods are the oracle (numpy documents the functions as calling them "
           "element-wise); Unicode special casing (final sigma, Turkish dotted I) is whatever CPython's unicodedata "
           "does, in stock and replacement alike."),
    bench=bench_workloads,
    report=lambda so, no, args, kw: (f"stock dtype {so.dtype}, enabled {no.dtype}; elements cut by stock "
                                     f"{int((so.astype(no.dtype) != no).sum())}"),
    verify_quote="For plain fixed-width str (U) arrays without dtype metadata, enabled numpy.strings/numpy.char upper, lower, capitalize, swapcase and title return Python's full str-method result per element, in a dtype just wide enough, byte order kept. When nothing was cut they return stock's own result object. Errors, warnings and argument state match stock. Every other input goes to stock.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
)
