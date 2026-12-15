"""Patch: scipy.sparse.coo_array fancy-index assignment: (A) repeated positions keep the FIRST value, not the last;
(B) one index list with an int not next to it after a leading slice is laid out wrongly (coordinates outside).

Kind WRONG_ANSWER_FIXED.

FAULT A. A = coo_array(np.zeros((2, 2), int)); A[[0, 0], [1, 1]] = [3, 4] leaves 3 at (0, 1);
numpy, and scipy's lil, dok and csr formats, leave 4 (the last write wins). Also A[[0, 0], [1, 1]] = [3, 0] leaves 3
where numpy leaves 0, and A[[0, 0], :] = [[1, 2], [3, 4]] keeps the first row.

The cause (scipy 1.18.1, scipy/sparse/_coo.py, _coo_base.__setitem__): after building the coordinates of every
written element, stock removes repeated coordinates with `_, ind = np.unique(new_coords, axis=1, return_index=True)`,
and return_index gives the index of the FIRST occurrence, so the first value written to a position is kept (the
source comment says "keep 1st data found"). Before that, stock has already dropped every zero of the dense
right-hand side (`x.nonzero()` in _get_dense_data_and_coords), so a repeated position whose last value is 0 keeps an
earlier non-zero value. Assignments without repeated positions are not affected.

The fix does not re-implement the assignment. Inside the guard it finds, for every target position, the LAST element
of the broadcast index that writes it (zeros included), shrinks the index arrays and the right-hand side to those
elements, and hands that duplicate-free assignment to the stock __setitem__ (core.stock_callable). Calls without
repeated positions never reach the replacement, except those of fault B.

FAULT B. A = coo_array(np.zeros((2, 3, 2, 2))); A[:, [0, 1, 2], :, 1] = 5.0 stores coordinate 2 on the first axis,
whose length is 2. The family: 4 or more axes, a slice first, exactly one index list or integer array, and at
least one int that is not next to it. The cause (same method): stock's _validate_indices, in its branch for one
index array, returns the indexed shape with the array's axes at the place of the first int/array index, while the
code of __setitem__ that builds the coordinates takes the array's axes FIRST (numpy's layout when the int and the
array are not adjacent). The right-hand side is broadcast to the first shape and its coordinates are read with the
second, so two groups of axes are swapped whenever their lengths differ: coordinates outside the array or at wrong
positions, or an error although numpy accepts the call (with equal lengths the answer is right).
The fix lays the new entries out with stock's own code for the same assignment written with every int as an int64
index array of the list's shape, holding the int; with two or more index arrays stock takes its other branch, whose
layout is numpy's. x is converted as below and broadcast to numpy's indexed shape first (numpy's rules: length-1
axes and leading length-1 axes too), so stock neither squeezes nor broadcasts it; when positions repeat, the
assignment is also reduced as for fault A. It runs in three steps (_layout_assign): stock's call with the rewritten
key on an EMPTY array of the same shape and dtype (there is no stored entry to compare, so the rewritten ints cost
nothing there; the array then holds exactly the new entries); stock's call with the caller's key and the scalar 0
on a twin of the array that shares its arrays (stock's _zero_many removes the entries at the named positions, an int
first narrowing the search to the entries on its slice, and a zero right-hand side appends nothing); then the new
entries are appended as stock's last three lines do (np.hstack of old and new, has_canonical_format = False).
An int of the key may be a Python int, a numpy integer scalar or a 0-d integer ndarray (stock's isintlike and
numpy both read the latter as the int it holds).
Every call of the family that the guard lets through reaches the replacement, repeated positions or not. Where
stock raises today although numpy accepts the call, the enabled call gives numpy's answer instead of the error.
Still sent to stock (where the fault stays, including coordinates outside the array): right-hand sides numpy
refuses (there is no right answer; a replacement that raised would make the core run stock anyway), sparse
right-hand sides, keys with None or boolean arrays, empty index lists or slices (nothing is written), uint64 index
arrays, conversions that could warn and then fail (as for fault A), and keys or values that are not of exact plain
types.

Every replaced call changes the array only at its last step (the result of stock's call on a twin, or the appended
entries, is bound to it then), so if the replacement raises, MemoryError included, the core runs stock on the array
as the caller gave it.

The right-hand side x is converted to the array's dtype with stock's values. A 'safe' numpy cast is done here (it
cannot warn or fail). Any other cast is done by stock's own code on a scratch array, so its warning comes from stock's
line in _coo.py; the guard admits such a cast only when it sets no floating-point flag and cannot warn and then fail (no nan, inf,
subnormal or out-of-range float or complex value for the target dtype, no complex values inside a list or Python
scalar for a real dtype). In shadow mode stock has already converted x and warned, so the replacement converts x itself without a
warning (see _converted).

SHADOW MODE, fault B: stock has already changed the array, possibly with entries outside it, so the replacement
rebuilds the fixed result from the entries stock left untouched (see _shadow_fixed) and returns it; equal() reads
stock's coordinates first and says "different" without making stock's array dense when any lies outside. The
ledger line then records same: false with the shapes, dtypes and the SHA-256 of the inputs, as for every patch.

Every type test in the guard is by identity (core.exact_type): an argument, key entry, slice bound or list element
whose exact type is not a plain one sends the call to stock.

coo_matrix is not affected: it has its own __setitem__ that raises TypeError, so only coo_array reaches the method.
"""
from __future__ import annotations

import math
import threading

from .. import core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source

PID = "scipy-coo-setitem-duplicates"

# ---------------------------------------------------------------------------------------------------- pins
_PINNED = (
    ("_coo_base.__setitem__", lambda m, ix: m._coo_base.__dict__["__setitem__"]),
    ("_coo_base._zero_many", lambda m, ix: m._coo_base._zero_many),
    ("_get_dense_data_and_coords", lambda m, ix: m._get_dense_data_and_coords),
    ("_ravel_coords", lambda m, ix: m._ravel_coords),
    ("_index._validate_indices", lambda m, ix: ix._validate_indices),
    ("_index._asindices", lambda m, ix: ix._asindices),
    ("_index._broadcast_arrays", lambda m, ix: ix._broadcast_arrays),
    ("coo_matrix.__setitem__ (raises TypeError)", lambda m, ix: m.coo_matrix.__dict__["__setitem__"]),
    # the names stock actually calls are the bindings in _coo (from ._index import ...): pin those too
    ("_coo._validate_indices binding", lambda m, ix: m._validate_indices),
    ("_coo._broadcast_arrays binding", lambda m, ix: m._broadcast_arrays),
    # fault B: stock's __setitem__ must tell the rewritten integer-index arrays from ints (isintlike), and the
    # shadow path rebuilds the array with the coo_array constructor's check of the coordinates
    ("_coo.isintlike binding", lambda m, ix: m.isintlike),
    ("_coo_base._check", lambda m, ix: m._coo_base._check),
    # fault B's three steps (_layout_assign) build the empty scratch array with the coo_array constructor, run
    # stock's __setitem__ and _zero_many (pinned above) and rely on coo_array adding no __init__/__new__ of its own
    ("_coo_base.__init__", lambda m, ix: m._coo_base.__dict__["__init__"]),
)
_SAME_OBJECT = (("_coo._validate_indices binding", "_validate_indices"),
                ("_coo._broadcast_arrays binding", "_broadcast_arrays"))


def _pin_one(obj) -> str:
    # inspect.getsource follows __wrapped__, so a wrapper would hash as the code it wraps: refuse any pinned object
    # that carries __wrapped__ (for the TARGET itself the core does this too, and pins its code object)
    if getattr(obj, "__wrapped__", None) is not None:
        return "refused: carries __wrapped__ (a wrapper, not the stock code)"
    return sha256_source(obj)


def pin_values(stock) -> dict:
    """SHA-256 of the source of the stock method and of every helper the fixed path relies on (all pure Python),
    including the _coo bindings stock calls; a binding that is not the _index function itself is refused."""
    import scipy.sparse._coo as m
    import scipy.sparse._index as ix
    out = {"scipy/sparse/_coo.py _coo_base.__setitem__ (stock object, inspect.getsource)": _pin_one(stock)}
    for name, get in _PINNED[1:]:
        out[name + " (inspect.getsource)"] = _pin_one(get(m, ix))
    for name, attr in _SAME_OBJECT:
        if getattr(m, attr, None) is not getattr(ix, attr, None):
            out[name + " (inspect.getsource)"] = f"refused: _coo.{attr} is not scipy.sparse._index.{attr}"
    import scipy.sparse._sputils as su
    if getattr(m, "isintlike", None) is not getattr(su, "isintlike", None):
        out["_coo.isintlike binding (inspect.getsource)"] = "refused: _coo.isintlike is not scipy.sparse._sputils.isintlike"
    own = [n for n in ("__init__", "__new__", "__setitem__", "_zero_many", "__slots__") if n in m.coo_array.__dict__]
    if own:
        out["_coo_base.__init__ (inspect.getsource)"] = f"refused: coo_array defines its own {own}"
    return out


# proven on scipy 1.18.1 (pure-Python code path; no compiled code is involved in the patched method)
PINS = {
    "1.18.1": {
        "scipy/sparse/_coo.py _coo_base.__setitem__ (stock object, inspect.getsource)":
            "d266a30ae957a6b38a8a64b365ddd0a7f1f444ff5a079c8008dc8e57d11ca09b",
        "_coo_base._zero_many (inspect.getsource)":
            "19030cfddbcf925591911750e9cbb9f204607218646a179915de273e4a2c226f",
        "_get_dense_data_and_coords (inspect.getsource)":
            "aad223c51786f27d722a894c1c41c390ab2984a8fdf30b89b59a97bd40d824e5",
        "_ravel_coords (inspect.getsource)":
            "ec89aaa32262fba615a9c72b39e2f501919997ef253869b04607413a9df92020",
        "_index._validate_indices (inspect.getsource)":
            "b0f0765d7aa1f9ae1b862fb6c261cb57c86ed041ee207117180d40f231e0a663",
        "_index._asindices (inspect.getsource)":
            "957f90ad433796138be1a973b7283ba154f5b67d6a19113b667960d861819fd6",
        "_index._broadcast_arrays (inspect.getsource)":
            "37279450d91521cd7ff25b71f930c579ee3d789851d59349c43f7ff58de64c67",
        "coo_matrix.__setitem__ (raises TypeError) (inspect.getsource)":
            "26c805000ca5c05ddc1addca178448f49d9af89f263e5ac9a0f4987299d99473",
        "_coo._validate_indices binding (inspect.getsource)":
            "b0f0765d7aa1f9ae1b862fb6c261cb57c86ed041ee207117180d40f231e0a663",
        "_coo._broadcast_arrays binding (inspect.getsource)":
            "37279450d91521cd7ff25b71f930c579ee3d789851d59349c43f7ff58de64c67",
        "_coo.isintlike binding (inspect.getsource)":
            "ee12b2fe4f22fc8e15bd25bf8ef53f6e59ae29142ee85722ab3e01b8b29ea88f",
        "_coo_base._check (inspect.getsource)":
            "6bcc3a485e3e73e93c66ec7974e2e27e2b79f312bb203ccf0cb848785577c043",
        "_coo_base.__init__ (inspect.getsource)":
            "553817f842b5bd04c9679e1217e5ba9c0b9b701e6999cb07ffcd939c95bd56d8",
    }
}


# ---------------------------------------------------------------------------------------------------- analysis
_X_SCALARS = (int, float, complex, bool)
FAM_B = "fault B family (one index array, a non-adjacent int, a leading slice)"
_NP = {}
_I64 = (-(2 ** 63), 2 ** 63)


def _np_types():
    """(numeric numpy scalar types incl. bool_, integer numpy scalar types) as tuples, for core.exact_type: every
    type test in the guard is by identity, so no hashing or comparing code of the caller's types runs."""
    if not _NP:
        import numpy as np
        num = []
        for c in "?bhilqpBHILQPefdgFDG":
            t = np.dtype(c).type
            if not core.exact_type(t, *num):
                num.append(t)
        _NP["num"] = tuple(num)
        _NP["int"] = tuple(t for t in num if issubclass(t, np.integer))
    return _NP["num"], _NP["int"]


def _stock():
    """The stock __setitem__: the callable the core captured at install while the patch is active (enabled or
    shadow); when the patch is not active, the method in the class is stock."""
    s = core.stock_callable(PID)
    if s is not None:
        return s
    import scipy.sparse._coo as m
    f = m._coo_base.__dict__["__setitem__"]
    return getattr(f, "__forge_stock__", f)


def _int_scalar(v) -> bool:
    return core.exact_type(v, int, *_np_types()[1])


def _int_index(v) -> bool:
    """An int entry of the key: a Python int, a numpy integer scalar, or a 0-d ndarray of an integer dtype (exact
    types only). Stock's isintlike accepts such a 0-d array (np.ndim 0, operator.index) and _validate_indices turns
    it into the int it holds; numpy also reads it as that int."""
    if _int_scalar(v):
        return True
    import numpy as np
    return core.exact_type(v, np.ndarray) and v.ndim == 0 and v.dtype.kind in "iu"


def _plain_seq(obj) -> bool:
    """True when obj is a (nested) list/tuple whose leaves are plain Python numbers, exact numpy number scalars or
    plain numeric ndarrays (all tested by identity of their exact type)."""
    import numpy as np
    num = _np_types()[0]
    stack = [(obj, 0)]
    while stack:
        o, d = stack.pop()
        if core.exact_type(o, list, tuple):
            if d > 32:
                return False
            stack.extend((e, d + 1) for e in o)
        elif core.exact_type(o, *_X_SCALARS) or core.exact_type(o, *num):
            continue
        elif core.exact_type(o, np.ndarray) and o.dtype.kind in "biufc":
            continue
        else:
            return False
    return True


def _quiet_cast(x, xa, dt) -> bool:
    """True when stock's conversion np.asarray(x, dtype=dt) of a cast that is not 'safe' cannot emit a warning and
    then fail: it sets no floating-point flag (so np.errstate cannot warn or raise) and its only possible warning is
    one ComplexWarning, which numpy gives before converting (an ndarray or numpy scalar x, complex into a real dtype).
    Decided on xa = np.asarray(x) by exact value checks; anything not covered gives False (stock)."""
    import numpy as np
    sk, tk = xa.dtype.kind, dt.kind
    if tk == "f" and dt.itemsize < 4:
        return False                         # float16 target: casts into it can overflow
    if sk in "biu":
        return True                          # integer sources: integer casts never set flags, int -> float32/64 cannot
    if sk not in "fc" or xa.dtype.itemsize > (8 if sk == "f" else 16):
        return False
    array_like = core.exact_type(x, np.ndarray, *_np_types()[0])
    if sk == "c" and tk != "c" and not array_like:
        return False                         # complex values in a list / Python scalar: element-wise conversion
    parts = [xa.real.astype(np.float64)]
    if sk == "c" and tk == "c":
        parts.append(xa.imag.astype(np.float64))
    for p in parts:
        if not bool(np.isfinite(p).all()):
            return False
        if p.size == 0:
            continue
        if tk in "iu":
            info = np.iinfo(dt)
            if not (float(p.min()) >= float(info.min) and float(p.max()) < float(info.max) + 1.0):
                return False
        elif tk in "fc":
            fi = np.finfo(dt)
            a = np.abs(p)
            a = a[a != 0]
            if a.size and not (float(a.min()) >= float(fi.tiny) and float(a.max()) <= float(fi.max)):
                return False
    return True


def _plan(args, kwargs):
    """(None, reason) when the call is outside the proven domain, else (plan, "")."""
    import numpy as np
    import scipy.sparse as sp
    if kwargs or len(args) != 3:
        return None, "extra or missing arguments"
    self, key, x = args
    if type(self) is not sp.coo_array:
        return None, "not a plain scipy.sparse.coo_array (subclasses and other formats go to stock)"
    dt = self.dtype
    if dt.kind not in "biufc" or not dt.isnative:
        return None, "unusual dtype of the array (only native bool/int/uint/float/complex are proven)"
    shape = self.shape
    nd = len(shape)
    # ---- key
    if type(key) is not tuple:
        key = (key,)                                # stock and numpy read a non-tuple key as the first axis
    n_ell = sum(1 for el in key if el is Ellipsis)
    if n_ell > 1 or any(el is None for el in key):
        return None, "key with None or several Ellipsis (not proven)"
    if n_ell == 1:
        i = next(j for j, el in enumerate(key) if el is Ellipsis)
        if len(key) - 1 > nd:
            return None, "too many indices (stock raises)"
        key = key[:i] + (slice(None),) * (nd - len(key) + 1) + key[i + 1:]
    if len(key) > nd:
        return None, "too many indices (stock raises)"
    key = key + (slice(None),) * (nd - len(key))   # implicit trailing slices, as stock and numpy
    kinds = []          # 's' slice, 'i' int, 'a' array
    norm = []           # normalised: slice -> range, int -> int, array -> int64 array
    raw = []            # array entries as np.asarray(entry) (what stock's _validate_indices sees)
    for ax, el in enumerate(key):
        N = shape[ax]
        if type(el) is slice:
            bounds = (el.start, el.stop, el.step)
            if not all(v is None or _int_scalar(v) for v in bounds):
                return None, "slice with bounds that are not plain integers"
            if not all(v is None or _I64[0] <= int(v) < _I64[1] for v in bounds):
                return None, "slice bound that does not fit int64 (goes to stock)"
            try:
                r = range(*el.indices(N))
            except Exception:
                return None, "slice that stock rejects"
            if r.step != 1:
                # stock computes np.mod(coords - start, step) with the array's coordinate dtype (often int32): a
                # step outside that dtype raises OverflowError AFTER stock has converted x; such calls go to stock
                cd = self.coords[ax].dtype
                if cd.kind != "i" or not (int(np.iinfo(cd).min) <= r.step <= int(np.iinfo(cd).max)):
                    return None, "slice step that does not fit the array's coordinate dtype (stock raises)"
            kinds.append("s"); norm.append(r); raw.append(None)
        elif _int_index(el):
            v = int(el)
            if not (-N <= v < N):
                return None, "integer index out of range (stock raises)"
            kinds.append("i"); norm.append(v + N if v < 0 else v); raw.append(None)
        elif core.exact_type(el, np.ndarray, list, tuple):
            if type(el) is np.ndarray:
                a = el
            else:
                if not _plain_seq(el):
                    return None, "index list with entries that are not plain numbers"
                try:
                    a = np.asarray(el)
                except Exception:
                    return None, "index list numpy cannot convert"
            if a.dtype.kind not in "iu" or a.ndim == 0:
                return None, "index array that is not an integer array of 1 or more dimensions"
            if a.dtype.kind == "u" and a.dtype.itemsize >= 8:
                return None, ("uint64 index array (stock mixes it with int64 coords into float64 coords; "
                              "not proven, goes to stock)")
            if a.size == 0:
                return None, "empty index array"
            lo, hi = int(a.min()), int(a.max())
            if hi >= N or lo < -N:
                return None, "index array out of range (stock raises)"
            a64 = a.astype(np.int64)
            if lo < 0:
                a64 = np.where(a64 < 0, a64 + N, a64)
            kinds.append("a"); norm.append(a64); raw.append(a)
        else:
            return None, "index entry that is not a slice, int, integer list or plain integer ndarray"
    if "a" not in kinds:
        return None, "no integer-array index (no position can be written twice)"
    adv = [i for i, k in enumerate(kinds) if k != "s"]
    try:
        arr_shape = tuple(np.broadcast_shapes(*[norm[i].shape for i in adv if kinds[i] == "a"]))
    except ValueError:
        return None, "index arrays do not broadcast together (stock raises)"
    n = math.prod(arr_shape)
    contiguous = len(adv) == adv[-1] - adv[0] + 1
    # FAULT B: exactly one index array, an int not next to it, a slice first. stock's _validate_indices (one-array
    # branch) puts the array dims at the first int/array position, numpy (and stock's own coordinate code) put them
    # first. Repaired by handing stock the same assignment with every int written as an index array of the
    # array's shape (stock's several-array branch, whose layout is numpy's), whether or not a position repeats.
    fam_b = not contiguous and kinds.count("a") == 1 and adv[0] != 0
    p = adv[0] if contiguous else 0
    slice_lens = [len(norm[i]) for i in range(nd) if kinds[i] == "s"]
    new_shape = tuple(slice_lens[:p] + list(arr_shape) + slice_lens[p:])
    if fam_b and 0 in new_shape:
        return None, FAM_B + ": an empty slice, nothing is written (goes to stock)"
    if (n <= 1 or 0 in new_shape) and not fam_b:
        return None, "nothing can be written twice (at most one index element, or an empty slice)"
    # ---- value
    if not (core.exact_type(x, np.ndarray, *_X_SCALARS, *_np_types()[0])
            or (core.exact_type(x, list, tuple) and _plain_seq(x))):
        return None, ("right-hand side is not a plain ndarray, list, tuple or numeric scalar of an exact type "
                      "(sparse and subclasses go to stock)")
    try:
        xa = np.asarray(x)
    except Exception:
        return None, "right-hand side numpy cannot convert (stock raises)"
    if xa.dtype.kind not in "biufc":
        return None, "right-hand side dtype is not bool/int/uint/float/complex"
    xs = xa.shape
    if xa.ndim > len(new_shape):
        extra = xa.ndim - len(new_shape)
        if not (fam_b and all(v == 1 for v in xs[:extra])):
            return None, "right-hand side has more dimensions than the indexed space (stock squeezes; not proven)"
        xs = xs[extra:]                  # numpy drops leading length-1 axes of the right-hand side
    try:
        if tuple(np.broadcast_shapes(xs, new_shape)) != new_shape:
            return None, ((FAM_B + ": numpy refuses this right-hand side (goes to stock unchanged)") if fam_b else
                          "right-hand side does not broadcast to the indexed shape")
    except ValueError:
        return None, ((FAM_B + ": numpy refuses this right-hand side (goes to stock unchanged)") if fam_b else
                      "right-hand side does not broadcast to the indexed shape (stock raises)")
    if not (fam_b or xa.size == 1 or xa.shape == new_shape or 1 not in xa.shape):
        # (fault B: the replacement broadcasts x to numpy's indexed shape itself, so stock never squeezes it)
        return None, ("right-hand side with a length-1 axis: stock squeezes it before broadcasting, which can "
                      "differ from numpy (separate issue, not proven)")
    # ---- repeated positions: last occurrence in C order of the index broadcast
    cols = [np.broadcast_to(norm[i], arr_shape).reshape(-1) for i in adv]
    dims = [shape[i] for i in adv]
    if math.prod(dims) < 2 ** 62:
        lin = np.ravel_multi_index(cols, dims) if len(cols) > 1 else cols[0]
        _, first_rev = np.unique(lin[::-1], return_index=True)
    else:
        _, first_rev = np.unique(np.stack(cols)[:, ::-1], axis=1, return_index=True)
    if first_rev.size == n:
        if not fam_b:
            return None, "no position is written twice (stock is right here)"
        kept = None                                # fault B only: hand stock the whole rewritten assignment
    else:
        kept = (n - 1) - first_rev
    # ---- the key as stock itself reads it: stock must accept it (the replacement converts x only for a key stock
    # accepts; slice steps that would fail later in stock were sent to stock above) and lay it out as numpy does
    import scipy.sparse._coo as m
    try:
        _, st_shape, st_pos, st_none = m._validate_indices(args[1], shape, "coo")
    except Exception:
        return None, "key that stock's _validate_indices rejects (stock raises its own error)"
    key2 = None
    if fam_b:
        # the rewritten key: every int becomes an int64 index array of the index array's shape, holding the int
        # (made non-negative); numpy reads both keys alike. Stock must read it with numpy's shape and positions.
        key2 = tuple(np.full(arr_shape, norm[i], dtype=np.int64) if k == "i" else (raw[i] if k == "a" else key[i])
                     for i, k in enumerate(kinds))
        try:
            _, st_shape, st_pos, st_none = m._validate_indices(key2, shape, "coo")
        except Exception:
            return None, FAM_B + ": stock's _validate_indices rejects the rewritten key (goes to stock)"
    if tuple(st_shape) != new_shape or list(st_pos) != adv or st_none:
        return None, "stock reads the key with a different indexed shape than numpy (not proven)"
    # a safe cast (np.can_cast 'safe') of x's own dtype to self.dtype is exact and can neither warn nor raise, so x may
    # be converted here; any other cast is done by stock's own code (see _converted) and must not warn and then fail
    safe = bool(np.can_cast(xa.dtype, dt, casting="safe"))
    if not safe and not _quiet_cast(x, xa, dt):
        return None, ("right-hand side whose conversion to the array's dtype could warn and then fail (nan, inf or "
                      "values out of range for the dtype, complex values in a list or Python scalar); goes to stock")
    return dict(key=key, kinds=kinds, raw=raw, norm=norm, arr_shape=arr_shape, n=n, p=p, new_shape=new_shape,
                kept=kept, safe=safe, x_shape=xa.shape, xa=xa, fam_b=fam_b, key2=key2), ""


_TL = threading.local()       # the plan the guard just made, handed to the replacement of the same call


def guard(*args, **kwargs):
    _TL.last = None
    try:
        plan, why = _plan(args, kwargs)
    except Exception as e:     # noqa: BLE001 - a guard never raises: an error sends the call to stock
        return False, f"guard error: {type(e).__name__}: {e}"
    if plan is None:
        return False, why
    _TL.last = (args[0], args[1], args[2], plan)
    return True, ""


def _converted(plan, self, x):
    """x converted to self.dtype with the values of stock's np.asarray(x, dtype=self.dtype).
    'safe' cast: done here (exact, silent). Shadow mode (core.in_shadow()): stock has already converted x and given
    its warning, so the conversion is done here without one. The guard has excluded every cast that sets a
    floating-point flag, so the only warning numpy's cast could give is the ComplexWarning of complex into int, uint
    or float; that cast keeps the real part, so the real part is cast instead. Complex into bool is cast directly
    (numpy gives no warning there, and True means either part is non-zero). No warnings filter is changed, so other
    threads are not affected. Otherwise stock converts x: it assigns x to an empty scratch coo_array of x's own
    shape, so a warning comes from stock's own line in _coo.py and an exception is stock's own; self is not touched
    before that succeeded."""
    import numpy as np
    import scipy.sparse as sp
    dt = self.dtype
    xa = plan["xa"]
    if plan["safe"]:
        return xa.astype(dt)
    if core.in_shadow():
        with np.errstate(all="ignore"):
            if core.exact_type(x, np.ndarray, *_np_types()[0]):
                src = xa.real if (xa.dtype.kind == "c" and dt.kind in "iuf") else xa
                return src.astype(dt)
            return np.asarray(x, dtype=dt)       # list / tuple / Python scalar: stock's own call (the guard sends
            #                                      complex values in these for a real dtype to stock)
    shp = plan["x_shape"]
    scratch = sp.coo_array(shp if len(shp) else (1,), dtype=dt)
    _stock()(scratch, Ellipsis, x)
    return scratch.toarray().reshape(shp)


def _reduced(plan, self, x):
    """The duplicate-free assignment that has the numpy (last-write-wins) effect: (key, x) for stock."""
    import numpy as np
    xa = _converted(plan, self, x)
    ns, p, n, r = plan["new_shape"], plan["p"], plan["n"], len(plan["arr_shape"])
    if xa.ndim > len(ns):                          # fault B only: leading length-1 axes, dropped as numpy does
        xa = xa.reshape(xa.shape[xa.ndim - len(ns):])
    if plan["kept"] is None:
        # fault B, no position written twice: the rewritten key and x broadcast to numpy's indexed shape (so stock
        # neither squeezes nor broadcasts it)
        return plan["key2"], np.broadcast_to(xa, ns)
    xb = np.broadcast_to(xa, ns).reshape(ns[:p] + (n,) + ns[p + r:])
    # keep the number of index dimensions: stock's result layout depends on it (an all-zero right-hand side of
    # 1 dimension returns early with the old coords, of 2+ dimensions it re-stacks them as int64)
    m = plan["kept"].size
    ashape = (m,) + (1,) * (r - 1)
    xk = np.ascontiguousarray(np.take(xb, plan["kept"], axis=p)).reshape(ns[:p] + ashape + ns[p + r:])
    key = []
    for k, el, a, v in zip(plan["kinds"], plan["key"], plan["raw"], plan["norm"]):
        if k == "a":
            key.append(np.broadcast_to(a, plan["arr_shape"]).reshape(-1)[plan["kept"]].reshape(ashape))
        elif k == "i" and plan["fam_b"]:
            key.append(np.full(ashape, v, dtype=np.int64))   # fault B: the int as an index array (numpy's layout)
        else:
            key.append(el)                         # slices and ints exactly as the caller gave them
    return tuple(key), xk


def _shadow_fixed(plan, P, key, x, k2, x2, stock):
    """Fault B in shadow mode. P is the array AFTER stock's call, which may hold entries at wrong positions, even
    outside the array, so a copy of P cannot simply be rewritten. Stock's call removes the entries at the positions
    the key names and appends its new entries at the END of data and coords; how many it appends depends only on the
    shape, dtype, key and x, so stock's same call on an empty scratch array of P's shape tells (only its length is
    read: its coordinates can lie outside the array). The entries before them are P's untouched entries; the fixed
    call is made on a new array holding those (the coo_array constructor checks they lie inside). x is converted
    without a warning first, so stock's scratch call converts nothing and warns nothing."""
    import numpy as np
    import scipy.sparse as sp
    xq = _converted(plan, P, x)                    # in shadow mode: quiet
    scratch = sp.coo_array(P.shape, dtype=P.dtype)
    stock(scratch, key, xq)
    k = len(scratch.data)
    keep = len(P.data) - k
    if keep < 0:
        raise ValueError("stock appended more entries than the array holds")
    tgt = sp.coo_array((np.array(P.data[:keep]), tuple(np.array(c[:keep]) for c in P.coords)), shape=P.shape)
    _layout_assign(tgt, key, k2, x2, stock)
    return tgt


def _layout_assign(T, key, k2, x2, stock):
    """Fault B: the assignment T[key] = x in three steps, each done by stock's own code where it is right.
    1. stock's call with the rewritten key k2 and x2 (x already converted and laid out as numpy does) on an EMPTY
       coo_array of T's shape and dtype: _zero_many has no stored entry to compare, and the array then holds exactly
       the new entries, laid out by stock's branch for several index arrays (numpy's layout).
    2. stock's call with the caller's key and the scalar 0 on a second coo_array object that shares T's arrays (its
       __dict__ is a copy of T's; stock only rebinds data, coords and has_canonical_format, it writes into no array):
       _zero_many reads the caller's key, so a plain int first narrows the search to the entries on its slice, and
       the entries at the named positions are removed; a zero right-hand side appends nothing.
    3. the new entries are appended to what step 2 left, as stock's last three lines do (np.hstack of old and new,
       has_canonical_format = False), and only then bound to T.
    T is not changed before step 3 has computed everything, so if a step raises (MemoryError included), T is as the
    caller gave it."""
    import numpy as np
    import scipy.sparse as sp
    scratch = sp.coo_array(T.shape, dtype=T.dtype)
    stock(scratch, k2, x2)
    Z = _twin(T)
    stock(Z, key, 0)
    data = _append_data(Z.data, scratch.data)
    coords = tuple(np.hstack(c) for c in zip(Z.coords, scratch.coords))
    T.data = data
    T.coords = coords
    T.has_canonical_format = False


def _append_data(old, new):
    import numpy as np
    return np.hstack([old, new])


def replacement(self, key, x):
    last, _TL.last = getattr(_TL, "last", None), None
    if last is not None and last[0] is self and last[1] is key and last[2] is x:
        plan = last[3]
    else:                                          # called directly, not right after the guard
        try:
            plan, _ = _plan((self, key, x), {})
        except Exception:                          # noqa: BLE001
            plan = None
    stock = _stock()
    if plan is None:                               # only reachable when called directly; guard already said no
        return stock(self, key, x)
    k2, x2 = _reduced(plan, self, x)
    if core.in_shadow():
        # shadow mode has already run stock on self: never touch self again; work on a copy and return it.
        if plan["fam_b"]:
            return _shadow_fixed(plan, self, key, x, k2, x2, stock)
        # (An assignment rewrites every position it names, so the copy ends in the state the fixed call gives.)
        tgt = self.copy()
        stock(tgt, k2, x2)
        return tgt
    if plan["fam_b"]:
        _layout_assign(self, key, k2, x2, stock)
        return None
    # fault A: stock's call on a twin that shares self's arrays (stock only rebinds attributes), then its attributes
    # are bound to self in one step, so self is as the caller gave it if stock's call raises
    Z = _twin(self)
    stock(Z, k2, x2)
    self.__dict__.update(Z.__dict__)
    return None


def _twin(T):
    """A second coo_array object whose __dict__ is a copy of T's: it shares T's arrays; stock's __setitem__ only
    rebinds data, coords and has_canonical_format, so T is not changed by a call on the twin."""
    import scipy.sparse as sp
    Z = sp.coo_array.__new__(sp.coo_array)
    Z.__dict__.update(T.__dict__)
    return Z


# ---------------------------------------------------------------------------------------------------- oracle
def oracle(A, key, x):
    """Exact numpy semantics, written out: every element of the indexed space, in C order, writes its value into a
    dense copy one at a time, so the last write wins by construction. The target of each element comes from numpy
    getitem on an array of position ids (getitem has no repeated-write question)."""
    import numpy as np
    D = A.toarray()
    ids = np.arange(D.size).reshape(D.shape)
    G = np.asarray(ids[key])
    xa = np.asarray(x, dtype=A.dtype)
    if xa.ndim > G.ndim and all(v == 1 for v in xa.shape[:xa.ndim - G.ndim]):
        xa = xa.reshape(xa.shape[xa.ndim - G.ndim:])          # numpy drops leading length-1 axes
    xb = np.broadcast_to(xa, G.shape)
    flat = D.reshape(-1)
    for idx in np.ndindex(G.shape):
        flat[int(G[idx])] = xb[idx]
    return flat.reshape(D.shape)


def _dense_equal(a, b) -> bool:
    import numpy as np
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def _same_internals(A, B) -> bool:
    import numpy as np
    if type(A) is not type(B) or A.shape != B.shape or A.dtype != B.dtype:
        return False
    if A.data.dtype != B.data.dtype or not np.array_equal(A.data, B.data, equal_nan=A.data.dtype.kind in "fc"):
        return False
    if len(A.coords) != len(B.coords):
        return False
    for a, b in zip(A.coords, B.coords):
        if a.dtype != b.dtype or not np.array_equal(a, b):
            return False
    return bool(A.has_canonical_format == B.has_canonical_format)


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule. __setitem__ returns None and changes the array in place; in shadow mode the replacement runs on a
    copy and returns it, so compare the stock-changed array (args[0]) with that copy: same shape, dtype and values.
    Fault B: stock's array can hold coordinates outside its shape, and making such an array dense can write outside
    its memory; its coordinates are read first, and when any lies outside (or is not an integer) the rule says False
    without making it dense. When both outputs are None (bench, enabled calls) there is nothing to compare and the
    rule says True."""
    if new_out is None and stock_out is None:
        return True
    A = args[0]
    if not _inside(A):
        return False
    return _dense_equal(A.toarray(), new_out.toarray())


def _inside(A) -> bool:
    """True when every stored coordinate of A is an integer inside A's shape (read from .coords only)."""
    if len(A.coords) != len(A.shape):
        return False
    for c, N in zip(A.coords, A.shape):
        if c.dtype.kind not in "iu" or (c.size and (int(c.min()) < 0 or int(c.max()) >= N)):
            return False
    return True


# ---------------------------------------------------------------------------------------------------- certificate
MINIMAL = dict(shape=(2, 2), key=([0, 0], [1, 1]), x=[3, 4])


def _apply(fn, A, key, x):
    """Run fn(A, key, x) on A; return ('ok', None) or ('err', (type, message))."""
    try:
        fn(A, key, x)
        return "ok", None
    except Exception as e:     # noqa: BLE001 - exceptions are compared, never swallowed silently
        return "err", (type(e), str(e))


def _assign(A, key, x):
    A[key] = x                 # the public entry point: the enabled wrapper while the patch is on


_DTYPES = ("float64", "int64", "int32", "int8", "uint8", "bool", "complex128", "float32")
_IDX_DTYPES = ("int64", "int32", "uint8", "intp", "int8", "int16", "uint32", "uint64")

# guard reasons under which stock may still be wrong (documented limits: these calls are not covered by the proof)
_UNCOVERED = (FAM_B, "uint64 index array", "right-hand side with a length-1 axis",
              "stock reads the key with a different indexed shape", "right-hand side whose conversion")


def _random_case(rng):
    """(A, key, x, errstate settings or None)."""
    import numpy as np
    import scipy.sparse as sp
    nd = int(rng.choice([1, 2, 2, 2, 3, 3, 4, 4]))
    shape = tuple(int(v) for v in rng.integers(1, 6 if nd < 4 else 5, nd))
    dt = np.dtype(_DTYPES[int(rng.integers(len(_DTYPES)))])
    dense = rng.integers(-3, 4, shape) * (rng.random(shape) < 0.4)
    A = sp.coo_array(dense.astype(dt))
    if rng.random() < 0.2 and A.nnz:         # non-canonical: a stored duplicate entry
        A = sp.coo_array((np.concatenate([A.data, A.data[:1]]),
                          tuple(np.concatenate([c, c[:1]]) for c in A.coords)), shape=shape)
    # key: per axis slice / int / array, at least one array
    kinds = [str(rng.choice(["a", "a", "i", "s"])) for _ in range(nd)]
    if nd == 4 and rng.random() < 0.3:      # the one-array layout family (goes to stock) and its covered relatives
        kinds = ["s", "i", "s", "a"] if rng.random() < 0.5 else ["s", "a", "s", "i"]
    if "a" not in kinds:
        kinds[int(rng.integers(nd))] = "a"
    m = int(rng.integers(1, 7))
    two_d = rng.random() < 0.25
    m2 = int(rng.integers(1, 4))
    key = []
    for ax, k in enumerate(kinds):
        N = shape[ax]
        if k == "s":
            st = int(rng.choice([1, 1, 2, -1]))
            key.append(slice(None, None, st) if rng.random() < 0.6 else slice(int(rng.integers(0, N)), None, st))
        elif k == "i":
            key.append(int(rng.integers(-N, N)))
        else:
            if two_d:
                shp = (m, 1) if ax % 2 == 0 else (1, m2)
            else:
                shp = (m,)
            v = rng.integers(-N, N, shp) if rng.random() < 0.3 else rng.integers(0, N, shp)
            form = rng.random()
            if form < 0.35:
                key.append(v.tolist())
            elif form < 0.6 or (v.min() < 0 and form < 0.8):
                key.append(v.astype(np.int64))
            else:
                idt = np.dtype(_IDX_DTYPES[int(rng.integers(len(_IDX_DTYPES)))])
                if idt.kind == "u" and v.min() < 0:
                    idt = np.dtype(np.int16)
                key.append(v.astype(idt))
    u = rng.random()
    full = [isinstance(el, slice) and el == slice(None) for el in key]
    if u < 0.15 and full[-1] and nd > 1:              # implicit trailing slices
        while len(key) > 1 and isinstance(key[-1], slice) and key[-1] == slice(None):
            key = key[:-1]
    elif u < 0.3 and any(full):                        # one full slice written as Ellipsis
        key[full.index(True)] = Ellipsis
    key = tuple(key) if (len(key) > 1 or rng.random() < 0.5) else key[0]
    # x: scalar, full shape, trailing shape, size-1, list; now and then values whose cast warns or raises
    G = np.arange(math.prod(shape)).reshape(shape)[key]
    gs = np.shape(G)
    vals = rng.integers(-3, 4, gs) * (rng.random(gs) < 0.7)
    form = rng.random()
    if form < 0.1:
        x = int(vals.reshape(-1)[0])
    elif form < 0.17 and len(gs) > 1 and 1 not in gs[1:]:
        x = vals[0].astype(dt)                 # broadcast over the leading axis
    elif form < 0.22:
        x = np.array([vals.reshape(-1)[0]], dtype=dt)
    elif form < 0.38:
        x = vals.tolist()
    elif form < 0.46:
        x = vals + 1j * (rng.random(gs) < 0.3)        # complex into any dtype: ComplexWarning when not complex
    elif form < 0.5:
        x = vals.astype(np.float64)
        x.reshape(-1)[int(rng.integers(x.size))] = np.nan    # nan: 'invalid value' warning into integer dtypes
    elif form < 0.53:
        x = (vals * 100).tolist()                      # python ints that may not fit int8/uint8: OverflowError
    elif form < 0.57:
        x = vals * 1.5                                 # float64 into int / float32: stock converts, no warning
    elif form < 0.6:
        x = (vals + 1j * (rng.random(gs) < 0.5)).astype(np.complex128)
        x.reshape(-1)[int(rng.integers(x.size))] = complex(np.nan, 1)   # ComplexWarning, then the nan cast
    elif form < 0.62:
        x = [np.complex128(v) for v in vals.reshape(-1)] if vals.ndim == 1 else vals.tolist()
    else:
        x = vals.astype(dt) if dt.kind != "f" or rng.random() < 0.5 else vals.astype(dt) + 0.5
    if rng.random() < 0.02:               # an out-of-range index now and then: both must raise the same error
        if isinstance(key, tuple):
            key = (shape[0] + 1,) + key[1:]
        else:
            key = [shape[0] + 1]
    err = {"all": "raise"} if rng.random() < 0.1 else None
    return A, key, x, err


def _broke_cases():
    """Calls that broke earlier versions: (shape, dtype, key, x, errstate, expected) with expected 'stock' (the guard
    sends it to stock; result, warnings and exceptions are stock's), 'right' (replaced, = oracle, stock's warnings) or
    'right_or_same_error'."""
    import numpy as np
    s = slice(None)
    u64 = np.uint64
    return [
        ((2, 3, 4, 5), "float64", (s, 0, s, [1, 1]), 7, None, "right"),     # fault B family (once sent to stock)
        ((2, 3, 4, 5), "float64", (s, [1, 1], s, 0), 7, None, "right"),
        ((2, 3, 4, 5), "float64", (s, 0, Ellipsis, [1, 1]), 7, None, "right"),
        ((2, 3, 2, 3), "float64", (s, 0, s, [2, 2]), np.array([[5, 6], [7, 8]]), None, "right"),
        ((3, 3, 3, 3), "float64", (s, 0, s, [0, 0, 1]), np.arange(1, 28).reshape(3, 3, 3), None, "right"),
        ((2, 3, 2, 2), "float64", (s, [0, 1, 2], s, 1), 5.0, None, "right"),                 # fault B minimal
        ((2, 3, 2, 2), "float64", (s, [0, 1, 2], s, np.array(1)), 5.0, None, "right"),       # 0-d integer array
        ((2, 3, 2, 2), "int32", (s, [0, 1, 2], s, np.array(-1, ">i2")), np.arange(12).reshape(3, 2, 2), None,
         "right"),
        ((2, 3, 2, 2), "int64", (s, [0, 1, 2], s, 1), np.arange(12).reshape(3, 2, 2), None, "right"),  # stock raises
        ((2, 3, 2, 2), "int64", (s, [0, 1, 2], s, 1), np.arange(12).reshape(2, 3, 2), None, "stock"),  # numpy refuses
        ((2, 3, 2, 2), "float64", (s, [0, 1, 2], s, 1), np.array([1 + 1j, 2, 3]).reshape(3, 1, 1), None, "right"),
        ((3, 3), "float64", (np.array([0, 0], u64), [1, 1]), [3, 4], None, "stock"),        # uint64 index arrays
        ((4,), "int64", np.array([1, 1], u64), [3, 4], None, "stock"),
        ((2, 3, 4), "float64", (np.array([1, 1], u64), s, np.array([2, 2], u64)), 5.0, None, "stock"),
        ((200,), "int8", np.array([-5, -5], np.int8), [300, 4], None, "stock"),   # stock's key error before x's
        # stock's conversion warns (ComplexWarning) and then raises: to stock, so the warning comes once
        ((2, 2), "int64", ([0, 0], [1, 1]), np.array([1 + 2j, np.nan + 1j]), {"invalid": "raise"}, "stock"),
        ((2, 2), "float32", ([0, 0], [1, 1]), np.array([1e300 + 1j, 2]), {"over": "raise"}, "stock"),
        ((3, 3), "int8", ([0, 0, 1], [1, 1, 2]), np.array([1 + 1j, np.inf, 2]), {"all": "raise"}, "stock"),
        ((2, 2), "int8", ([0, 0], [1, 1]), [np.complex128(1 + 1j), 300], None, "stock"),
        ((2, 2), "int64", ([0, 0], [1, 1]), np.array([np.nan, 4.0]), None, "stock"),     # cast warning (nan)
        # slice steps stock cannot use (OverflowError after x's ComplexWarning), bounds beyond int64: to stock
        ((2, 3), "float64", ([0, 0], slice(0, 3, 2 ** 70)), np.array([[1 + 1j], [4 + 1j]]), None, "stock"),
        ((2, 3), "int32", ([0, 0], slice(0, 3, 2 ** 31)), np.array([[1 + 1j], [4 + 1j]]), None, "stock"),
        ((2, 3), "float64", ([0, 0], slice(None, None, -(2 ** 62))), np.array([[1 + 1j], [4 + 1j]]), None, "stock"),
        ((2, 3), "float64", ([0, 0], slice(0, 2 ** 80)), np.array([[1 + 1j], [4 + 1j]]), None, "stock"),
        ((2, 3, 4, 5), "float64", ([1, 1], 0, s, s), np.arange(40.0).reshape(2, 4, 5), None, "right"),
        ((2, 3, 4, 5), "float64", (0, s, s, [1, 1]), np.arange(24.0).reshape(2, 3, 4), None, "right"),
        ((2, 3, 4, 5), "int32", (s, [1, 1], [2, 2], s), np.arange(20).reshape(2, 2, 5), None, "right"),
        ((2, 3, 4, 5), "float64", ([0, 0], s, 1, [2, 2]), np.arange(6.0).reshape(2, 3), None, "right"),
        ((2, 2), "float64", ([0, 0], [1, 1]), np.array([1 + 2j, 3 + 4j]), None, "right"),   # ComplexWarning, once
        ((2, 2), "int64", ([0, 0], [1, 1]), np.array([1 + 2j, 3 + 4j]), {"all": "raise"}, "right"),
        ((2, 2), "float32", ([0, 0], [1, 1]), np.array([1.5, 2.5]), {"all": "raise"}, "right"),
        ((2, 2), "int8", ([0, 0], [1, 1]), [300, 4], None, "right_or_same_error"),   # stock's OverflowError
    ]


def _run_rec(fn, A, key, x, err=None):
    """fn(A, key, x) with every warning recorded: (status, exception, [(category, text, file, line)])."""
    import warnings
    import numpy as np
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with np.errstate(**(err or {})):
            st, ex = _apply(fn, A, key, x)
    return st, ex, [(v.category, str(v.message), v.filename, v.lineno) for v in w]


def _quiet(f, *a):
    import warnings
    import numpy as np
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with np.errstate(all="ignore"):
                return f(*a)
        except Exception:      # noqa: BLE001
            return None


def _safe_dense(A):
    """A.toarray(), or None when A's coords are not integer or out of range: stock's own result in the uncovered
    families can carry float64 coords (uint64 index) or out-of-range coords (one-array layout family), and toarray on
    out-of-range coords writes outside the dense buffer, so it is never called on such an array."""
    if not _inside(A):
        return None
    return A.toarray()


def _numpy_dense(A, key, x):
    import numpy as np
    D = A.toarray()
    D[key] = np.asarray(x, dtype=A.dtype)
    return D


def _delta(before, after) -> dict:
    return {k: after.get(k, 0) - before.get(k, 0) for k in after}


def _cert_enabled(stock, n_cases, seed):
    """Runs while the patch is enabled: every enabled call goes through A[key] = x (the real wrapper), stock is
    called directly. Returns (ok, detail)."""
    import re
    import warnings
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse._coo as m
    # ---- (1) minimal example
    A0 = sp.coo_array(np.zeros(MINIMAL["shape"], dtype=np.int64))
    want = oracle(A0, MINIMAL["key"], MINIMAL["x"])
    S, R = A0.copy(), A0.copy()
    stock(S, MINIMAL["key"], MINIMAL["x"])
    b = core.stats(PID)
    _assign(R, MINIMAL["key"], MINIMAL["x"])
    d = _delta(b, core.stats(PID))
    if not (int(want[0, 1]) == 4 and int(S.toarray()[0, 1]) == 3 and _dense_equal(R.toarray(), want)
            and d["replaced"] == 1):
        return False, (f"minimal example: oracle {want.tolist()}, stock {S.toarray().tolist()}, enabled "
                       f"{R.toarray().tolist()}, wrapper counts {d}")
    # ---- (2) calls that broke earlier versions
    n_broke = 0
    for shape, dt, key, x, err, expect in _broke_cases():
        A = sp.coo_array(np.zeros(shape, dtype=dt))
        S, R = A.copy(), A.copy()
        s = _run_rec(stock, S, key, x, err)
        b = core.stats(PID)
        r = _run_rec(_assign, R, key, x, err)
        d = _delta(b, core.stats(PID))
        tag = f"case {shape} {key!r} {x!r} {err}"
        if d["replacement_failed"] or d["guard_raised"]:
            return False, f"{tag}: wrapper counts {d}"
        if expect == "stock":
            if d["fallback"] != 1 or s != r or (s[0] == "ok" and not _same_internals(S, R)):
                return False, f"{tag}: not sent to stock or not stock's outcome ({d}; stock {s}; enabled {r})"
        else:
            if s[2] != r[2]:
                return False, f"{tag}: warnings differ: stock {s[2]}, enabled {r[2]}"
            if r[0] == "err" or (s[0] == "err" and expect != "right"):
                if expect != "right_or_same_error" or s[:2] != r[:2] or d["replacement_raised_like_stock"] != 1:
                    return False, f"{tag}: exceptions differ: stock {s[1]}, enabled {r[1]} ({d})"
            else:
                w = _quiet(oracle, A, key, x)
                rd = _safe_dense(R)
                if d["replaced"] != 1 or w is None or rd is None or not _dense_equal(rd, w):
                    return False, f"{tag}: enabled result is not the oracle's ({d})"
        n_broke += 1
    # ---- (3) a tracer put on top of the enabled wrapper sees one call per user call (stock comes from the core)
    w_now = m._coo_base.__dict__["__setitem__"]
    seen = []

    def tracer(self_, key, val):
        seen.append(1)
        return w_now(self_, key, val)
    for x in (np.array([1 + 2j, 3 + 4j]), [3.0, 4.0]):
        A = sp.coo_array(np.zeros((2, 2), np.int32))
        b = core.stats(PID)
        m._coo_base.__setitem__ = tracer
        try:
            _quiet(_assign, A, ([0, 0], [1, 1]), x)
        finally:
            m._coo_base.__setitem__ = w_now
        d = _delta(b, core.stats(PID))
        if len(seen) != 1 or d["replaced"] != 1 or d["fallback"] != 0:
            return False, f"tracer on top: {len(seen)} calls seen for one user call, wrapper counts {d}"
        seen.clear()
    # ---- (4) a user warning filter by module acts the same on stock and enabled
    out = []
    for fn in (stock, _assign):
        A = sp.coo_array(np.zeros((2, 2)))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning, module=re.escape("scipy.") + ".*")
            fn(A, ([0, 0], [1, 1]), np.array([1 + 2j, 3 + 4j]))
        out.append(len(w))
    if out != [0, 0]:
        return False, f"module warning filter: stock saw {out[0]} warnings, enabled {out[1]}"
    # ---- (5) seeded random cases
    rng = np.random.default_rng(seed)
    c = dict(cases=0, replaced=0, stock_wrong=0, stock_right=0, identical=0, raised_same=0, oracle_vs_numpy_bad=0,
             fallback=0, fallback_stock_wrong=0, warned=0, errstate=0, four_d=0, uint64=0, bad=0,
             stock_raised_fixed=0)
    first_bad = ""
    for t in range(n_cases):
        A, key, x, err = _random_case(rng)
        c["cases"] += 1
        c["four_d"] += A.ndim == 4
        c["errstate"] += err is not None
        c["uint64"] += any(isinstance(k, np.ndarray) and k.dtype == np.uint64
                           for k in (key if isinstance(key, tuple) else (key,)))
        S, R = A.copy(), A.copy()
        ss, se, sw = _run_rec(stock, S, key, x, err)
        why = guard(A.copy(), key, x)[1]
        b = core.stats(PID)
        rs, re_, rw = _run_rec(_assign, R, key, x, err)
        d = _delta(b, core.stats(PID))
        c["warned"] += bool(sw)
        if d["replacement_failed"] or d["guard_raised"] or sum(d.values()) != 1:
            c["bad"] += 1
            first_bad = first_bad or f"case {t}: wrapper counts {d}"
            continue
        if sw != rw:
            c["bad"] += 1
            first_bad = first_bad or f"case {t}: warnings differ: stock {sw}, enabled {rw} ({d})"
            continue
        want = _quiet(oracle, A, key, x)
        if ss == "err" and rs == "ok" and d["replaced"] == 1:
            # fault B: stock raises although numpy accepts; the enabled call must give numpy's answer
            Dn = _quiet(_numpy_dense, A, key, x)
            rd = _safe_dense(R)
            if Dn is not None and want is not None and rd is not None and _dense_equal(rd, want) \
                    and _dense_equal(Dn, want):
                c["stock_raised_fixed"] += 1
            else:
                c["bad"] += 1
                first_bad = first_bad or f"case {t}: stock raised, enabled result is not numpy's (key {key!r})"
            continue
        if ss == "err" or rs == "err":
            if (ss, se) == (rs, re_):
                c["raised_same"] += 1
            else:
                c["bad"] += 1
                first_bad = first_bad or f"case {t}: exceptions differ: stock {se}, enabled {re_}"
            continue
        if d["fallback"]:
            c["fallback"] += 1
            if not _same_internals(S, R):
                c["bad"] += 1
                first_bad = first_bad or f"case {t}: fallback not identical to stock"
                continue
            sd = _safe_dense(S)
            if want is not None and (sd is None or not _dense_equal(sd, want)):
                c["fallback_stock_wrong"] += 1
                if not why.startswith(_UNCOVERED):
                    c["bad"] += 1
                    first_bad = first_bad or f"case {t}: stock wrong on a call the guard sent to stock ({why})"
            continue
        c["replaced"] += 1
        Dn = _quiet(_numpy_dense, A, key, x)
        if want is None or Dn is None or not _dense_equal(Dn, want):
            c["oracle_vs_numpy_bad"] += 1
        rd = _safe_dense(R)
        if want is None or rd is None or not _dense_equal(rd, want):
            c["bad"] += 1
            first_bad = first_bad or f"case {t}: enabled call differs from the oracle (key {key!r})"
            continue
        sd = _safe_dense(S)
        if sd is not None and _dense_equal(sd, want):
            c["stock_right"] += 1
            if _same_internals(S, R):
                c["identical"] += 1
            else:
                c["bad"] += 1
                first_bad = first_bad or f"case {t}: stock right but enabled array not identical to stock's"
        else:
            c["stock_wrong"] += 1
    ok = (c["bad"] == 0 and c["stock_wrong"] > 0 and c["oracle_vs_numpy_bad"] == 0 and c["four_d"] > 0
          and c["uint64"] > 0 and c["warned"] > 0 and c["errstate"] > 0 and c["raised_same"] > 0
          and c["identical"] == c["stock_right"] and c["cases"] >= 2000)
    if not ok:
        return False, f"FAILED {c}; {first_bad}"
    return True, (f"minimal example stock 3 vs oracle 4, enabled 4; {n_broke} earlier breaking calls pass; a tracer "
                  f"on top sees one call; module warning filter same; {c['cases']} seeded cases through A[key] = x: "
                  f"{c['replaced']} replaced, all = oracle, stock wrong on {c['stock_wrong']}, identical to stock "
                  f"on {c['identical']}/{c['stock_right']} where stock is right; {c['fallback']} fallbacks identical "
                  f"to stock; {c['raised_same']} same exception; warnings identical on all ({c['warned']} warned, "
                  f"{c['errstate']} under np.errstate raise)")


MINIMAL_B = dict(shape=(2, 3, 2, 2), key=(slice(None), [0, 1, 2], slice(None), 1), x=5.0)


def _fam_b_case(rng):
    """(A, key, x, errstate settings or None): a call of the fault B family (4 to 6 axes, a leading slice, exactly
    one index list or integer array, at least one int not next to it), with every kind of right-hand side: scalar,
    zeros, numpy's layout, broadcastable, length-1 axes, leading length-1 axes, stock's own layout (numpy may
    refuse it), shapes numpy refuses, lists, casts that warn; ints negative, numpy ints, several; Ellipsis and
    implicit trailing slices; repeated positions now and then."""
    import numpy as np
    import scipy.sparse as sp
    while True:
        nd = int(rng.choice([4, 4, 5, 5, 6]))
        kinds = ["s"] + [str(k) for k in rng.choice(["s", "i", "i"], size=nd - 1)]
        kinds[int(rng.integers(1, nd))] = "a"
        adv = [i for i, k in enumerate(kinds) if k != "s"]
        if "i" in kinds and len(adv) != adv[-1] - adv[0] + 1:
            break
    shape = tuple(int(v) for v in rng.integers(1, 5 if nd == 4 else 4, nd))
    dt = np.dtype(_DTYPES[int(rng.integers(len(_DTYPES)))])
    dense = rng.integers(-3, 4, shape) * (rng.random(shape) < 0.3)
    A = sp.coo_array(dense.astype(dt))
    if rng.random() < 0.15 and A.nnz:
        A = sp.coo_array((np.concatenate([A.data, A.data[:1]]),
                          tuple(np.concatenate([c, c[:1]]) for c in A.coords)), shape=shape)
    if rng.random() < 0.2:                                   # int32 coordinates (stock's result upcasts them)
        A = sp.coo_array((A.data, tuple(c.astype(np.int32) for c in A.coords)), shape=shape)
    key = []
    for ax, k in enumerate(kinds):
        N = shape[ax]
        if k == "s":
            r = rng.random()
            key.append(slice(None) if r < 0.6 else (slice(None, None, -1) if r < 0.75 else
                                                    slice(int(rng.integers(0, N)), None, int(rng.choice([1, 2])))))
        elif k == "i":
            v = int(rng.integers(-N, N))
            u = rng.random()
            key.append(np.int64(v) if u < 0.2 else
                       np.array(v, dtype=str(rng.choice(["int64", "int8", ">i4", "uint16"])) if v >= 0 else "int64")
                       if u < 0.35 else v)                                     # 0-d integer arrays read as ints
        else:
            shp = (int(rng.integers(1, 5)),) if rng.random() < 0.8 else (int(rng.integers(1, 3)), int(rng.integers(1, 3)))
            v = rng.integers(-N if rng.random() < 0.3 else 0, N, shp)
            if rng.random() > 0.3 and v.size <= N and v.ndim == 1:
                v = rng.permutation(N)[:v.size]                  # distinct positions (no fault A)
            f = rng.random()
            key.append(v.tolist() if f < 0.4 else v.astype(np.int64) if f < 0.7 else
                       v.astype(np.dtype(str(rng.choice(["int32", "int16", "intp"])))))
    full = [type(el) is slice and el == slice(None) for el in key]
    u = rng.random()
    if u < 0.15 and full[-1]:
        while len(key) > 1 and type(key[-1]) is slice and key[-1] == slice(None):
            key = key[:-1]
    elif u < 0.3 and any(full[1:]):
        key[1 + full[1:].index(True)] = Ellipsis
    key = tuple(key)
    G = np.arange(math.prod(shape)).reshape(shape)[key]
    gs = G.shape
    vals = rng.integers(-3, 4, gs) * (rng.random(gs) < 0.7)
    f = rng.random()
    if f < 0.12:
        x = float(rng.integers(-3, 4)) if rng.random() < 0.5 else int(rng.integers(-3, 4))
    elif f < 0.16:
        x = 0
    elif f < 0.36:
        x = vals.astype(dt)
    elif f < 0.46 and len(gs) > 1:
        x = vals[(0,) * int(rng.integers(1, len(gs)))].astype(dt)                 # broadcast over leading axes
    elif f < 0.56:
        ls = tuple(1 if rng.random() < 0.5 else g for g in gs)                    # length-1 axes
        x = vals[tuple(slice(0, 1) if v == 1 else slice(None) for v in ls)].astype(dt)
    elif f < 0.6:
        x = vals.reshape((1,) * int(rng.integers(1, 3)) + gs).astype(dt)         # leading length-1 axes
    elif f < 0.68:
        x = vals.tolist()
    elif f < 0.74:
        x = vals + 1j * (rng.random(gs) < 0.3)                                    # ComplexWarning for real dtypes
    elif f < 0.84:
        # stock's own layout (the list's axes in place): numpy refuses it unless the shapes agree
        p = adv[0]                                   # every axis before it is a slice
        r = np.ndim(key[kinds.index("a")])
        ar, sl = list(gs[:r]), list(gs[r:])
        x = rng.integers(1, 4, tuple(sl[:p] + ar + sl[p:])).astype(dt)
    elif f < 0.9:
        x = rng.integers(1, 4, tuple(int(v) + 1 for v in gs)).astype(dt)         # numpy refuses
    elif f < 0.93:
        x = vals.astype(np.float64)
        x.reshape(-1)[0] = np.nan                                                # cast warning: goes to stock
    else:
        x = vals * 1.5
    err = {"all": "raise"} if rng.random() < 0.05 else None
    return A, key, x, err


def _cert_fam_b(stock, n_cases, seed):
    """Fault B: the minimal example, then n_cases seeded calls of the family through A[key] = x against numpy's
    own assignment (the oracle) and against stock. Stock's array is never made dense when a coordinate lies outside
    it. Returns (ok, detail)."""
    import numpy as np
    import scipy.sparse as sp
    # ---- minimal example; the right answer is computed by numpy here, never stored
    A0 = sp.coo_array(np.zeros(MINIMAL_B["shape"]))
    D = np.zeros(MINIMAL_B["shape"])
    D[MINIMAL_B["key"]] = MINIMAL_B["x"]
    S, R = A0.copy(), A0.copy()
    stock(S, MINIMAL_B["key"], MINIMAL_B["x"])
    b = core.stats(PID)
    _assign(R, MINIMAL_B["key"], MINIMAL_B["x"])
    d = _delta(b, core.stats(PID))
    if _inside(S) or not _inside(R) or not _dense_equal(R.toarray(), D) or d["replaced"] != 1:
        return False, f"fault B minimal example: stock inside {_inside(S)}, enabled inside {_inside(R)}, counts {d}"
    rng = np.random.default_rng(seed)
    c = dict(cases=0, replaced=0, stock_outside=0, stock_raised_fixed=0, stock_wrong_inside=0, stock_right=0,
             identical=0, numpy_refuses=0, fallback=0, raised_same=0, warned=0, five_six=0, repeats=0, bad=0,
             zero_d_replaced=0)
    first_bad = ""
    for t in range(n_cases):
        A, key, x, err = _fam_b_case(rng)
        c["cases"] += 1
        c["five_six"] += A.ndim >= 5
        plan = _quiet(lambda: _plan((A.copy(), key, x), {})[0])
        c["repeats"] += bool(plan) and plan["kept"] is not None
        c["zero_d_replaced"] += bool(plan) and any(type(k) is np.ndarray and k.ndim == 0 for k in key)
        Dn = _quiet(_numpy_dense, A, key, x)
        S, R = A.copy(), A.copy()
        ss, se, sw = _run_rec(stock, S, key, x, err)
        b = core.stats(PID)
        rs, re_, rw = _run_rec(_assign, R, key, x, err)
        d = _delta(b, core.stats(PID))
        c["warned"] += bool(sw)
        c["numpy_refuses"] += Dn is None
        tag = f"case {t} {A.shape} {A.dtype} {key!r}"
        if d["replacement_failed"] or d["guard_raised"] or sum(d.values()) != 1 or sw != rw:
            c["bad"] += 1
            first_bad = first_bad or f"{tag}: counts {d} or warnings differ ({sw} / {rw})"
            continue
        if d["fallback"] or d["replacement_raised_like_stock"]:
            c["fallback"] += d["fallback"]
            if (ss, se) != (rs, re_) or (ss == "ok" and not _same_internals(S, R)):
                c["bad"] += 1
                first_bad = first_bad or f"{tag}: not stock's outcome"
            elif ss == "err":
                c["raised_same"] += 1
            continue
        c["replaced"] += 1
        want = _quiet(oracle, A, key, x)
        rd = _safe_dense(R)
        if Dn is None or want is None or rd is None or not _dense_equal(Dn, want) or not _dense_equal(rd, want):
            c["bad"] += 1
            first_bad = first_bad or f"{tag}: enabled result is not numpy's"
            continue
        if ss == "err":
            c["stock_raised_fixed"] += 1
            continue
        sd = _safe_dense(S)                       # None when stock stored a coordinate outside the array
        if sd is None:
            c["stock_outside"] += 1
        elif _dense_equal(sd, want):
            c["stock_right"] += 1
            if _same_internals(S, R):
                c["identical"] += 1
            else:
                c["bad"] += 1
                first_bad = first_bad or f"{tag}: stock right, enabled not identical"
        else:
            c["stock_wrong_inside"] += 1
    ok = (c["bad"] == 0 and c["cases"] >= 2000 and c["stock_outside"] > 0 and c["stock_raised_fixed"] > 0
          and c["stock_right"] > 0 and c["identical"] == c["stock_right"] and c["numpy_refuses"] > 0
          and c["five_six"] > 0 and c["repeats"] > 0 and c["warned"] > 0 and c["zero_d_replaced"] > 0)
    if not ok:
        return False, f"fault B FAILED {c}; {first_bad}"
    return True, (f"fault B minimal example: stock stores a coordinate outside, enabled = numpy; {c['cases']} seeded "
                  f"family calls: {c['replaced']} replaced, all = numpy (stock outside the array on "
                  f"{c['stock_outside']}, raised on {c['stock_raised_fixed']}, wrong inside on "
                  f"{c['stock_wrong_inside']}, right on {c['stock_right']} and identical there); {c['fallback']} "
                  f"to stock with stock's outcome ({c['numpy_refuses']} numpy refuses); warnings identical")


def _cert_shadow(stock):
    """Shadow mode: the caller gets stock's outcome and stock's warnings exactly once; the ledger sees the difference."""
    import json
    import os
    import tempfile
    import numpy as np
    import scipy.sparse as sp
    from ..shadow import shadow
    cases = [((2, 2), np.int64, ([0, 0], [1, 1]), [3, 4], None, False),
             ((2, 2), np.float64, ([0, 0], [1, 1]), np.array([1 + 2j, 3 + 4j]), None, False),
             ((2, 2), np.int64, ([0, 0], [1, 1]), np.array([5.0, 5.0]), None, True),
             ((2, 2), np.bool_, ([0, 0], [1, 1]), np.array([1j, 1j]), None, True),     # complex into bool
             ((2, 2), np.bool_, ([0, 0], [1, 1]), np.array([1j, 0j]), None, False),
             ((2, 2), np.int64, ([0, 0], [1, 1]), np.array([np.nan, 4.0]), None, None),          # to stock
             ((2, 2), np.int64, ([0, 0], [1, 1]), np.array([1 + 2j, np.nan + 1j]), {"invalid": "raise"}, None),
             # fault B: stock stores coordinates outside; the line says different, nothing is made dense
             (MINIMAL_B["shape"], np.float64, MINIMAL_B["key"], MINIMAL_B["x"], None, False),
             # fault B where stock is right (equal lengths): the line says same
             ((2, 2, 2, 2), np.float64, (slice(None), [0, 1], slice(None), 1), np.arange(8.0).reshape(2, 2, 2),
              None, True),
             # fault B with existing entries and a repeated position
             ((2, 3, 2, 2), np.int64, (slice(None), [2, 0, 2], slice(None), -1), 7, None, False)]
    fd, led = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    try:
        with shadow([PID], led, certify=False):
            for shape, dt, key, x, err, _ in cases:
                base = np.zeros(shape, dt)
                base.reshape(-1)[::3] = 1                      # existing entries, some at written positions
                S, R = sp.coo_array(base), sp.coo_array(base)
                s = _run_rec(stock, S, key, x, err)
                r = _run_rec(_assign, R, key, x, err)
                if s != r or (s[0] == "ok" and not _same_internals(S, R)):
                    return f"shadow: caller saw {r}, stock alone gives {s} ({x!r})"
            st = core.stats(PID)
        with open(led, encoding="utf-8") as f:
            same = [json.loads(line).get("same") for line in f]
    finally:
        os.remove(led)
    if st.get("shadow_error") or st.get("guard_raised"):
        return f"shadow: counts {st}"
    if same != [c[5] for c in cases if not (c[4] and c[3].dtype.kind == "c")]:
        return f"shadow: ledger 'same' values {same}"
    return ""


def certificate(n_cases: int = 3000, seed: int = 20261207, n_fam_b: int = 2000) -> CertResult:
    """Runs the real enabled wrapper (core.enabled; every enabled call is A[key] = x) against stock called directly:
    (1) the minimal failing example: stock leaves 3, the oracle and the enabled call give 4.
    (2) calls that broke earlier versions: each goes to stock with stock's exact outcome and warnings (one-array
    layouts, uint64 index arrays, key error before x error, conversions that warn and then raise under np.errstate,
    nan casts) or comes out right with stock's warnings once.
    (3) a tracer put on top of the enabled wrapper sees exactly one call per user call.
    (4) a user warning filter by module acts the same on stock and enabled.
    (5) n_cases seeded random assignments (1-D..4-D, 8 dtypes, ints/slices/integer arrays of 8 index dtypes, scalars,
    lists and arrays incl. complex/nan/overflowing values, some under np.errstate(all='raise')): warnings (category,
    text, file, line, count) and exceptions equal stock's; replaced calls equal the oracle (and the oracle numpy's own
    dense assignment); where stock is right the array is identical to stock's; fallbacks are identical to stock and
    stock is wrong on one only for a documented uncovered reason.
    Then shadow mode: the caller gets stock's outcome and stock's warnings once, and the ledger records the difference.
    The patch must not be active when this runs (it installs the wrapper itself)."""
    if core.stock_callable(PID) is not None:
        return CertResult(False, "the patch is already active; the certificate installs the real wrapper itself")
    stock = _stock()
    with core.enabled(PID, certify=False):
        if core.stock_callable(PID) is not stock:
            return CertResult(False, "the wrapper's stock is not the method that was in the class")
        ok, detail = _cert_enabled(stock, n_cases, seed)
        if ok:
            ok, detail_b = _cert_fam_b(stock, n_fam_b, seed + 1)
            detail = detail + "; " + detail_b if ok else detail_b
    if not ok:
        return CertResult(False, detail)
    msg = _cert_shadow(stock)
    if msg:
        return CertResult(False, msg)
    return CertResult(True, detail + "; shadow mode gives stock's outcome and warnings once")


# ---------------------------------------------------------------------------------------------------- bench
def bench_workloads():
    """(name, args, kwargs) for bench.py: replaced calls (tiny, ordinary, large) and calls that go to stock."""
    import numpy as np
    import scipy.sparse as sp
    rng = np.random.default_rng(7)
    out = []
    out.append(("tiny: 2x2 int64, one position written twice",
                (sp.coo_array(np.zeros((2, 2), np.int64)), ([0, 0], [1, 1]), [3, 4]), {}))
    out.append(("tiny, x converted by stock: 2x2 int32, int64 values",
                (sp.coo_array(np.zeros((2, 2), np.int32)), ([0, 0], [1, 1]), np.array([3, 4])), {}))
    B = sp.random_array((50, 50), density=0.1, format="coo", rng=rng)
    out.append(("ordinary: 50x50 nnz 250, 200 writes in a 20x20 corner",
                (B, (rng.integers(0, 20, 200), rng.integers(0, 20, 200)), rng.random(200)), {}))
    n = 2000
    A = sp.random_array((n, n), density=0.0005, format="coo", rng=rng)
    # stock's _zero_many builds an (index axes x nnz x writes) boolean array, so keep nnz * writes modest
    out.append(("large: 2000x2000 nnz 2000, 2000 writes in a 200x200 corner",
                (A.copy(), (rng.integers(0, 200, 2000), rng.integers(0, 200, 2000)), rng.random(2000)), {}))
    # the layout family; equal axis lengths, so stock is right too and the reused array stays valid between runs
    out.append(("layout family: 4-D A[:, list, :, 1] = x, 40x40x40x3, x of numpy's layout",
                (sp.coo_array(np.zeros((40, 40, 40, 3))), (slice(None), np.arange(40), slice(None), 1),
                 rng.random((40, 40, 40))), {}))
    out.append(("falls back: tiny 2x2, no position written twice",
                (sp.coo_array(np.zeros((2, 2), np.int64)), ([0, 1], [1, 1]), [3, 4]), {}))
    perm = rng.permutation(n * n)[:2000]
    out.append(("falls back: 2000x2000 nnz 2000, 2000 distinct writes",
                (A.copy(), (perm // n, perm % n), rng.random(2000)), {}))
    return out


def _report(so, no, args, kwargs):
    import numpy as np
    A, key, x = args
    S = A.copy()
    _stock()(S, key, x)
    sd = _safe_dense(S)              # never dense when stock stored coordinates outside the array
    if sd is None:
        return "stock stores coordinates outside the array on this call"
    bad = int(np.sum(sd != oracle(A, key, x)))
    return f"stock leaves {bad} positions different from numpy on this call"


VERIFY_QUOTE = ""

# Target pins required by the core's identity rule (the target's source text AND its code object), recorded with
# core.target_pins() on CPython 3.13. The patch's own pins are above.
PINS["1.18.1"].update({   # scipy-coo-setitem-duplicates: scipy 1.18.1, target kind: function
    "target function source text (inspect.getsource)":
        "d266a30ae957a6b38a8a64b365ddd0a7f1f444ff5a079c8008dc8e57d11ca09b",
    "target function code object, defaults, closure (cpython-313)":
        "b54f478339ed4ddd6842000fd7ebf216ad9dd2cc66e9a3a1b26a5fa614468554",
})

PATCH = Patch(
    id=PID,
    kind=WRONG_ANSWER_FIXED,
    module="scipy.sparse._coo",
    qualname="_coo_base.__setitem__",
    distribution="scipy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("scipy.sparse.coo_array assignment A[key] = x where an integer-array index names a position more than "
           "once keeps the FIRST value written there (and drops a later 0); numpy, lil, dok and csr keep the LAST. "
           "Inside the guard the enabled call gives numpy's answer and stock's exception type; where stock is "
           "already right the array is identical to stock's. Warnings and the exception are stock's, except when memory runs "
           "out (see the limits). Also fixed: a key with a slice first, exactly one index list and an int not next "
           "to it (4+ axes), where stock stores coordinates outside the array, writes wrong positions or raises "
           "although numpy accepts; the enabled call gives numpy's answer there."),
    limits=("Covered: plain coo_array with a native bool/int/uint/float/complex dtype; a key of integer arrays or "
            "lists (at least one; int8..int64, uint8..uint32), ints (Python ints, numpy integer scalars, 0-d integer "
            "ndarrays) and slices (bounds that fit int64, a step that "
            "fits the array's coordinate dtype), with one Ellipsis or implicit trailing slices, that stock's "
            "_validate_indices reads with numpy's indexed shape; a dense right-hand side (ndarray, list, tuple or "
            "numeric scalar) that broadcasts to the indexed shape and whose conversion to the array's dtype is a "
            "numpy 'safe' cast or sets no floating-point flag and cannot warn and then fail. Sent to stock, so repeated positions "
            "still keep the first value there and stock's own bugs stay: uint64 index arrays, other slices, "
            "float or complex right-hand sides with nan, inf, subnormal or out-of-range values for the array's dtype, casts into "
            "float16 that are not 'safe', complex values inside a list or Python scalar for a real array, right-hand "
            "sides with a length-1 axis, sparse right-hand sides, keys with None or boolean masks, and every call "
            "where an argument, key entry, slice bound or list element is not of an exact plain type (Python number, "
            "list, tuple, slice, numpy number scalar, ndarray; subclasses go to stock). coo_matrix does not support "
            "assignment and is untouched. 'Last' means C order of the broadcast index, as numpy. The layout family "
            "(a slice first, one index list, an int not next to it) is covered with or without repeated positions "
            "and also for right-hand sides with length-1 axes or leading length-1 axes; where stock raised although "
            "numpy accepts, the enabled call returns numpy's result instead of the error. Of that family, stock "
            "still runs, and can store coordinates outside the array, for right-hand sides numpy refuses, sparse "
            "right-hand sides, keys with None or boolean arrays, empty lists or slices, and every case listed "
            "above. In the layout family the stored entries are searched by stock's own code for the caller's key "
            "(an int narrows the search to the entries on its slice, as in stock's call), and the new entries are "
            "built by stock's code on an empty array. If memory runs out inside the replacement, the array is "
            "still as the caller gave it (the replacement binds its result to the array only at its last step) "
            "and the core runs stock on the same arguments: the call then returns stock's result (in the layout "
            "family that can be wrong or hold coordinates outside the array), raises stock's own exception when stock "
            "raises another error (in the layout family stock raises on some calls numpy accepts), or, if stock raises "
            "MemoryError too, "
            "raises the replacement's MemoryError with its own message; a warning given while x was converted then "
            "shows twice. A MemoryError in the guard sends the call to stock. Whether the enabled call can succeed "
            "where stock raises MemoryError has not been tested. Calls that go "
            "to stock also pay the guard's checks; run knownwrong bench for the cost on this machine. Names "
            "bound to the stock method before enable() keep it."),
    cert_test="tests/test_patch_scipy_coo_setitem_duplicates.py",
    verify_quote="For a plain scipy 1.18.1 coo_array, the enabled A[key] = x keeps numpy's last write for repeated integer-array positions. On 4 or more axes with a leading slice, one index list and an int not next to it, it gives numpy's layout. Where stock is right, the array is identical to stock's. The array changes only at the replacement's last step. Calls outside the guard run stock unchanged.",
    verify_source="build record VERIFY2.md, not published (second hostile check of the extended patch, 7 Dec 2026: no fault in behaviour, memory or time with plain inputs; it named one false sentence, which was corrected at the merge with the check's own wording)",
    opt_in=False,
    aliases=(),
    on_fallback=None,
    notes=("The replacement hands a write without repeated positions to stock, so the array's internal layout is "
           "the one stock gives for that write (in the layout family: the remaining entries in their order, then "
           "the new ones as stock's call with the ints written as index arrays orders them). In shadow mode the replacement works on a copy and returns it; "
           "equal() compares it with the array stock changed, and never makes stock's array dense when one of its "
           "coordinates lies outside it (it then says different). Do not make such an array dense yourself."),
    bench=bench_workloads,
    report=_report,
)
