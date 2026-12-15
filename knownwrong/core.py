"""The patch contract.

A Patch is a small record (see the dataclass below). enable() replaces a function only when
  1. the target is installed and its version is one the patch was proven on,
  2. the target is the object it claims to be (IDENTITY, below) and every pinned SHA-256 equals the hash the patch
     was proven against (PINS, below), and
  3. the patch's certificate passes on this machine (a passing one is run once per process and cached in memory;
     a failing one is run again at the next check).
Every replaced call first asks the guard; outside the proven domain the stock function runs untouched.
disable() puts back the exact objects that were there before. disable() with no names means "everything", but only
when the USER calls it: enabled(), enable()'s roll-back and shadow mode undo the patches they installed
themselves, by id (an empty list undoes nothing), so nesting and a refused enable() never switch off other
patches; a patch the user disables and enables again inside such a block is switched off at its exit.

IDENTITY (hardened 7 Dec 2026 after the hostile checks; enforced by the core for every patch, see target_pins()):
  * A target that carries __wrapped__ is refused (functools.wraps makes inspect.getsource read the source of the
    WRAPPED function, so a disguised wrapper would match the source pin). Exceptions, checked exactly: numpy's
    _ArrayFunctionDispatcher (its __wrapped__ must be its own _implementation) and staticmethod/classmethod objects
    (their __wrapped__ must be their own __func__).
  * A Python function must belong to the library it claims: its __globals__ must be the __dict__ of the loaded module
    named by __globals__['__name__'], that module must lie in the same top-level package as Patch.module, its
    __module__ must be that module or one of its parent packages, and __code__.co_filename must be that module's
    file, lying inside the top-level package's directory.

PINS: the core computes the TARGET pins itself and refuses a patch whose recorded pins lack any of them, so no
patch can forget them. Patch.pin_values() adds the patch's own extra pins (helpers, classes, compiled files).
  * plain function / method in a class __dict__: source text (inspect.getsource) AND the code object: co_code,
    co_exceptiontable, co_consts (recursively for nested code; frozensets sorted, floats as float.hex), co_names,
    co_varnames, co_freevars, co_cellvars, arg counts, flags, names, plus __defaults__, __kwdefaults__ and closure
    cell contents. Stable across runs of one Python build; the pin NAME carries sys.implementation.cache_tag
    (e.g. cpython-313), so another Python is refused until it is proven and recorded.
  * staticmethod / classmethod: the descriptor type, plus the two pins above for its __func__.
  * property: the two pins for each of fget, fset, fdel that is set.
  * numpy _ArrayFunctionDispatcher: the exact dispatcher type from numpy's C core, plus the two pins for its
    _implementation. NOT pinned: the relevant-argument extractor inside the C object (Python cannot read it).
  * C function: decided by the object's exact type and by what it is bound to, never by its __module__ (which any
    object can set). Accepted are (a) a builtin_function_or_method whose __self__ is a loaded extension module and
    (b) a Cython function (C-defined, immutable type cython_function_or_method, not a subclass) whose __globals__ is
    the namespace of a loaded extension module. In both cases the module must be registered in sys.modules under
    its own name, its file must be a compiled extension inside the claimed package, and the function's __name__
    (for Cython also the read-only __code__.co_name) must equal the target's name. Pins: the bytes of the extension
    file ("file: ..." pin) and, for Cython functions, their __defaults__ and __kwdefaults__ (both writable).
  * anything else (ufuncs, callable instances, functools.partial objects, builtin methods bound to an instance,
    C functions built into the interpreter): the core cannot tell what would run, so the patch is REFUSED. A patch
    may still add 'file: ...' pins of its own for compiled code its target calls (scipy_olo.py does), but such a
    pin never makes an unidentified target acceptable. Bound methods are always refused (instance state).
  * OUT OF SCOPE: the pins identify the target object, not everything it calls. Code in the same process that
    swaps a helper module the target uses, rewrites sys.modules, or rewrites the __file__ and __spec__ of an
    extension module (Python offers no read-only link from a loaded extension to its file) is not detected. This
    is a guard against honest wrappers and version drift, not a sandbox.
  * A default value or a closure cell that is not a plain constant is pinned by its bytes when it is one of
    numpy's own arrays or scalars whose bytes are its whole value (the dtype with its field names and formats,
    the shape, the contents), by name when it is a module, function, class or a builtin of a module, by name AND
    bound object when it is a builtin method of an object, and otherwise by its pickle. A masked array, another
    array or scalar subclass, a dtype with an object field, a variable-width string dtype or a value that cannot
    be pickled makes the target unpinnable, so the patch is refused (a refusal is the safe side). Not part of a
    pin: dtype metadata, memory order and the writeable flag of an array, and whatever state an object's own
    pickle leaves out.

CALL RULES of the enabled wrapper (in this order):
  1. BIND: the call is bound against the stock signature (inspect.signature(stock), computed once). A call that does
     not bind goes straight to stock with the arguments as given, so stock raises its own TypeError. Guards and
     replacements only ever see calls that bind. (No signature available, e.g. some C functions: no binding step.)
     A call whose keyword names are not plain str objects (a str subclass can carry its own __hash__ and __eq__)
     also goes straight to stock: neither the binding step nor a guard ever runs such code of the caller.
     (Handing any call on to stock matches its keyword names once more than a direct call does; a wrapper cannot
     avoid that. With plain str names nothing of the caller runs there.)
  2. GUARD: a guard answers with a tuple of length 2, (truthy/falsy, reason). Any exception inside the guard, and
     any other kind of result (a bare True, a string, a list, a dict, a longer tuple), means "not in the domain":
     stock runs, and the event is counted (guard_raised) and recorded with the reason.
     Warnings raised as errors by on_fallback (warnings filter 'error') propagate; other on_fallback errors are
     recorded and ignored.
  3. REPLACEMENT: a result is returned as is. If the replacement raises an Exception before producing a result,
     the core runs stock on the same arguments:
       - stock raises the SAME exception type -> the replacement's exception propagates unchanged (the caller sees
         the error type stock gives; counted as replacement_raised_like_stock);
       - stock returns -> stock's result is returned (counted and recorded as replacement_failed);
       - stock raises a different type -> stock's own exception is raised (counted and recorded as
         replacement_failed).
     Hiding is never silent: replacement failures show in active() and events(). BaseException that is not an
     Exception (KeyboardInterrupt, SystemExit) propagates at once. Obligation on patch authors: a replacement must
     not mutate its inputs before it can fail, because stock then runs on the same objects.
  WARNINGS: the wrapper is one more frame between the caller and stock. A warning that stock points at its
  caller (stacklevel) is therefore reported against the line that called stock: a line of this file when the
  wrapper hands the call to stock (of shadow.py in shadow mode), and the patch's own line when its replacement
  calls stock. Its class and text are unchanged. Under Python's default filter (most warnings once per place)
  calls from several of the caller's lines then show it once; a DeprecationWarning, which that filter shows
  only for code run as __main__, is then not shown at all.

A WRAPPER THAT OUTLIVES ITS PATCH CALLS STOCK. A name bound while a patch was on (from x import f; a reference
kept by other code) still points at the wrapper after disable(). Every wrapper therefore asks, on each call, whether
it is still the installed wrapper of an active patch; when it is not, it calls stock and nothing else.
If installing a patch fails half way (an alias module that raises on import), everything already set is undone.

KEPT ON THE WRAPPER (functools.wraps): __name__, __qualname__, __doc__, __module__, __annotations__, __type_params__,
every __dict__ entry of stock, __wrapped__ (= stock, so inspect.signature shows stock's signature); for numpy
dispatchers also _implementation (= stock's, so code that calls f._implementation still gets stock). staticmethod,
classmethod and property targets are wrapped inside a new descriptor of the same type. NOT kept: object identity,
__code__, __defaults__, __kwdefaults__, __globals__, __closure__.

Standard library only: nothing here imports numpy, scipy or the target library until enable() is asked
to touch that target.
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import os
import pkgutil
import sys
import threading
import time
import types
from typing import Any, Callable

SAME_ANSWER_FASTER = "SAME_ANSWER_FASTER"
WRONG_ANSWER_FIXED = "WRONG_ANSWER_FIXED"
PY_TAG = sys.implementation.cache_tag or sys.implementation.name


class PatchRefused(RuntimeError):
    """enable() would not install a patch; the message says why in plain words."""


class GuardShape(TypeError):
    """A guard returned something that is not a (yes/no, reason) pair. Its message names only the type returned."""


class Unpinnable(ValueError):
    """The target cannot be identified/pinned by the core; the message says why."""


@dataclasses.dataclass(frozen=True)
class Patch:
    id: str
    kind: str                       # SAME_ANSWER_FASTER or WRONG_ANSWER_FIXED
    module: str                     # module that defines the target
    qualname: str                   # "func" or "Class.method"
    distribution: str               # name for importlib.metadata.version; "python" = the interpreter and its stdlib
    # {version: {pin_name: sha256}}: the core's target pins (target_pins) plus the patch's own (pin_values)
    pins: dict
    pin_values: Callable[[Any], dict]   # (stock object) -> {pin_name: sha256 of what is installed now}; extra pins
    guard: Callable[..., tuple]         # (*args, **kwargs) -> (True, "") or (False, reason)
    replacement: Callable[..., Any]     # same signature as the stock function
    certificate: Callable[[], "CertResult"]
    equal: Callable[[Any, Any, tuple, dict], bool]  # shadow mode's equality rule (stock_result, new_result, args, kwargs)
    claim: str
    limits: str
    cert_test: str                  # path (relative to the repository folder) of the unittest that runs the certificate
    verify_quote: str = ""          # the hostile check's 'holds' sentence, word for word
    verify_source: str = ""
    opt_in: bool = False            # True: enable_all() leaves it out; enable(id) still works
    aliases: tuple = ()             # other (module, attribute) names bound to the same stock object
    on_fallback: Callable[[str, tuple, dict], None] | None = None
    notes: str = ""
    bench: Callable[[], list] | None = None   # () -> list of workloads, see bench.py
    # bench/tests: the output the patch is defined to equal (default: the stock call itself)
    reference: Callable[..., Any] | None = None       # (stock, *args, **kwargs) -> output
    report: Callable[..., str] | None = None          # (stock_out, new_out, args, kwargs) -> one line for bench


@dataclasses.dataclass
class CertResult:
    ok: bool
    detail: str
    seconds: float = 0.0


# ------------------------------------------------------------------------------------------- hashing
def sha256_text(text: str) -> str:
    """SHA-256 of source text with line ends normalised to LF."""
    return hashlib.sha256(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")).hexdigest()


def sha256_source(obj) -> str:
    return sha256_text(inspect.getsource(obj))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_CODE_FIELDS = ("co_name", "co_qualname", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_flags",
                "co_nlocals", "co_stacksize")


def _enc(o, h, seen, depth=0):
    """Feed a stable, length-prefixed encoding of o into hash h (no memory addresses, no hash-seed order)."""
    if depth > 60:
        raise Unpinnable("constant nesting too deep to pin")

    def put(tag: bytes, payload: bytes = b""):
        h.update(tag + len(payload).to_bytes(8, "little") + payload)

    t = type(o)
    if o is None or o is Ellipsis or t is bool:
        put(b"k", repr(o).encode())
    elif t is int:
        put(b"i", str(o).encode())
    elif t is float:
        put(b"f", o.hex().encode())
    elif t is complex:
        put(b"c", (o.real.hex() + "," + o.imag.hex()).encode())
    elif t is str:
        put(b"s", o.encode("utf-8", "surrogatepass"))
    elif t is bytes:
        put(b"b", o)
    elif isinstance(o, types.CodeType):
        put(b"C(")
        for f in _CODE_FIELDS:
            _enc(getattr(o, f, None), h, seen, depth + 1)
        put(b"code", o.co_code)
        put(b"exct", getattr(o, "co_exceptiontable", b""))
        for f in ("co_consts", "co_names", "co_varnames", "co_freevars", "co_cellvars"):
            _enc(tuple(getattr(o, f)), h, seen, depth + 1)
        put(b")C")
    elif t in (tuple, list):
        put(b"T" if t is tuple else b"L", str(len(o)).encode())
        for x in o:
            _enc(x, h, seen, depth + 1)
    elif t in (frozenset, set):
        parts = []
        for x in o:
            hx = hashlib.sha256()
            _enc(x, hx, seen, depth + 1)
            parts.append(hx.digest())
        put(b"S", b"".join(sorted(parts)))
    elif t is dict:
        parts = []
        for k, v in o.items():
            hk = hashlib.sha256()
            _enc(k, hk, seen, depth + 1)
            _enc(v, hk, seen, depth + 1)
            parts.append(hk.digest())
        put(b"D", b"".join(sorted(parts)))
    elif isinstance(o, types.FunctionType):
        put(b"F", f"{o.__module__}.{o.__qualname__}".encode())
        if id(o) in seen:
            put(b"F-again")
        else:
            seen.add(id(o))
            _enc_function_body(o, h, seen, depth + 1)
    elif isinstance(o, type):
        put(b"Y", f"{o.__module__}.{o.__qualname__}".encode())
    elif isinstance(o, types.ModuleType):
        put(b"M", str(getattr(o, "__name__", "")).encode())
    elif isinstance(o, (types.MethodDescriptorType, types.WrapperDescriptorType)):
        put(b"B", f"{getattr(o, '__module__', '')}.{getattr(o, '__qualname__', '')}".encode())
    elif t is types.BuiltinFunctionType:
        owner = getattr(o, "__self__", None)
        put(b"B", f"{getattr(o, '__module__', '')}.{getattr(o, '__qualname__', '')}".encode())
        if owner is not None and not isinstance(owner, types.ModuleType):
            put(b"B-of")                    # {'a': 1}.get, re.compile(p).match: the object it is bound to counts
            _enc(owner, h, seen, depth + 1)
    else:   # other objects: by content. A plain numpy array or scalar by dtype, shape and bytes; else by pickle.
        tname = f"{t.__module__}.{t.__qualname__}".encode()
        np = sys.modules.get("numpy")
        if np is not None and isinstance(o, (np.ndarray, np.generic)):
            exact = t is np.ndarray or any(t is v for v in np.sctypeDict.values())     # numpy's own types only
            dt = o.dtype
            if not exact or dt.hasobject or dt.kind not in "biufcmMSUV":
                raise Unpinnable(f"a default or closure value of type {t.__module__}.{t.__qualname__} "
                                 f"(dtype {dt}) cannot be pinned: only numpy's own arrays and scalars whose bytes "
                                 f"are their whole value are (no subclass, no object field, no variable-width "
                                 f"string dtype)")
            put(b"A", tname + b"|" + _dtype_text(dt).encode() + b"|" + dt.str.encode() + b"|"
                + repr(o.shape).encode() + b"|" + o.tobytes())
            return
        try:
            import pickle
            put(b"P", tname + b"|" + pickle.dumps(o, protocol=4))
        except Exception as e:
            raise Unpinnable(f"a default or closure value of type {t.__module__}.{t.__qualname__} cannot be "
                             f"pinned ({type(e).__name__})") from None


def _dtype_fields(dt, depth=0) -> str:
    if depth > 50:
        raise Unpinnable("a numpy dtype nested too deep to pin")
    if dt.subdtype is not None:
        base, shape = dt.subdtype
        return "sub" + repr(shape) + "(" + _dtype_fields(base, depth + 1) + ")"
    if dt.names is None:
        return dt.str
    parts = []
    for name in dt.names:
        f = dt.fields[name]                 # (dtype, offset) or (dtype, offset, title)
        parts.append(repr(name) + "@" + str(f[1]) + ("~" + repr(f[2]) if len(f) > 2 else "") + ":"
                     + _dtype_fields(f[0], depth + 1))
    return "fields[" + str(dt.itemsize) + "|" + ",".join(parts) + "]"


def _dtype_text(dt) -> str:
    """What a pin says about a numpy dtype: dtype.descr where numpy defines it. For a structured dtype whose
    fields overlap or are out of order (a view such as a[["b", "a"]], a union) numpy raises ValueError instead;
    the fields are then written out one by one: name, offset, title, the field's own dtype, and the item size."""
    try:
        return repr(dt.descr)
    except ValueError:
        return _dtype_fields(dt)


def _enc_function_body(fn, h, seen, depth=0):
    _enc(fn.__code__, h, seen, depth)
    _enc(fn.__defaults__, h, seen, depth)
    _enc(fn.__kwdefaults__, h, seen, depth)
    cells = []
    for c in fn.__closure__ or ():
        try:
            cells.append(c.cell_contents)
        except ValueError:
            cells.append("<empty cell>")
    _enc(tuple(cells), h, seen, depth)


def sha256_code(fn) -> str:
    """SHA-256 of a Python function's code object (recursively), defaults, kwdefaults and closure cell contents."""
    h = hashlib.sha256()
    _enc_function_body(fn, h, {id(fn)})
    return h.hexdigest()


def pin_function(fn, label: str = "target") -> dict:
    """The two pins of a plain Python function: its source text and its code object. Refuses __wrapped__."""
    if not isinstance(fn, types.FunctionType):
        raise Unpinnable(f"{label} is a {type(fn).__name__}, not a Python function")
    if hasattr(fn, "__wrapped__"):
        raise Unpinnable(f"{label} carries __wrapped__ (made with functools.wraps or similar): inspect.getsource "
                         f"would read the source of the function it wraps, not of the code that runs")
    return {f"{label} source text (inspect.getsource)": sha256_source(fn),
            f"{label} code object, defaults, closure ({PY_TAG})": sha256_code(fn)}


def pin_class(cls, label: str) -> dict:
    """Pins of a class a patch depends on: its source text and the code of every function defined in its body."""
    h = hashlib.sha256()
    for name in sorted(cls.__dict__):
        v = cls.__dict__[name]
        inner = [v]
        if isinstance(v, (staticmethod, classmethod)):
            inner = [v.__func__]
        elif isinstance(v, property):
            inner = [v.fget, v.fset, v.fdel]
        for f in inner:
            if isinstance(f, types.FunctionType):
                h.update(name.encode() + b"\0" + sha256_code(f).encode())
    return {f"{label} source text (inspect.getsource)": sha256_source(cls),
            f"{label} code of its functions ({PY_TAG})": h.hexdigest()}


def pin_file(label: str, path: str) -> dict:
    """A file-bytes pin; names start with 'file:' so the core recognises a patch-named file hash."""
    return {f"file: {label}": sha256_file(path)}


# ------------------------------------------------------------------------------------------- identity
def _norm(p: str) -> str:
    return os.path.normcase(os.path.realpath(p))


def _package_roots(module: str) -> list[str]:
    top = sys.modules.get(module.split(".")[0]) or importlib.import_module(module.split(".")[0])
    roots = [_norm(d) for d in (getattr(top, "__path__", None) or [])]
    if not roots and getattr(top, "__file__", None):
        roots = [_norm(top.__file__)]
    return roots


def _inside(path: str, roots: list[str]) -> bool:
    p = _norm(path)
    return any(p == r or p.startswith(r.rstrip(os.sep) + os.sep) for r in roots)


def _check_belongs(fn, module: str, label: str) -> str:
    """The function is really defined by a loaded module of the claimed library (see IDENTITY in the docstring)."""
    g = fn.__globals__
    defname = g.get("__name__")
    defmod = sys.modules.get(defname) if isinstance(defname, str) else None
    if defmod is None or getattr(defmod, "__dict__", None) is not g:
        raise Unpinnable(f"{label}'s globals are not the namespace of a loaded module (defined as {defname!r})")
    if defname.split(".")[0] != module.split(".")[0]:
        raise Unpinnable(f"{label} is defined in {defname}, outside the claimed library {module.split('.')[0]}")
    m = fn.__module__
    if not isinstance(m, str) or not (defname == m or defname.startswith(m + ".")):
        raise Unpinnable(f"{label} says __module__={m!r} but is defined in {defname}")
    mf = getattr(defmod, "__file__", None)
    cf = fn.__code__.co_filename
    if not mf or _norm(cf) != _norm(mf):
        raise Unpinnable(f"{label}'s code comes from {cf!r}, not from the file of {defname} ({mf!r})")
    if not _inside(mf, _package_roots(module)):
        raise Unpinnable(f"{label}'s file {mf!r} lies outside the directory of package {module.split('.')[0]}")
    return defname


def _numpy_dispatcher_type():
    for name in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        m = sys.modules.get(name)
        t = getattr(m, "_ArrayFunctionDispatcher", None)
        if t is not None:
            return t
    return None


_TPFLAGS_IMMUTABLE = 1 << 8     # Py_TPFLAGS_IMMUTABLETYPE: only C code sets it; a class written in Python never has it
_TYPE_NAME = type.__dict__["__name__"].__get__
_TYPE_MRO = type.__dict__["__mro__"].__get__
_TYPE_FLAGS = type.__dict__["__flags__"].__get__


def _extension_file(mod):
    """The compiled file of mod when mod is a loaded extension module registered under its own name, else None."""
    if type(mod) is not types.ModuleType:
        return None
    name = mod.__dict__.get("__name__")
    if not isinstance(name, str) or sys.modules.get(name) is not mod:
        return None
    f = mod.__dict__.get("__file__")
    origin = getattr(mod.__dict__.get("__spec__"), "origin", None)
    if not isinstance(f, str) or origin != f or not f.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
        return None
    return f


def _c_function_home(obj):
    """(extension module, its file, "builtin" or "cython") for a genuine C function, else None.
    Decided by the exact type and by what the function is bound to; __module__ is never read (any object can set
    it, builtins included). functools.partial objects, instances of classes with __call__, subclasses and builtin
    methods bound to an instance (such as {}.get) all give None."""
    t = type(obj)
    if t is types.BuiltinFunctionType:
        mod = getattr(obj, "__self__", None)
        f = _extension_file(mod)
        return (mod, f, "builtin") if f else None
    # read name, MRO and flags through type's OWN descriptors: a metaclass property cannot stand in for them
    try:
        tname, tmro, tflags = _TYPE_NAME(t), _TYPE_MRO(t), _TYPE_FLAGS(t)
    except Exception:
        return None
    if tname == "cython_function_or_method" and tmro == (t, object) and tflags & _TPFLAGS_IMMUTABLE:
        g = getattr(obj, "__globals__", None)
        name = g.get("__name__") if type(g) is dict else None
        mod = sys.modules.get(name) if isinstance(name, str) else None
        if mod is None or getattr(mod, "__dict__", None) is not g:
            return None
        f = _extension_file(mod)
        return (mod, f, "cython") if f else None
    return None


def target_kind(stock) -> tuple[str, Any]:
    """(kind, the callable the wrapper calls) for a raw target object as found in its owner's __dict__."""
    if isinstance(stock, staticmethod):
        return "staticmethod", stock.__func__
    if isinstance(stock, classmethod):
        return "classmethod", stock.__func__
    if isinstance(stock, property):
        return "property", stock.fget
    if isinstance(stock, types.FunctionType):
        return "function", stock
    dt = _numpy_dispatcher_type()
    if dt is not None and type(stock) is dt:
        return "numpy dispatcher", stock
    if isinstance(stock, types.MethodType):
        return "bound method", stock
    if _c_function_home(stock) is not None:
        return "C function", stock
    return "opaque", stock


def target_pins(stock, module: str, name: str | None = None) -> tuple[str, dict]:
    """(kind, {pin_name: sha256}) that the core itself requires for a target; raises Unpinnable.
    name: the attribute name the target is installed under (last part of Patch.qualname); a C function must carry it."""
    kind, fn = target_kind(stock)
    if kind == "function" and hasattr(stock, "__wrapped__"):
        pin_function(stock)                 # raises Unpinnable with the __wrapped__ reason, before any other check
    if kind in ("staticmethod", "classmethod"):
        w = getattr(stock, "__wrapped__", fn)
        if w is not fn:
            raise Unpinnable(f"the {kind}'s __wrapped__ is not its own __func__")
        if not isinstance(fn, types.FunctionType):
            raise Unpinnable(f"the {kind} wraps a {type(fn).__name__}, not a Python function")
        _check_belongs(fn, module, f"target {kind} __func__")
        return kind, pin_function(fn, f"target {kind} __func__")
    if kind == "property":
        out = {}
        for part in ("fget", "fset", "fdel"):
            f = getattr(stock, part)
            if f is not None:
                _check_belongs(f, module, f"target property {part}")
                out.update(pin_function(f, f"target property {part}"))
        if stock.fget is None:
            raise Unpinnable("property without a getter")
        return kind, out
    if kind == "function":
        _check_belongs(stock, module, "target function")
        return kind, pin_function(stock, "target function")
    if kind == "numpy dispatcher":
        impl = stock._implementation
        w = stock.__dict__.get("__wrapped__", impl)
        if w is not impl:
            raise Unpinnable("numpy dispatcher whose __wrapped__ is not its own _implementation")
        _check_belongs(impl, module, "target numpy dispatcher _implementation")
        return kind, pin_function(impl, "target numpy dispatcher _implementation")
    if kind == "bound method":
        raise Unpinnable("a bound method's instance state cannot be pinned; target the class's function instead")
    if hasattr(stock, "__wrapped__"):
        raise Unpinnable(f"{type(stock).__name__} target carries __wrapped__; what really runs cannot be identified")
    if kind == "C function":
        mod, f, flavour = _c_function_home(stock)
        if mod.__name__.split(".")[0] != module.split(".")[0] or not _inside(f, _package_roots(module)):
            raise Unpinnable(f"C function from {mod.__name__} ({f}) is outside the claimed library")
        if name is not None:
            if getattr(stock, "__name__", None) != name:
                raise Unpinnable(f"the C function in the slot is named {getattr(stock, '__name__', None)!r}, "
                                 f"not {name!r}: another function of the extension sits under the target's name")
            if flavour == "cython":
                co_name = getattr(getattr(stock, "__code__", None), "co_name", None)
                if co_name != name:     # __name__ is writable on Cython functions; the code object's name is not
                    raise Unpinnable(f"the Cython function in the slot was compiled as {co_name!r}, not {name!r}")
        out = pin_file(f"compiled module {os.path.basename(f)} that defines the target (bytes)", f)
        if flavour == "cython":
            h = hashlib.sha256()
            _enc((getattr(stock, "__defaults__", None), getattr(stock, "__kwdefaults__", None)), h, set())
            out[f"target Cython function defaults and kwdefaults ({PY_TAG})"] = h.hexdigest()
        return kind, out
    return "opaque", {}     # never accepted: check() refuses a target the core cannot identify


# ------------------------------------------------------------------------------------------- registry
_REGISTRY: dict[str, Patch] = {}


def register(p: Patch) -> Patch:
    _REGISTRY[p.id] = p
    return p


def patches() -> dict[str, Patch]:
    """All known patches: every module in knownwrong/patches/ that defines PATCH (one file per patch)."""
    pkg = importlib.import_module(__package__ + ".patches")
    for m in pkgutil.iter_modules(pkg.__path__):
        if m.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{pkg.__name__}.{m.name}")
        p = getattr(mod, "PATCH", None)
        if p is not None:
            register(p)
    return dict(_REGISTRY)


def get(pid: str) -> Patch:
    ps = patches()
    if pid not in ps:
        raise KeyError(f"unknown patch id {pid!r}; known: {sorted(ps)}")
    return ps[pid]


# ------------------------------------------------------------------------------------------- resolve
def _resolve(module: str, qualname: str):
    mod = importlib.import_module(module)
    parts = qualname.split(".")
    owner = mod
    for p in parts[:-1]:
        owner = getattr(owner, p)
    return mod, owner, parts[-1]


def _lookup(owner, name):
    """The raw object behind owner.name: for classes the descriptor itself (staticmethod, property...), via MRO."""
    if isinstance(owner, type):
        return inspect.getattr_static(owner, name)
    return getattr(owner, name)


def distribution_version(name: str) -> str:
    """The version a patch's pins are recorded under. "python" stands for the interpreter and its standard library,
    which carry no distribution metadata: their version is platform.python_version()."""
    if name == "python":
        import platform
        return platform.python_version()
    return importlib.metadata.version(name)


def _installed(p: Patch) -> tuple[bool, str]:
    try:
        ver = distribution_version(p.distribution)
    except importlib.metadata.PackageNotFoundError:
        return False, f"{p.distribution} is not installed"
    except Exception as e:             # metadata that cannot be read (a broken install)
        return False, f"the version of {p.distribution} could not be read ({type(e).__name__}: {str(e)[:120]})"
    top = p.module.split(".")[0]
    try:
        spec = importlib.util.find_spec(top)
    except Exception as e:             # an import finder that raises (a broken install, a meta-path hook)
        return False, f"module {top} could not be looked up ({type(e).__name__}: {str(e)[:120]})"
    if spec is None:
        return False, f"module {top} is not importable"
    return True, ver


@dataclasses.dataclass
class _Active:
    patch: Patch
    owner: Any
    name: str
    stock: Any                 # the object found in owner.__dict__ (exactly what goes back)
    had_own: bool              # owner had the attribute in its own __dict__
    wrapper: Any               # what sits in the slot (for descriptors: the new descriptor)
    inner: Any                 # the wrapper function itself (what a caller may still hold after disable)
    alias_restore: list        # [(module_obj, attr, old_value)]
    stats: dict


_ACTIVE: dict[str, _Active] = {}
_BENCH: dict = {}       # bench's own no-op wrapper: live for its wrapper, never among the active patches
_CERT_CACHE: dict[tuple, CertResult] = {}
COUNTERS = ("replaced", "fallback", "guard_raised", "unbound", "replacement_failed", "replacement_raised_like_stock")
_EVENTS: dict[str, collections.deque] = {}


def _event(pid: str, kind: str, detail: str) -> None:
    _EVENTS.setdefault(pid, collections.deque(maxlen=200)).append(
        {"patch": pid, "time": time.time(), "event": kind, "detail": detail[:400]})


def events(pid: str | None = None) -> list[dict]:
    """Recorded guard errors and replacement failures: at most 200 per patch, newest last within each patch;
    without a patch id the patches follow one another in the order of their first event. An exception is
    recorded by its class name, never by its message: a message can quote an input value. The list is a copy:
    safe to ask for while other threads call patched functions."""
    for _ in range(50):                      # other threads may record meanwhile: copy, and copy again if one did
        try:
            if pid is not None:
                return list(_EVENTS.get(pid, ()))
            return [e for d in list(_EVENTS.values()) for e in list(d)]
        except RuntimeError:
            continue
    return []


def record_pins(pid_or_patch) -> dict:
    """What a patch's pins for the INSTALLED version are under the current rule: target pins + its own pins.
    For recording a proven build in a patch file; check() is what compares."""
    p = pid_or_patch if isinstance(pid_or_patch, Patch) else get(pid_or_patch)
    _, owner, name = _resolve(p.module, p.qualname)
    stock = _lookup(owner, name)
    kind, core_pins = target_pins(stock, p.module, name)
    if kind == "opaque":
        raise Unpinnable(f"a {type(stock).__name__} target cannot be identified by the core")
    return {**core_pins, **p.pin_values(stock)}


def check(pid_or_patch, run_certificate: bool = True) -> tuple[bool, str, dict]:
    """Would enable() accept this patch here? Returns (ok, plain message, facts)."""
    p = pid_or_patch if isinstance(pid_or_patch, Patch) else get(pid_or_patch)
    facts: dict = {"patch": p.id}
    ok, ver = _installed(p)
    if not ok:
        why = "not installed" if ver.endswith(("is not installed", "is not importable")) else "not usable"
        return False, f"refused {p.id}: target {why} ({ver})", facts
    facts["version"] = ver
    if ver not in p.pins:
        return False, (f"refused {p.id}: {p.distribution} {ver} is not a version this patch was proven on "
                       f"(proven: {', '.join(sorted(p.pins))})"), facts
    try:
        mod, owner, name = _resolve(p.module, p.qualname)
        stock = _lookup(owner, name)
    except (ImportError, AttributeError) as e:
        return False, f"refused {p.id}: target {p.module}.{p.qualname} not found ({e})", facts
    except Exception as e:                   # a library whose import fails in another way (a broken extension)
        return False, (f"refused {p.id}: target {p.module}.{p.qualname} could not be imported "
                       f"({type(e).__name__}: {str(e)[:120]})"), facts
    if getattr(stock, "__forge_layer__", None) or getattr(target_kind(stock)[1], "__forge_layer__", None):
        return False, f"refused {p.id}: target is already replaced by knownwrong", facts
    try:
        kind, core_now = target_pins(stock, p.module, name)
    except Unpinnable as e:
        return False, f"refused {p.id}: the target cannot be identified/pinned: {e}", facts
    except (OSError, TypeError) as e:
        return False, f"refused {p.id}: cannot read the installed source to hash it ({e})", facts
    facts["target_kind"] = kind
    if kind == "opaque":
        return False, (f"refused {p.id}: the target cannot be identified: a {type(stock).__name__} is neither a Python "
                       f"function of the library nor a C function bound to one of its extension modules, so the "
                       f"core cannot tell what would run"), facts
    facts["target_object"] = stock          # enable() installs only if this very object is still there
    try:
        own = p.pin_values(stock)
    except Exception as e:
        return False, f"refused {p.id}: cannot compute the patch's own pins ({type(e).__name__}: {e})", facts
    now = {**core_now, **own}
    want = p.pins[ver]
    facts["pins_installed"] = now
    missing = [k for k in core_now if k not in want]
    if missing:
        return False, (f"refused {p.id}: the recorded pins for {ver} do not cover the target under the core's pin "
                       f"rule (missing: {'; '.join(missing)}); it was proven on another Python build or pinned "
                       f"under the old rule - recompute with core.record_pins()"), facts
    for k, h in want.items():
        if now.get(k) != h:
            return False, (f"refused {p.id}: the installed {k} does not match the code this patch was proven "
                           f"against (sha256 {str(now.get(k))[:12]}... vs proven {h[:12]}...); it was changed "
                           f"or is a different build"), facts
    if run_certificate:
        key = (p.id, tuple(sorted(now.items())))
        cr = _CERT_CACHE.get(key)
        if cr is None:
            t = time.perf_counter()
            try:
                cr = p.certificate()
            except Exception as e:  # a crashing certificate is a failing certificate
                cr = CertResult(False, f"certificate raised {type(e).__name__}: {e}")
            cr.seconds = time.perf_counter() - t
            if cr.ok:
                _CERT_CACHE[key] = cr
        facts["certificate"] = cr
        if not cr.ok:
            return False, f"refused {p.id}: certificate failed on this machine: {cr.detail}", facts
    return True, f"{p.id}: ok ({p.distribution} {ver}, hashes match" + (", certificate passed)" if run_certificate else ")"), facts


# ------------------------------------------------------------------------------------------- wrapper
def _binder(fn):
    """A function (args, kwargs) -> True when the call binds to fn's signature, or None when fn has no signature.
    Calls without keywords are decided by counting positional arguments (exactly what bind() would say); the rest
    go through inspect.Signature.bind."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    P = inspect.Parameter
    pos = [q for q in sig.parameters.values() if q.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)]
    lo = sum(q.default is P.empty for q in pos)
    hi = float("inf") if any(q.kind is P.VAR_POSITIONAL for q in sig.parameters.values()) else len(pos)
    kw_required = any(q.kind is P.KEYWORD_ONLY and q.default is P.empty for q in sig.parameters.values())
    full = sig.bind

    def binds(args, kwargs):
        if not kwargs and not kw_required:
            return lo <= len(args) <= hi
        try:
            full(*args, **kwargs)
            return True
        except TypeError:
            return False
    return binds


def _make_wrapper(p: Patch, stock, stats: dict):
    """The enabled wrapper around the callable `stock` (see CALL RULES in the module docstring)."""
    for k in COUNTERS:
        stats.setdefault(k, 0)
    guard, repl, fb, pid = p.guard, p.replacement, p.on_fallback, p.id
    bind = _binder(stock)

    def to_stock(why, args, kwargs):
        stats["fallback"] += 1
        if fb is not None:
            try:
                fb(why, args, kwargs)
            except Warning:
                raise                       # the user's warnings filter turned it into an error: honour it
            except Exception as e:
                _event(pid, "on_fallback_raised", type(e).__name__)
        return stock(*args, **kwargs)       # outside the except block: no chained context

    def after_replacement_error(rerr, args, kwargs):
        try:
            s_out = stock(*args, **kwargs)
        except Exception as e:
            serr = e
        else:
            stats["replacement_failed"] += 1
            _event(pid, "replacement_failed", f"replacement raised {type(rerr).__name__}; stock returned "
                                              f"a result, which was returned")
            return s_out
        if type(serr) is type(rerr):
            stats["replacement_raised_like_stock"] += 1
            raise rerr
        stats["replacement_failed"] += 1
        _event(pid, "replacement_failed", f"replacement raised {type(rerr).__name__}; stock raised "
                                          f"{type(serr).__name__}, which was raised")
        raise serr

    # Every call into stock below happens OUTSIDE an except block, so stock's own exception is raised without a
    # chained __context__ from the binding step, the guard or the replacement.
    @functools.wraps(stock)
    def forge_wrapper(*args, **kwargs):
        a = _ACTIVE.get(pid) or _BENCH.get(pid)
        if a is None or a.inner is not forge_wrapper:
            return stock(*args, **kwargs)            # this wrapper outlived its patch: stock, and nothing else
        if kwargs and not all(type(k) is str for k in kwargs):
            stats["unbound"] += 1                    # a keyword name of a str subclass: binding or guarding the call
            stats["fallback"] += 1                   # would run the caller's own __hash__ / __eq__; stock decides
            return stock(*args, **kwargs)
        if bind is not None and not bind(args, kwargs):
            stats["unbound"] += 1
            stats["fallback"] += 1
            return stock(*args, **kwargs)            # stock raises its own error
        try:
            res = guard(*args, **kwargs)
            if not (isinstance(res, tuple) and len(res) == 2):
                raise GuardShape(f"the guard returned a {type(res).__name__}, not a (yes/no, reason) tuple")
            ok, why = bool(res[0]), res[1]
        except Exception as e:                       # the class name only: a message can quote an argument
            stats["guard_raised"] += 1
            ok, why = False, (f"guard raised TypeError: {e}" if type(e) is GuardShape
                              else f"guard raised {type(e).__name__}")
            _event(pid, "guard_raised", why)
        if not ok:
            return to_stock(why, args, kwargs)
        try:
            out = repl(*args, **kwargs)
        except Exception as e:
            rerr = e
        else:
            stats["replaced"] += 1
            return out
        return after_replacement_error(rerr, args, kwargs)

    return finish_wrapper(forge_wrapper, stock, p.id)


def finish_wrapper(w, stock, tag: str):
    """What every wrapper carries (the enabled one and the shadow one): numpy's _implementation when stock is a
    dispatcher, the patch tag, and stock itself."""
    impl = getattr(stock, "_implementation", None)
    if impl is not None and target_kind(stock)[0] == "numpy dispatcher":
        w._implementation = impl
    w.__forge_layer__ = tag
    w.__forge_stock__ = stock
    return w


def _rewrap(kind: str, stock, w):
    if kind == "staticmethod":
        return staticmethod(w)
    if kind == "classmethod":
        return classmethod(w)
    if kind == "property":
        return property(w, stock.fset, stock.fdel, stock.__doc__)
    return w


def install_wrapper(p: Patch, make, expect=None):
    """Low-level: replace the target with make(callable, stats), with no checks. Used by shadow mode after check().
    staticmethod/classmethod/property targets: make() wraps __func__/fget; the result is put back in the same kind of
    descriptor. expect: the object check() looked at; a different object now means refusal."""
    mod, owner, name = _resolve(p.module, p.qualname)
    had_own = name in getattr(owner, "__dict__", {})
    stock = _lookup(owner, name)
    if expect is not None and stock is not expect:
        raise PatchRefused(f"refused {p.id}: the target changed between check and install")
    kind, fn = target_kind(stock)
    stats = {k: 0 for k in COUNTERS}
    inner = make(fn, stats)
    w = _rewrap(kind, stock, inner)
    alias_restore = []
    try:
        for (am, an) in p.aliases:
            try:
                amod = importlib.import_module(am)
            except ImportError:
                continue
            if getattr(amod, an, None) is stock:
                alias_restore.append((amod, an, stock))
                setattr(amod, an, w)
        setattr(owner, name, w)
    except BaseException:                    # an alias module that raises on import, a slot that cannot be set
        for (amod, an, old) in alias_restore:
            setattr(amod, an, old)
        raise
    _ACTIVE[p.id] = _Active(p, owner, name, stock, had_own, w, inner, alias_restore, stats)
    return w


def enable(*pids: str, certify: bool = True) -> list[str]:
    """Enable the named patches (all non-opt-in patches when none are named). Raises PatchRefused with a plain
    message for the first patch that is refused; patches enabled before it in this call are rolled back. A patch
    that is already enabled is left as it is; one that is being shadowed is refused."""
    ps = patches()
    ids = list(pids) or [k for k, p in sorted(ps.items()) if not p.opt_in]
    done = []
    try:
        for pid in ids:
            a = _ACTIVE.get(pid)
            if a is not None:
                if str(getattr(a.inner, "__forge_layer__", "")).endswith(":shadow"):
                    raise PatchRefused(f"refused {pid}: it is being shadowed (calls return stock's answer); "
                                       "leave the shadow block or disable it first")
                continue                     # already enabled: left as it is
            p = get(pid)
            ok, msg, facts = check(p, run_certificate=certify)
            if not ok:
                raise PatchRefused(msg)
            install_wrapper(p, lambda stock, stats, p=p: _make_wrapper(p, stock, stats),
                            expect=facts["target_object"])
            done.append(pid)
    except BaseException:
        _disable(done)                      # only what THIS call installed; an empty list undoes nothing
        raise
    return done


def disable(*pids: str) -> list[str]:
    """Restore the exact original objects (all active patches when none are named)."""
    return _disable(list(pids) or list(_ACTIVE))


def _disable(ids) -> list[str]:
    """Restore exactly the named patches; an empty list restores nothing (used by enabled(), roll-back, shadow)."""
    out = []
    for pid in reversed(ids):
        a = _ACTIVE.get(pid)
        if a is None:
            continue
        try:                                 # every alias is put back even when the owner's slot cannot be set
            if a.had_own:
                setattr(a.owner, a.name, a.stock)
            else:
                delattr(a.owner, a.name)
        finally:
            for (amod, an, old) in a.alias_restore:
                try:
                    setattr(amod, an, old)
                except Exception as e:
                    _event(pid, "restore_failed", f"alias {getattr(amod, '__name__', amod)}.{an}: {type(e).__name__}")
        _ACTIVE.pop(pid, None)               # dropped only when the slot is restored: a failed disable can be retried
        out.append(pid)
    return out


def active() -> dict[str, dict]:
    """{patch id: {"replaced": n, "fallback": n, plus every other counter that is not zero (those of COUNTERS,
    and shadow_error in shadow mode)}}.
    fallback counts every call that ran stock instead (guard said no, guard raised, call did not bind). The
    result is a copy: safe to ask for while other threads enable, disable or call patches."""
    for _ in range(50):                      # other threads may enable, disable or count meanwhile: a snapshot
        try:
            return {k: {c: n for c, n in dict(v.stats).items() if c in ("replaced", "fallback") or n}
                    for k, v in list(_ACTIVE.items())}
        except RuntimeError:
            continue
    return {}


def stats(pid: str) -> dict:
    """All counters of an active patch (see COUNTERS)."""
    return dict(_ACTIVE[pid].stats)


def exact_type(x, *types) -> bool:
    """type(x) is one of `types`, tested by identity. For guards: unlike isinstance(), `type(x) in a_set` or ==,
    this runs no code of the caller (no metaclass __hash__, __eq__ or __instancecheck__, no __class__ property)."""
    t = type(x)
    for u in types:
        if t is u:
            return True
    return False


def all_exact(items, *types) -> bool:
    """`items` is a plain list or tuple and every item has exactly one of `types` (see exact_type). Anything
    else gives False without being iterated: walking another kind of container would run the caller's code."""
    if type(items) is not list and type(items) is not tuple:
        return False
    for x in items:
        t = type(x)
        for u in types:
            if t is u:
                break
        else:
            return False
    return True


_SHADOW = threading.local()       # .depth > 0 while shadow mode runs a replacement in this thread


def in_shadow() -> bool:
    """True while shadow mode is running a replacement (or the patch's equality rule on its result) in this
    thread. Stock has then ALREADY run on the same arguments: a replacement of a function that changes its arguments in place must work on a copy instead."""
    return getattr(_SHADOW, "depth", 0) > 0


def stock_callable(pid: str):
    """The stock callable captured when the patch was installed (what its wrapper falls back to), or None when the
    patch is not active. For replacements that hand part of their work to stock: never look the target up by name
    at call time, because another wrapper put on top later (a mock spy, a tracer) would call back into this one."""
    a = _ACTIVE.get(pid)
    return None if a is None else target_kind(a.stock)[1]


@contextlib.contextmanager
def enabled(*pids: str, certify: bool = True):
    """with enabled("scipy-olo"): ...  -- patches are restored on exit, also on error."""
    done = enable(*pids, certify=certify)   # only the patches this call switched on (already-active ones are not in it)
    try:
        yield done
    finally:
        _disable(done)


def layer_root() -> str:
    """The directory that holds the knownwrong/ package folder; in a clone of the repository also tests/."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
