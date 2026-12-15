"""Patch: sympy.utilities.iterables.partitions(n, m, k) yields one empty dict {} when m*k < n.

Kind WRONG_ANSWER_FIXED. No partition of n into at most m parts, each at most k, exists when m*k < n, but stock
partitions(3, m=1, k=2) yields [{}] (and [(0, {})] with size=True); {} sums to 0, not to n.

The cause (sympy 1.14.0, iterables.py, the first statement of partitions): the early-return branch
`if (n <= 0 or m is not None and m < 1 or k is not None and k < 1 or m and k and m*k < n)` lumps the
"no partition exists" bound m*k < n together with the degenerate inputs and yields {} for all of them.
Its comment justifies {} with the counting convention nT(0) == 1, which only fits n == 0.

The replacement yields nothing in exactly that case (plain ints n, m, k with m, k >= 1 and m*k < n) and otherwise
returns the generator of the stock function the core captured at install, so every other guarded call gets stock's
own objects in stock's order. The guard lets through only the proven domain (plain int n >= 0, m and k None or plain
int >= 1, bool size, keyword names of exact type str). sympy's own test_partitions asserts
list(partitions(6, 2, 2, size=i)) == ans[i] for i = 0, 1, with ans[i] the {} answer; those calls (int size) go to
stock, but the same call with a bool size yields nothing when enabled, so the patch is opt-in.
"""
from __future__ import annotations

from .. import core as _core
from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, sha256_source

PATCH_ID = "sympy-partitions-bound"
_NAMES = ("n", "m", "k", "size")
SHADOW_PREFIX = 100_000          # shadow/bench equality compares at most this many yielded items


def pin_values(stock) -> dict:
    return {"python function partitions (inspect.getsource)": sha256_source(stock)}


# proven on sympy 1.14.0 (pure Python; CPython 3.13). The replacement delegates to this very function outside the
# m*k < n case, so its whole source is pinned.
PINS = {
    "1.14.0": {
        "python function partitions (inspect.getsource)":
            "cc264cbd077096682574dc2a8597c8d65ee2a10f33167b78beb5f77f3807b4f3",
    }
}


def _stock():
    """The stock partitions function (never a forge wrapper).
    While the patch is active: core.stock_callable(PATCH_ID), the callable the core captured at install; the target
    is then never looked up by name, so a spy or tracer put on top of the enabled wrapper is not called back.
    Only when the patch is not active (a direct call of replacement(), or the certificate capturing stock before it
    switches the patch on) is the installed function read from the module."""
    f = _core.stock_callable(PATCH_ID)
    if f is not None:
        return f
    from sympy.utilities import iterables
    f = iterables.partitions
    while getattr(f, "__forge_stock__", None) is not None:
        f = f.__forge_stock__
    return f


def guard(*args, **kwargs):
    """Proven domain: plain int n >= 0, m and k None or plain int >= 1, bool size, keyword names of exact type str,
    a valid signature. Types are tested by identity (core.exact_type) before any comparison, and a keyword name that
    is not exactly str sends the call to stock before the guard looks the name up. The core already sends a call
    that does not bind to stock's signature straight to stock; the guard's own signature checks keep a direct call
    of guard() right too. Never raises: any exception inside returns (False, "guard error: ...").
    One function on purpose: its deepest call (core.exact_type) is no deeper on the stack than the core's own
    fallback to stock, so where the guard runs out of stack the fallback does too (RecursionError to the caller),
    and a bound case never gets stock's {}."""
    try:
        exact = _core.exact_type
        na = len(args)
        if na > 4:
            return False, "more than 4 positional arguments (stock raises its own TypeError)"
        if kwargs:
            for key in kwargs:                 # before any `in`, hashing or lookup of a name
                if not exact(key, str):
                    return False, "a keyword name is not a plain str"
            bound = dict(zip(_NAMES, args))
            for key, v in kwargs.items():
                if key not in _NAMES or key in bound:
                    return False, "unknown or repeated keyword argument (stock raises its own TypeError)"
                bound[key] = v
            if "n" not in bound:
                return False, "n missing (stock raises its own TypeError)"
            n, m, k, size = bound["n"], bound.get("m"), bound.get("k"), bound.get("size", False)
        else:
            if na == 0:
                return False, "n missing (stock raises its own TypeError)"
            n = args[0]
            m = args[1] if na > 1 else None
            k = args[2] if na > 2 else None
            size = args[3] if na > 3 else False
        if not exact(n, int):
            return False, "n is not a plain int (sympy Integer, numpy int, bool, float, subclasses go to stock)"
        if n < 0:
            return False, "n < 0 is outside the proven domain (stock's {} sentinel kept)"
        if m is not None:
            if not exact(m, int):
                return False, "m is neither None nor a plain int"
            if m < 1:
                return False, "m < 1 is outside the proven domain (stock's {} sentinel kept)"
        if k is not None:
            if not exact(k, int):
                return False, "k is neither None nor a plain int"
            if k < 1:
                return False, "k < 1 is outside the proven domain (stock's {} sentinel kept)"
        if not exact(size, bool):
            return False, "size is not a bool"
        return True, ""
    except Exception as e:  # noqa: BLE001 - a guard must never raise
        return False, f"guard error: {type(e).__name__}: {e}"


def _bound_case(n, m, k) -> bool:
    """True exactly where stock yields {} although n >= 1 and no partition exists (valid m, k >= 1)."""
    return m is not None and k is not None and m >= 1 and k >= 1 and m * k < n


def _no_partitions():
    return
    yield  # pragma: no cover  (makes this a generator function)


# the generator object carries the same __name__/__qualname__ as stock's generator
_no_partitions.__name__ = "partitions"
_no_partitions.__qualname__ = "partitions"


def replacement(n, m=None, k=None, size=False):
    """Nothing in the bound case; otherwise the stock generator itself. Never changes its arguments."""
    if _bound_case(n, m, k):
        return _no_partitions()
    return _stock()(n, m, k, size)


# ------------------------------------------------------------------------------------------- oracle
def oracle(n, m=None, k=None):
    """Exact brute force: every multiset of positive integers summing to n with at most m parts (None: no limit),
    each at most k (None: no limit), as dicts {part: multiplicity}; n == 0 gives the one empty partition.
    Independent of sympy. Defined for n >= 0, m None or >= 1, k None or >= 1."""
    mm = n if m is None else m
    kk = n if k is None else k
    out = []

    def rec(rest, parts_left, largest, acc):
        if rest == 0:
            d = {}
            for p in acc:
                d[p] = d.get(p, 0) + 1
            out.append(d)
            return
        if parts_left == 0:
            return
        for p in range(min(rest, largest), 0, -1):
            acc.append(p)
            rec(rest - p, parts_left - 1, p, acc)
            acc.pop()

    rec(n, mm, kk, [])
    return out


def _canon(dicts):
    return sorted(tuple(sorted(d.items())) for d in dicts)


def _materialize(gen, limit=None):
    """List of the yielded items, or ('raised', type name, message) if the generator raises."""
    import itertools
    try:
        return list(gen if limit is None else itertools.islice(gen, limit))
    except Exception as e:
        return ("raised", type(e).__name__, str(e))


def _outcome(f, args, kwargs, limit=None):
    """('ok', items or the iteration error) or ('raise', type name, message) for the call f(*args, **kwargs)."""
    try:
        g = f(*args, **kwargs)
    except Exception as e:
        return ("raise", type(e).__name__, str(e))
    return ("ok", _materialize(g, limit))


def _same_items(a, b) -> bool:
    """Same values, same order, same exact types (dict items, or (int, dict) tuples with size=True)."""
    if isinstance(a, tuple) or isinstance(b, tuple):
        return a == b
    if a != b or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if type(x) is not type(y):
            return False
        if type(x) is tuple and (type(x[0]) is not type(y[0]) or type(x[1]) is not type(y[1])):
            return False
    return True


def _fresh(items) -> bool:
    """Every yielded dict is its own object (stock yields ms.copy() each time)."""
    ds = [it[1] if type(it) is tuple else it for it in items]
    return len({id(d) for d in ds}) == len(ds)


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule. The stock generator is handed back to the caller, so it must not be consumed here: a fresh stock
    call on the same arguments is compared with the replacement's items (first SHADOW_PREFIX items)."""
    fresh = _materialize(_stock()(*args, **kwargs), SHADOW_PREFIX)
    mine = _materialize(new_out, SHADOW_PREFIX) if not isinstance(new_out, list) else new_out
    return _same_items(fresh, mine)


def _depth_probe(f, args, kwargs, pid):
    """Call f(*args, **kwargs) once at every stack depth from the recursion limit back up to here.
    Returns [(status, generator or None, change of the core's counters for pid)] with status 'ok' or 'raised'
    (RecursionError at call time). The generators are iterated later by the caller, at a shallow depth."""
    out = []

    def dive():
        try:
            dive()
        except RecursionError:
            pass
        before = _core.stats(pid)
        try:
            g = f(*args, **kwargs)
            status = "ok"
        except RecursionError:
            g, status = None, "raised"
        after = _core.stats(pid)
        out.append((status, g, {c: after[c] - before[c] for c in after if after[c] != before[c]}))
    dive()
    return out


MINIMAL_EXAMPLE = dict(n=3, m=1, k=2, stock=[{}], stock_size=[(0, {})])

# degenerate ints: outside the proof, so they go to stock and keep its {} sentinel
BROKE_TO_STOCK = (((5, 0, 1), {}), ((1, 3, -1), {}), ((-2,), {}), ((5,), {"m": 0, "k": 1}),
                  ((3, 1, 0, True), {}), ((-1, 2, 2), {}))
# bound cases (m, k >= 1, m*k < n) that must yield nothing, and neighbours that must equal brute force
BROKE_RIGHT = (((5, 1, 1), {}, []), ((6, 2, 2), {}, None), ((3,), {"m": 1, "k": 2, "size": True}, []),
               ((0,), {}, None), ((0, 1, 1, True), {}, [(0, {})]), ((10 ** 400, 10 ** 200, 10 ** 199), {}, []))
# calls that do not bind: stock's own TypeError, same message
BAD_SIGNATURE = (((), {}), ((3, 1, 2, False, 9), {}), ((3,), {"bad": 1}), ((), {"m": 1}), ((3,), {"n": 3}),
                 ((3, 1), {"m": 2}))
# other types stay with stock (stock still yields {} for some of them when m*k < n)
OTHER_TYPES = (("sympy Integer n", "S3", {"m": 1, "k": 2}), ("bool size", 3, {"m": 1, "k": 2, "size": 1}),
               ("float n", 3.0, {"m": 1, "k": 2}), ("bool n", True, {}))


def certificate(n_cases: int = 3000, seed: int = 20261207) -> CertResult:
    """Runs every case through the real enabled wrapper (core.enabled, without a nested certificate) and reads the
    route from the core's counters. (1) minimal example partitions(3, m=1, k=2): stock [{}] and [(0, {})] with
    size=True, brute force [], enabled []; (2) the cases that broke earlier: degenerate ints go to stock and equal
    it, bound cases (also a huge n) yield nothing, calls that do not bind raise stock's TypeError, other types and
    keyword names of a str subclass go to stock; at every stack depth up to the recursion limit a bound call either raises RecursionError or yields
    nothing; (3) seeded fuzz, n -3..25, positional and keyword forms: inside the guard the output equals brute force
    and, where stock is right, is identical to stock; stock is wrong exactly on the bound cases; every degenerate
    input goes to stock."""
    import random
    from sympy import Integer
    from sympy.utilities import iterables
    stock = _stock()
    n0, m0, k0 = MINIMAL_EXAMPLE["n"], MINIMAL_EXAMPLE["m"], MINIMAL_EXAMPLE["k"]
    s, s2 = list(stock(n0, m=m0, k=k0)), list(stock(n0, m=m0, k=k0, size=True))
    if not (s == MINIMAL_EXAMPLE["stock"] and s2 == MINIMAL_EXAMPLE["stock_size"] and oracle(n0, m0, k0) == []):
        return CertResult(False, f"minimal example: stock gives {s} / {s2}; the fault is gone or changed")

    with _core.enabled(PATCH_ID, certify=False):
        f = iterables.partitions
        if getattr(f, "__forge_layer__", None) != PATCH_ID:
            return CertResult(False, "the enabled wrapper is not in the target's place (is the patch shadowed?)")

        def call(args, kwargs, limit=None):
            before = _core.stats(PATCH_ID)
            o = _outcome(f, args, kwargs, limit)
            after = _core.stats(PATCH_ID)
            d = {c: after[c] - before[c] for c in after if after[c] != before[c]}
            route = ("replaced" if d == {"replaced": 1} else "stock" if d.get("fallback") == 1 and len(d) <= 2
                     and set(d) <= {"fallback", "unbound"} else f"unexpected counters {d}")
            return route, o

        r, o = call((n0,), {"m": m0, "k": k0})
        r2, o2 = call((n0, m0, k0, True), {})
        if (r, o, r2, o2) != ("replaced", ("ok", []), "replaced", ("ok", [])):
            return CertResult(False, f"minimal example enabled: {r} {o}, size=True {r2} {o2}")

        for args, kwargs in BROKE_TO_STOCK:
            r, o = call(args, kwargs)
            if r != "stock" or o != _outcome(stock, args, kwargs) or not _same_items(o[1], _outcome(stock, args, kwargs)[1]):
                return CertResult(False, f"degenerate input {args} {kwargs}: {r}, {o}")
        for args, kwargs, want in BROKE_RIGHT:
            r, o = call(args, kwargs, limit=50)
            if want is None:
                want = oracle(*args)
            if r != "replaced" or o != ("ok", want):
                return CertResult(False, f"{args} {kwargs}: {r}, gave {o}, want {want}")
        for args, kwargs in BAD_SIGNATURE:
            r, o = call(args, kwargs)
            so = _outcome(stock, args, kwargs)
            if r != "stock" or o != so or so[:2] != ("raise", "TypeError"):
                return CertResult(False, f"call {args} {kwargs} that does not bind: {r}, {o}; stock {so}")
        for label, n, kwargs in OTHER_TYPES:
            n = Integer(3) if n == "S3" else n
            r, o = call((n,), kwargs)
            so = _outcome(stock, (n,), kwargs)
            if r != "stock" or o != so:
                return CertResult(False, f"{label}: {r}, {o}; stock {so}")

        class _Name(str):
            pass
        kw = {_Name("m"): 1, _Name("k"): 2}
        r, o = call((3,), kw)
        if r != "stock" or o != _outcome(stock, (3,), kw) or guard(3, **kw)[0]:
            return CertResult(False, f"keyword names of a str subclass: {r}, {o}")
        depth_levels = 0
        for args, kwargs in (((30, 2, 5), {}), ((30,), {"m": 2, "k": 5}), ((3, 1, 2, True), {})):
            before = _core.stats(PATCH_ID)
            levels = _depth_probe(f, args, kwargs, PATCH_ID)
            after = _core.stats(PATCH_ID)
            if after["replacement_failed"] != before["replacement_failed"] or after["guard_raised"] != before["guard_raised"]:
                return CertResult(False, f"bound case {args} {kwargs} near the stack limit: the replacement or the "
                                         f"guard raised")
            for status, g, d in levels:
                if d.get("replacement_failed") or d.get("guard_raised"):
                    return CertResult(False, f"bound case {args} {kwargs} near the stack limit: counters {d}")
                if status == "ok":
                    depth_levels += 1
                    got = _materialize(g)
                    if got != []:
                        return CertResult(False, f"bound case {args} {kwargs} near the stack limit gave {got}")

        rng = random.Random(seed)
        cache = {}
        counts = dict(valid=0, bound=0, stock_right_identical=0, degenerate=0, items=0, keyword=0)
        for t in range(n_cases):
            n = rng.randint(0, 25)
            if t % 3 == 0 and n >= 2:                      # aim a third of the cases at the bound m*k < n
                m = rng.randint(1, n - 1)
                k = rng.randint(1, max(1, (n - 1) // m))
            elif t % 3 == 1 and n >= 1:                    # bound edges m*k = n-1, n, n+1
                m = rng.randint(1, n)
                k = max(1, (n + rng.choice((-1, 0, 1))) // m)
            else:
                m = None if rng.random() < 0.2 else rng.randint(-1, n + 2)
                k = None if rng.random() < 0.2 else rng.randint(-1, n + 2)
            if t % 37 == 5:
                n = rng.randint(-3, -1)                    # negative n (degenerate input)
            size = bool(t & 1)
            if t % 4 == 2:
                args, kwargs = (n,), {"k": k, "m": m, "size": size}
                counts["keyword"] += 1
            else:
                args, kwargs = (n, m, k, size), {}
            S = _materialize(stock(n, m, k, size))
            route, o = call(args, kwargs)
            if o[0] != "ok":
                return CertResult(False, f"enabled call raised at {(n, m, k, size)}: {o}")
            R = o[1]
            valid = n >= 0 and (m is None or m >= 1) and (k is None or k >= 1)
            if route != ("replaced" if valid else "stock"):
                return CertResult(False, f"route {route} at {(n, m, k, size)} (proven domain: {valid})")
            if not valid:
                counts["degenerate"] += 1
                if not _same_items(S, R):
                    return CertResult(False, f"degenerate input {(n, m, k, size)}: {R} differs from stock {S}")
                continue
            counts["valid"] += 1
            key = (n, m, k)
            if key not in cache:
                cache[key] = oracle(n, m, k)
            O = cache[key]
            if isinstance(R, tuple):
                return CertResult(False, f"enabled generator raised at {(n, m, k, size)}: {R}")
            dicts = [it[1] for it in R] if size else R
            if size and any(type(it) is not tuple or type(it[0]) is not int or it[0] != sum(it[1].values())
                            for it in R):
                return CertResult(False, f"size counts wrong at {(n, m, k)}")
            if (_canon(dicts) != _canon(O) or not _fresh(R)
                    or any(type(d) is not dict or sum(p * c for p, c in d.items()) != n for d in dicts)):
                return CertResult(False, f"enabled != brute force at {(n, m, k, size)}: {R[:5]} vs {O[:5]}")
            counts["items"] += len(R)
            sd = [it[1] for it in S] if size else S
            stock_right = _canon(sd) == _canon(O) and (not size or all(it[0] == sum(it[1].values()) for it in S))
            is_bound = _bound_case(n, m, k)
            if stock_right:
                if is_bound:
                    return CertResult(False, f"stock is right on a bound case {(n, m, k)}: the fault is gone or changed")
                if not (_same_items(S, R) and _fresh(S)):
                    return CertResult(False, f"enabled not identical to stock at {(n, m, k, size)}")
                counts["stock_right_identical"] += 1
            else:
                if not is_bound:
                    return CertResult(False, f"stock wrong outside the bound case at {(n, m, k, size)}: {S[:3]}")
                counts["bound"] += 1
    if counts["bound"] == 0 or counts["stock_right_identical"] == 0 or counts["degenerate"] == 0 or not depth_levels:
        return CertResult(False, f"fuzz did not exercise every side: {counts}, depth levels {depth_levels}")
    return CertResult(True, (f"through the enabled wrapper: minimal example partitions(3, m=1, k=2) -> [] (stock [{{}}]); "
                             f"{len(BROKE_TO_STOCK)} degenerate cases to stock, {len(BROKE_RIGHT)} bound/edge cases right "
                             f"(huge n included), {len(BAD_SIGNATURE)} unbindable calls raise stock's TypeError, "
                             f"{len(OTHER_TYPES)} other-type calls and str-subclass keyword names to stock, bound case right at {depth_levels} stack "
                             f"depths up to the limit; {n_cases} seeded cases (n -3..25, {counts['keyword']} keyword "
                             f"form): {counts['valid']} guarded all equal brute force ({counts['items']} partitions); "
                             f"stock wrong on {counts['bound']} (all m*k<n, nothing yielded there); identical to stock "
                             f"on the other {counts['stock_right_identical']}; all {counts['degenerate']} degenerate "
                             f"inputs went to stock and equal it"))


def bench_workloads():
    """(name, args, kwargs). bench times the call itself, which only creates the generator; the items then come
    from stock's own generator (except in the bound case), so the added cost is per call, not per item."""
    return [("tiny, in the guard: partitions(3)", (3,), {}),
            ("ordinary, in the guard: partitions(20, 5, 8)", (20, 5, 8), {}),
            ("ordinary, keywords: partitions(20, m=5, k=8)", (20,), {"m": 5, "k": 8}),
            ("ordinary, keyword size: partitions(20, size=True)", (20,), {"size": True}),
            ("large, in the guard: partitions(60)", (60,), {}),
            ("bound case (fixed): partitions(30, m=2, k=5)", (30,), {"m": 2, "k": 5}),
            ("falls back: partitions(5, 0, 1) (m < 1)", (5, 0, 1), {}),
            ("falls back: partitions(5, m=0, k=1) (keywords, m < 1)", (5,), {"m": 0, "k": 1})]


def _report(so, no, args, kwargs):
    """One bench line. equal() has already spent the enabled generator, so the counts come from fresh calls: stock,
    and the route the guard picks (the replacement or stock), each up to SHADOW_PREFIX items."""
    ok = guard(*args, **kwargs)[0]
    a = _materialize(_stock()(*args, **kwargs), SHADOW_PREFIX)
    b = _materialize((replacement if ok else _stock())(*args, **kwargs), SHADOW_PREFIX)
    more = f" (first {SHADOW_PREFIX})" if max(len(a), len(b)) >= SHADOW_PREFIX else ""
    return f"{'replaced' if ok else 'falls back to stock'}; items{more}: stock {len(a)}, enabled {len(b)}"


VERIFY_QUOTE = ""

# Target pins the core requires (the target's source text AND its code object), from core.target_pins() with
# CPython 3.13. The patch's own pin above has the same source-text hash under its older name.
PINS["1.14.0"].update({   # sympy-partitions-bound: sympy 1.14.0, target kind: function
    "target function source text (inspect.getsource)":
        "cc264cbd077096682574dc2a8597c8d65ee2a10f33167b78beb5f77f3807b4f3",
    "target function code object, defaults, closure (cpython-313)":
        "1d18805664232e64e2f4ba5019ebaea7f42a86e8fe0e7bb2b8832b8b628dd152",
})

PATCH = Patch(
    id=PATCH_ID,
    kind=WRONG_ANSWER_FIXED,
    module="sympy.utilities.iterables",
    qualname="partitions",
    distribution="sympy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("With sympy 1.14.0, partitions(n, m, k) with plain ints n, m, k >= 1, m*k < n and size omitted or a bool "
           "yields one empty dict {} (or (0, {}) with size=True) although no partition exists. Enabled, it yields "
           "nothing there; every other call in the guard gets stock's own generator."),
    limits=("Guarded: plain int n >= 0, m and k None or plain int >= 1, a bool size, keyword names of exact type "
            "str, a call that binds. Every other call, including any input that is not of an exact plain type, goes "
            "to stock. Still wrong (stock's answer kept): {} when m*k < n for n, m or k of another type (sympy "
            "Integer, numpy int, float) or a size that is not a bool (partitions(3, 1, 2, size=1) gives "
            "[(0, {})]); stock's {} for the degenerate ints n < 0, m < 1, k < 1 (partitions(5, 0, 1) gives [{}], "
            "while partitions(5, 1, 1) gives []). sympy's own test_partitions asserts "
            "list(partitions(6, 2, 2, size=i)) == ans[i] for i = 0, 1, with ans[i] the {} answer; those calls "
            "(int size) go to stock and keep that answer with the patch on, but partitions(6, 2, 2, size=False) "
            "yields nothing; hence opt-in. Every call that binds, with plain str keyword names, pays the core's wrapper and this guard before stock or the "
            "replacement runs; the items then come from stock's own generator, so the added cost is per call; run "
            "knownwrong bench."),
    cert_test="tests/test_patch_sympy_partitions_bound.py",
    verify_quote="With sympy 1.14.0, partitions(n, m, k) with plain ints n, m, k >= 1, m*k < n and size omitted or a bool yields {} (or (0, {})) although no partition exists. Enabled, it yields nothing there. Every other call returns stock's own generator and stock's answer, errors and warnings, in shadow mode and with all patches on too.",
    verify_source="build record VERIFY5.md, not published (hostile check, 7 Dec 2026: no fault in behaviour with plain inputs; it named false sentences, which were corrected at the merge with the check's own wording)",
    opt_in=True,
    aliases=(),
    on_fallback=None,
    notes=("Names bound by 'from sympy.utilities.iterables import partitions' before enable() keep the stock "
           "function. While enabled, inspect.isgeneratorfunction(partitions) is False. The replacement never "
           "changes its arguments and never raises at call time, except RecursionError near the stack limit (the "
           "core then runs stock on the same arguments). check() runs the certificate through the real "
           "enabled wrapper, so the patch is on while the certificate runs. Shadow mode creates up to three stock "
           "generators per call (the caller's, the replacement's, and a fresh one to compare with) and itself "
           "iterates the last two up to 100,000 items each, whatever the caller consumes."),
    bench=bench_workloads,
    report=_report,
)
