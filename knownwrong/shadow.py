"""SHADOW: run stock and replacement side by side on the user's real calls.

    with shadow(["scipy-olo"], "ledger.jsonl"):
        ... your code ...

Every call to a shadowed target runs the stock function first. When stock returns, the replacement runs too (when
the guard allows), the two are compared with the patch's own equality rule and timed, and one JSON line is appended
to the ledger file. When stock raises, the caller gets stock's exception, nothing else runs and NO line is written
(there is nothing to compare). Lines are written under a lock, so threads of one process neither lose nor tear
lines; several processes should each write their own ledger file.
The value returned to the caller is ALWAYS the stock result: shadow mode never changes an answer, and an error in
the guard, the replacement, the comparison or the ledger write is counted and recorded, never raised into the caller.
On a difference the line records the shapes/types of the inputs and a SHA-256 over them, never the inputs
themselves. What goes into the hash: numbers, strings and bytes by value; plain lists, tuples and dicts (exact
types; a subclass such as OrderedDict, defaultdict, Counter or a namedtuple counts as any other object) by their
items, in their own order, down to 20 levels and 200,000 items in all (beyond that, only how many there are); a set
of plain values by its sorted items, any other set by its size; a numpy array by dtype, shape and bytes (an object
array by its items; a masked array by the bytes of its filled data: masked entries replaced by its fill value,
the mask itself not fed); a scipy sparse array by its shape and what it stores, in
the order it is stored; a memoryview or array.array by its raw bytes (not its format); a pdfminer layout box by
its corner coordinates; a class by its name; ANY OTHER OBJECT BY ITS TYPE NAME ALONE (two different Decimals,
paths or dataframes hash alike). Nothing is pickled, nothing is read from an iterator, and the hash calls no method and
reads no attribute of an object that is not numpy's, scipy's or pdfminer's own. The hash tells two calls apart;
it does not hide a value: a short string or a small number can be found from it by trying candidates. (The
description of the inputs beside it reads an argument's shape, dtype and length, nothing else.) An exception (of
the guard, the replacement, the comparison or the ledger write) is recorded by its class name, never by its
message: a message can quote an input. The reason text a guard returns when it says no is written as the patch
gives it: a patch must not put an argument's value into that text.
Only an Exception is held back: KeyboardInterrupt, SystemExit and GeneratorExit raised inside the guard,
the replacement or the comparison pass through to the caller, as they would anywhere.
A shadow wrapper that outlives its shadow block (a name bound while it was on) calls stock and nothing else.

WARNINGS. Stock's warnings reach the caller once, from stock's own run. Shadow mode does not hide a warning that a
replacement or a patch's equality rule emits on top of that (hiding it would mean changing the process-wide warning
filters, which is not safe with threads): a patch must not warn in shadow mode, and can ask core.in_shadow().

TARGETS THAT CHANGE THEIR ARGUMENTS IN PLACE (for example __setitem__): stock has ALREADY run on the same objects
when the replacement is called. Such a replacement must then leave its arguments alone and work on a copy. It can
tell by asking core.in_shadow() (True in this thread while shadow mode runs a replacement or the patch's
equality rule). Kept as a second
convention for patches written before in_shadow() existed: the replacement is called directly from the function
named shadow_wrapper in this module (tests/test_contract.py checks both).
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import operator
import sys
import os
import threading
import time

from . import core


_LEDGER_LOCK = threading.Lock()


def _append(ledger_path: str, rec: dict) -> None:
    line = json.dumps(rec, default=str) + "\n"        # nothing odd in a record may cost the line
    with _LEDGER_LOCK:                       # one writer at a time in this process: whole lines, none lost
        with open(ledger_path, "a", encoding="utf-8") as f:
            f.write(line)


def _describe(v):
    if isinstance(v, type):                  # a class as an argument (dtype=np.float64): its name says it all
        return {"type": "type", "name": f"{v.__module__}.{v.__qualname__}"}
    try:
        shape = getattr(v, "shape", None)
        if type(shape) in (tuple, list):     # whole numbers only (numpy integers in a shape become plain ints)
            return {"type": type(v).__name__, "shape": [operator.index(n) for n in shape],
                    "dtype": str(getattr(v, "dtype", ""))}
        return {"type": type(v).__name__, "len": len(v)}
    except Exception:                        # no length, or an odd shape: the type name is enough
        return {"type": type(v).__name__}


_PLAIN = (type(None), bool, int, float, complex, str)


def _text(v) -> str:
    """A plain value as text, with its type. An int goes in as hex: repr() refuses ints of over 4300 digits."""
    t = type(v)
    if t is int:
        return "int:" + format(v, "x")
    if t is str:
        return f"str:{len(v)}:" + v
    return t.__name__ + ":" + repr(v)


def _feed(h, v, depth: int, left: list) -> None:
    """Feed one value into the hash without running any code of the caller's object. left: a one-item list, the
    number of container items still looked at."""
    t = type(v)
    if t in _PLAIN:
        h.update((_text(v) + ";").encode("utf-8", "backslashreplace"))
        return
    if t in (bytes, bytearray):
        h.update(f"{t.__name__}:{len(v)}:".encode() + bytes(v) + b";")
        return
    if isinstance(v, type):                  # a class (dtype=np.float64): its name
        h.update(f"class {v.__module__}.{v.__qualname__};".encode())
        return
    if t in (list, tuple, dict):
        h.update(f"{t.__name__}[{len(v)}](".encode())
        if depth < 20:
            for x in (v.items() if t is dict else v):
                if left[0] <= 0:
                    h.update(b"...")
                    break
                left[0] -= 1
                if t is dict:
                    _feed(h, x[0], depth + 1, left)
                    _feed(h, x[1], depth + 1, left)
                else:
                    _feed(h, x, depth + 1, left)
        h.update(b")")
        return
    if t in (set, frozenset):                # no order of its own: plain items sorted by their text, else the size
        if len(v) <= left[0] and all(type(x) in _PLAIN for x in v):
            left[0] -= len(v)
            h.update((t.__name__ + "{" + "|".join(sorted(_text(x) for x in v)) + "}").encode("utf-8", "backslashreplace"))
        else:
            h.update(f"{t.__name__}[{len(v)}]".encode())
        return
    np = sys.modules.get("numpy")
    if np is not None and isinstance(v, (np.ndarray, np.generic)):
        h.update(f"{t.__name__}|{v.dtype.str}|{v.shape}|".encode())
        if not v.dtype.hasobject:
            h.update(v.tobytes())
        elif depth < 20:                     # an object array: its items one by one (their bytes are addresses)
            _feed(h, v.tolist(), depth + 1, left)
        return
    name = f"{t.__module__}.{t.__qualname__}"
    h.update(f"object {name};".encode())
    if name.startswith("scipy.sparse.") and depth < 20:
        _feed(h, getattr(v, "shape", None), depth + 1, left)
        for attr in ("data", "indices", "indptr", "coords", "offsets", "rows", "_dict"):
            part = getattr(v, attr, None)
            if part is not None:
                _feed(h, part, depth + 1, left)
    elif t is memoryview or name == "array.array":
        h.update(bytes(v))
    elif name.startswith("pdfminer."):       # a layout box of pdfminer: its corner coordinates
        bbox = getattr(v, "bbox", None)
        if type(bbox) is tuple and len(bbox) <= 8 and all(type(c) in (int, float) for c in bbox):
            h.update(repr(bbox).encode())


def _hash(args, kwargs) -> str:
    """SHA-256 over the arguments of one call (see the module docstring for what is fed into it). An argument that
    cannot be fed (an odd array, a failing attribute) counts by its type name: the line is written all the same."""
    h = hashlib.sha256()
    left = [200000]
    for k, v in [(None, a) for a in args] + [(k, kwargs[k]) for k in sorted(kwargs)]:
        if k is not None:
            h.update(("kw " + k + "=").encode("utf-8", "backslashreplace"))
        try:
            _feed(h, v, 0, left)
        except Exception:
            h.update(("unfed " + type(v).__name__ + ";").encode())
    return h.hexdigest()


def _guard_says(p: core.Patch, stats: dict, args, kwargs):
    """The guard's answer under the same rule as the enabled wrapper: a tuple of length 2, anything else = no."""
    try:
        res = p.guard(*args, **kwargs)
        if not (isinstance(res, tuple) and len(res) == 2):
            raise core.GuardShape(f"the guard returned a {type(res).__name__}, not a (yes/no, reason) tuple")
        return bool(res[0]), res[1]
    except Exception as e:
        stats["guard_raised"] += 1
        why = f"guard raised TypeError: {e}" if type(e) is core.GuardShape else f"guard raised {type(e).__name__}"
        core._event(p.id, "guard_raised", why)
        return False, why


def _make_shadow(p: core.Patch, ledger_path: str):
    def make(stock, stats):
        @functools.wraps(stock)
        def shadow_wrapper(*args, **kwargs):
            a = core._ACTIVE.get(p.id)
            if a is None or a.inner is not shadow_wrapper:
                return stock(*args, **kwargs)        # this wrapper outlived its shadow block: stock, nothing else
            t0 = time.perf_counter()
            s_out = stock(*args, **kwargs)           # a call stock rejects raises here, before anything else runs
            t_stock = time.perf_counter() - t0
            if kwargs and not all(type(k) is str for k in kwargs):
                stats["fallback"] += 1               # keyword names of a str subclass: the guard is never asked
                try:
                    _append(ledger_path, {"patch": p.id, "time": time.time(), "stock_s": round(t_stock, 6),
                                          "guard": "keyword names that are not plain str: not compared"})
                except Exception as e:
                    stats["shadow_error"] = stats.get("shadow_error", 0) + 1
                    core._event(p.id, "shadow_error", f"{type(e).__name__} while writing the ledger line")
                return s_out
            try:                                     # nothing below may change what the caller gets
                rec = {"patch": p.id, "time": time.time(), "stock_s": round(t_stock, 6)}
                ok, why = _guard_says(p, stats, args, kwargs)
                if ok:
                    stats["replaced"] += 1
                    t1 = time.perf_counter()
                    core._SHADOW.depth = getattr(core._SHADOW, "depth", 0) + 1
                    try:
                        # called from THIS frame (see the module docstring): in-place patches rely on it
                        r_out = p.replacement(*args, **kwargs)
                        rec["replacement_s"] = round(time.perf_counter() - t1, 6)
                    except Exception as e:           # the class name only: a message can quote an argument
                        rec["replacement_error"] = type(e).__name__
                        same = False
                    else:
                        try:
                            same = bool(p.equal(s_out, r_out, args, kwargs))
                        except Exception as e:
                            rec["comparison_error"] = type(e).__name__
                            same = False
                    finally:
                        core._SHADOW.depth -= 1
                    rec["same"] = same
                    if not same:
                        rec["inputs"] = {"args": [_describe(a) for a in args],
                                         "kwargs": {k: _describe(v) for k, v in kwargs.items()},
                                         "sha256": _hash(args, kwargs)}
                else:
                    stats["fallback"] += 1
                    rec["guard"] = str(why)
                _append(ledger_path, rec)
            except Exception as e:
                stats["shadow_error"] = stats.get("shadow_error", 0) + 1
                core._event(p.id, "shadow_error", f"{type(e).__name__} while comparing or writing the ledger line")
            return s_out
        return core.finish_wrapper(shadow_wrapper, stock, p.id + ":shadow")
    return make


def shadow_enable(patch_ids, ledger_path: str, certify: bool = True) -> list[str]:
    ledger_path = os.path.abspath(ledger_path)       # resolved once: a later os.chdir must not move the ledger
    done = []
    try:
        for pid in patch_ids:
            p = core.get(pid)
            if pid in core._ACTIVE:
                raise core.PatchRefused(f"refused {pid}: it is already active (enabled or shadowed); disable it first")
            ok, msg, facts = core.check(p, run_certificate=certify)
            if not ok:
                raise core.PatchRefused(msg)
            core.install_wrapper(p, _make_shadow(p, ledger_path), expect=facts["target_object"])
            done.append(pid)
    except BaseException:
        core._disable(done)                 # only what this call installed
        raise
    return done


@contextlib.contextmanager
def shadow(patch_ids, ledger_path: str, certify: bool = True):
    done = shadow_enable(list(patch_ids), ledger_path, certify=certify)
    try:
        yield done
    finally:
        core._disable(done)


def summarize(ledger_path: str) -> dict:
    out = {}
    with open(ledger_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d = out.setdefault(r["patch"], {"calls": 0, "compared": 0, "differences": 0, "stock_s": 0.0,
                                            "replacement_s": 0.0})
            d["calls"] += 1
            d["stock_s"] += r["stock_s"]
            if "same" in r:
                d["compared"] += 1
                d["differences"] += (not r["same"])
                d["replacement_s"] += r.get("replacement_s", 0.0)
    return out
