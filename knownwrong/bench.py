"""bench: time each patch against stock on its own workloads and print only what was measured just now.

    knownwrong bench [patch id ...]

COST IS MEASURED HERE, NOT WRITTEN DOWN. No patch states a cost figure in its text: a figure measured on one busy
PC is wrong on the next. Each patch carries workloads (name, args, kwargs) in PATCH.bench: a tiny call inside its
guard, an ordinary one, a large one, and at least one call that falls back to stock. For every workload this
module prints the time of the stock function, the time of the enabled path (wrapper + guard + replacement, or
wrapper + guard + stock when the call falls back), how many times slower or faster the enabled path is, and
whether the two answers are equal by the patch's own rule ("not compared" for a target that returns nothing and
works in place). Then the cost of shadow mode on the first workload,
and the cost of the contract itself on a function that does nothing.

How a time is taken: the call is repeated until one batch lasts about 20 ms (at most 10,000 calls), the batch is
run `reps` times, and the median per-call time is reported. The arguments of a workload are reused for every call.
Works for plain functions, methods, staticmethods, classmethods and properties: a workload's arguments are what
the function behind the target takes, so a method workload starts with the instance, a classmethod workload with
the class, and a property workload has the instance as its only argument.
A workload that cannot be timed (stock raises on it, or the patch's own helpers fail) is reported as such and the
run goes on. A patch the caller has already switched on is timed as it is and left on; a patch the caller is
shadowing is not timed. bench switches off only what it switched on itself.
"""
from __future__ import annotations

import os
import platform
import statistics
import sys
import tempfile
import time

from . import core


def _time(fn, reps):
    """(median seconds per call, last result, calls per batch)."""
    t = time.perf_counter()
    out = fn()
    one = time.perf_counter() - t
    n = 1 if one >= 0.02 else min(10000, max(1, int(0.02 / max(one, 1e-7))))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(n):
            out = fn()
        ts.append((time.perf_counter() - t) / n)
    return statistics.median(ts), out, n


def _fmt(sec: float) -> str:
    if sec >= 1:
        return f"{sec:8.3f} s "
    if sec >= 1e-3:
        return f"{sec * 1e3:8.3f} ms"
    return f"{sec * 1e6:8.2f} us"


def _times(a: float, b: float) -> str:
    """How the enabled time b compares with the stock time a, in plain words."""
    if a <= 0 or b <= 0:
        return "not measurable"
    return f"{b / a:.2f} times slower" if b >= a else f"{a / b:.2f} times faster"


def _same(p, so, no, args, kwargs):
    """What bench prints after "same as stock:". A target that returns nothing works in place (an item assignment,
    add_xi): its two results are both None and say nothing about what the two calls left behind."""
    if so is None and no is None:
        return "not compared (the call returns nothing: it changes its argument in place)"
    try:
        return bool(p.equal(so, no, args, kwargs))
    except Exception as e:
        return f"not comparable ({type(e).__name__})"


def _contract_overhead(n=200000):
    """The contract's own cost: an installed wrapper whose guard says no, around a function that does nothing."""
    def noop(a, b):
        return None
    stats = {}                               # its id makes the key unique: two benches at once do not collide
    p = core.Patch(id=f"(bench-noop {id(stats)})", kind=core.SAME_ANSWER_FASTER, module="", qualname="",
                   distribution="", pins={}, pin_values=dict, guard=lambda a, b: (False, ""), replacement=noop,
                   certificate=None, equal=None, claim="", limits="", cert_test="")
    w = core._make_wrapper(p, noop, stats)
    core._BENCH[p.id] = core._Active(p, None, "", noop, False, w, w, [], stats)    # live for this wrapper only:
    try:
        best_w, best_s = [], []
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(n):
                w(1, 2)
            best_w.append((time.perf_counter() - t) / n)
            t = time.perf_counter()
            for _ in range(n):
                noop(1, 2)
            best_s.append((time.perf_counter() - t) / n)
        assert stats["fallback"] == 5 * n, "the bench wrapper did not go through the guard"
    finally:
        core._BENCH.pop(p.id, None)
    return min(best_w) - min(best_s)


def _bench_one(pid: str, reps: int) -> list[dict]:
    rows = []
    p = core.get(pid)
    workloads = list(p.bench()) if p.bench else []
    if not workloads:
        print(f"  {pid}: no workloads (PATCH.bench is empty): its cost cannot be shown")
        return [dict(patch=pid, workload=None)]
    held = core._ACTIVE.get(pid)             # the caller's own enable() or shadow(), if any
    if held is not None and str(getattr(held.inner, "__forge_layer__", "")).endswith(":shadow"):
        print(f"  {pid}: is being shadowed by the caller: not timed")
        return [dict(patch=pid, workload=None)]
    try:
        mine = core.enable(pid)              # [] when the caller already has it on
    except core.PatchRefused as e:
        print(f"  {e}")
        return [dict(patch=pid, workload=None)]
    try:
        a = core._ACTIVE[pid]
        stock = core.target_kind(a.stock)[1]          # the callable behind a method, classmethod or property
        enabled = a.inner
        for (label, args, kwargs) in workloads:
            try:
                before = dict(a.stats)
                ts, so, n = _time(lambda: stock(*args, **kwargs), reps)
                tn, no, _ = _time(lambda: enabled(*args, **kwargs), reps)
                path = "replaced" if a.stats["replaced"] > before["replaced"] else "fell back to stock"
                same = _same(p, so, no, args, kwargs)
                extra = ""
                if p.reference is not None:
                    ref = p.reference(stock, *args, **kwargs)
                    extra = f"; same as the defined reference: {p.equal(ref, no, args, kwargs)}"
                if p.report is not None:
                    extra += "; " + p.report(so, no, args, kwargs)
            except Exception as e:
                rows.append(dict(patch=pid, workload=label, error=f"{type(e).__name__}: {e}"))
                print(f"  {pid:<28} {label[:56]:<56} could not be timed ({type(e).__name__}: {str(e)[:120]})")
                continue
            rows.append(dict(patch=pid, workload=label, stock_s=ts, enabled_s=tn, ratio=ts / tn if tn else None,
                             same=same, path=path, calls_per_batch=n))
            print(f"  {pid:<28} {label[:56]:<56} stock {_fmt(ts)}  enabled {_fmt(tn)}  {_times(ts, tn):<20} "
                  f"[{path}]  same as stock: {same}{extra}")
    finally:
        core._disable(mine)                  # only what this function switched on
    if not mine:
        print(f"  {pid}: was already switched on by the caller: left on, shadow mode not timed")
        return rows
    # shadow cost on the first workload
    from .shadow import shadow
    label, args, kwargs = workloads[0]
    try:
        _, owner, name = core._resolve(p.module, p.qualname)
        stock_now = core.target_kind(core._lookup(owner, name))[1]
        ts, _, _ = _time(lambda: stock_now(*args, **kwargs), reps)
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        try:
            with shadow([pid], led):
                sh = core._ACTIVE[pid].inner
                tsh, _, _ = _time(lambda: sh(*args, **kwargs), reps)
        finally:
            os.remove(led)
    except Exception as e:
        print(f"  {pid:<28} shadow mode on '{label[:40]}': could not be timed ({type(e).__name__}: {str(e)[:120]})")
        return rows
    rows.append(dict(patch=pid, workload="shadow: " + label, stock_s=ts, shadow_s=tsh))
    print(f"  {pid:<28} shadow mode on '{label[:40]}': stock {_fmt(ts)}, shadow {_fmt(tsh)} "
          f"({_times(ts, tsh)}: runs stock and the guard; when the guard allows, the replacement and the "
          "comparison; writes one ledger line)")
    return rows


def bench(ids=None, reps: int = 3) -> list[dict]:
    rows = []
    print(f"bench (measured now): Python {sys.version.split()[0]}, {platform.platform()}, median of {reps} batches")
    for pid in ids or sorted(core.patches()):
        try:
            rows.extend(_bench_one(pid, reps))
        except Exception as e:               # one patch that cannot be timed must not end the run
            print(f"  {pid}: could not be timed ({type(e).__name__}: {str(e)[:160]})")
            rows.append(dict(patch=pid, workload=None, error=f"{type(e).__name__}: {e}"))
    add = _contract_overhead()
    rows.append(dict(patch="(contract)", workload="wrapper overhead on fallback, no-op target and guard", added=add))
    print(f"  {'(contract)':<28} an enabled wrapper around a function that does nothing, guard says no: "
          f"+{add * 1e6:.2f} us per call")
    return rows
