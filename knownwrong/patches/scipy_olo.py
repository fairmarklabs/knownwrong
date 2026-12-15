"""Patch: scipy.cluster.hierarchy.optimal_leaf_ordering returns orders that are not optimal (scipy issue 11227).

Kind WRONG_ANSWER_FIXED. Stock is shown wrong by an exact oracle (brute force over all 2^(n-1) orders that the tree
allows); the replacement (exact O(n^3) dynamic programme, numpy) is shown right by the same oracle.
Checked work (build records, not published): NOTES.md, VERIFY.md, olo_core.py, fix.diff.
"""
from __future__ import annotations

import os
import sysconfig
import warnings

from ..core import CertResult, Patch, WRONG_ANSWER_FIXED, pin_file

MAX_DISTANCE = 1e8   # scipy's DP uses 2**30 (1.07e9) as "infinity"; the guard keeps well below it (see LIMITS)
MIN_LEAVES = 3


class StockKnownNonOptimal(UserWarning):
    """The call went to the stock scipy routine, which is known to return non-optimal orders."""


def _ext_path():
    import scipy.cluster.hierarchy._hierarchy_impl as m
    return m._optimal_leaf_ordering.__file__


def pin_values(stock) -> dict:
    """The patch's own pin: the compiled extension the stock Python wrapper calls. The core adds the target pins
    (source text and code object of the Python wrapper optimal_leaf_ordering, plus its identity checks)."""
    import scipy.cluster.hierarchy._hierarchy_impl as m
    return pin_file("compiled _optimal_leaf_ordering extension (" + sysconfig.get_platform() + ")",
                    m._optimal_leaf_ordering.__file__)


# proven on scipy 1.18.1 (CPython 3.13, win-amd64 build). The extension hash pins this exact binary build;
# another platform's build of 1.18.1 has another hash and is refused until it is certified and added here.
# Pins recomputed on 7 Dec 2026 under the core's hardened rule (core.record_pins("scipy-olo")); the source-text hash
# and the extension hash are the same as before, the code-object pin is new.
PINS = {
    "1.18.1": {
        "target function source text (inspect.getsource)":
            "eec8738368f9c54cf27f4ccf0c4d305acee54f349a77efe9725f67a257d287c5",
        "target function code object, defaults, closure (cpython-313)":
            "c76945efc121fe8fdaf96590072a98889177f5c1b19d9f41ef1f5ba0c2f23f70",
        "file: compiled _optimal_leaf_ordering extension (win-amd64)":
            "7b632408dfd0a5085d3f3f777ee6c50146797fd327cb6697d6db97996aaa0005",
    }
}


def guard(Z, y, metric="euclidean", *args, **kwargs):
    import numpy as np
    from scipy.cluster.hierarchy import is_valid_linkage
    if args or kwargs:
        return False, "extra arguments"
    if type(Z) is not np.ndarray or type(y) is not np.ndarray:
        return False, "not plain numpy arrays (array-API / lazy inputs go to stock)"
    if y.ndim != 1:
        return False, ("y is not a condensed distance vector (scipy treats 2-D y as observations; "
                       "the proof covers condensed distances only)")
    if Z.ndim != 2 or Z.shape[1] != 4 or Z.dtype != np.float64:
        return False, "Z is not a float64 linkage matrix"
    n = Z.shape[0] + 1
    if n < MIN_LEAVES:
        return False, "fewer than 3 leaves (nothing to order)"
    if y.shape[0] != n * (n - 1) // 2 or y.dtype.kind not in "fiu":
        return False, "y does not match Z"
    if not is_valid_linkage(Z):
        return False, "Z is not a valid linkage (stock raises its own error)"
    if not np.all(np.isfinite(y)):
        return False, "non-finite distances (stock raises its own error)"
    if y.size and (y.min() < 0 or y.max() >= MAX_DISTANCE):
        return False, ("distances negative or at/above %.0e (scipy's own 2**30 sentinel breaks near 1e9; "
                       "outside the proven domain)" % MAX_DISTANCE)
    return True, ""


def replacement(Z, y, metric="euclidean"):
    import numpy as np
    from ._olo_exact import olo_exact
    out = olo_exact(Z, np.asarray(y, dtype=np.float64))
    return np.ascontiguousarray(out, dtype=np.float64)


def on_fallback(why, args, kwargs):
    if why.startswith(("y is not a condensed", "distances negative")):
        warnings.warn("knownwrong scipy-olo: this call went to stock scipy because " + why +
                      "; stock scipy optimal_leaf_ordering is known to return non-optimal orders "
                      "(scipy issue 11227).", StockKnownNonOptimal, stacklevel=3)


def path_cost(Zo, y) -> float:
    import numpy as np
    from scipy.cluster.hierarchy import leaves_list
    from scipy.spatial.distance import squareform
    D = squareform(np.asarray(y, dtype=np.float64), checks=False)
    o = leaves_list(Zo)
    return float(D[o[:-1], o[1:]].sum())


def _same_clusters(Za, Zb) -> bool:
    import numpy as np
    # a reordering may only swap the two children of a row; heights and counts stay
    if Za.shape != Zb.shape or not np.array_equal(Za[:, 2:], Zb[:, 2:]):
        return False
    return bool(np.array_equal(np.sort(Za[:, :2], axis=1), np.sort(Zb[:, :2], axis=1)))


def equal(stock_out, new_out, args, kwargs) -> bool:
    """Shadow rule: same clusters and the same path cost (any optimal order is a right answer)."""
    y = args[1] if len(args) > 1 else kwargs["y"]
    return _same_clusters(stock_out, new_out) and abs(path_cost(stock_out, y) - path_cost(new_out, y)) <= \
        1e-12 * max(1.0, abs(path_cost(new_out, y)))


MINIMAL_EXAMPLE = dict(y=[5.0, 6.0, 7.0, 10.0, 8.0, 9.0], method="complete", stock=22.0, optimum=19.0)


def certificate(n_trees: int = 240, seed: int = 20261207) -> CertResult:
    """(1) the minimal failing example: stock path cost 22, exact optimum 19 (brute force), replacement 19;
    (2) seeded random trees, n = 3..10, 4 linkages: replacement == brute-force optimum on every tree, clusters kept;
    stock non-optimal on at least one (it is, on about two thirds)."""
    import numpy as np
    from scipy.cluster import hierarchy as H
    from scipy.spatial.distance import pdist, squareform
    from ._olo_exact import brute_opt
    import scipy.cluster.hierarchy._hierarchy_impl as impl
    stock = getattr(impl.optimal_leaf_ordering, "__forge_stock__", impl.optimal_leaf_ordering)
    y = np.array(MINIMAL_EXAMPLE["y"])
    Z = H.linkage(y, MINIMAL_EXAMPLE["method"])
    D = squareform(y)
    s, r, b = path_cost(stock(Z, y), y), path_cost(replacement(Z, y), y), brute_opt(Z, D)
    if not (s == MINIMAL_EXAMPLE["stock"] and b == MINIMAL_EXAMPLE["optimum"] and r == b):
        return CertResult(False, f"minimal example: stock {s}, replacement {r}, brute force {b}")
    rng = np.random.default_rng(seed)
    bad_new = stock_bad = 0
    for t in range(n_trees):
        n = 3 + t % 8
        X = rng.standard_normal((n, 3))
        if t % 5 == 4:
            X = np.round(X)          # ties
        yy = pdist(X)
        Z = H.linkage(yy, ("single", "complete", "average", "weighted")[t % 4])
        D = squareform(yy)
        opt = brute_opt(Z, D)
        Rn = replacement(Z, yy)
        if not _same_clusters(Z, Rn) or abs(path_cost(Rn, yy) - opt) > 1e-9 * max(1, opt):
            bad_new += 1
        if path_cost(stock(Z, yy), yy) > opt + 1e-9 * max(1, opt):
            stock_bad += 1
    if bad_new or stock_bad == 0:
        return CertResult(False, f"replacement non-optimal on {bad_new}/{n_trees}; stock non-optimal {stock_bad}")
    return CertResult(True, f"minimal example stock 22 vs optimum 19 reproduced; replacement optimal on "
                            f"{n_trees}/{n_trees} brute-force trees (n 3-10); stock non-optimal on {stock_bad}")


def bench_workloads():
    """(name, args) for bench.py: random 10-D normal points, average linkage."""
    import numpy as np
    from scipy.cluster import hierarchy as H
    from scipy.spatial.distance import pdist
    out = []
    for n in (50, 300, 1000):
        X = np.random.default_rng(n).standard_normal((n, 10))
        y = pdist(X)
        out.append((f"average linkage, {n} points, 10-D normal", (H.linkage(y, "average"), y), {}))
    out.append(("falls back: 2 leaves (below the guard's 3)", (np.array([[0.0, 1.0, 1.0, 2.0]]), np.array([1.0])), {}))
    return out


VERIFY_QUOTE = (
    "Holds: scipy 1.18.1 optimal_leaf_ordering is suboptimal on ~65% of random small trees and 6-8% above optimum at\n"
    "  n=500-3000 (reproduced exactly); the cause is the reconstruction at pyx 368-371 (faithful transcription matches scipy\n"
    "  512/512; changing only that step gives the optimum 512/512); olo_exact is exact (0 failures on 2464 new brute-force\n"
    "  trees incl. odd inputs, 0/160 vs an independent DP at n=20-70); it is 7-13x faster than compiled scipy at n=2000-3000\n"
    "  for average/complete (single ~1.8x). Issue #11227 exists and is open."
)

PATCH = Patch(
    id="scipy-olo",
    kind=WRONG_ANSWER_FIXED,
    module="scipy.cluster.hierarchy._hierarchy_impl",
    qualname="optimal_leaf_ordering",
    distribution="scipy",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("scipy.cluster.hierarchy.optimal_leaf_ordering (also linkage(..., optimal_ordering=True)) returns leaf "
           "orders that are not optimal; on condensed distances below 1e8 the replacement returns an optimal order "
           "with the same clusters."),
    limits=("Only 1-D condensed y with finite distances in [0, 1e8), plain numpy arrays, at least 3 leaves; "
            "2-D y (observations) and larger distances go to stock with a StockKnownNonOptimal warning. "
            "Among several optimal orders it may pick a different one than a fixed scipy would. Names bound by "
            "'from scipy.cluster.hierarchy import optimal_leaf_ordering' before enable() keep the stock function. "
            "The compiled extension is pinned by the hash of its file bytes, so only this exact build is accepted."),
    cert_test="tests/test_patch_scipy_olo.py",
    verify_quote=VERIFY_QUOTE,
    verify_source="build record VERIFY.md, not published (section 7)",
    opt_in=False,
    aliases=(("scipy.cluster.hierarchy", "optimal_leaf_ordering"),),
    on_fallback=on_fallback,
    notes=("The hostile check showed the replacement exact also at distances x1e9 and x1e12, where stock fails "
           "600/600; the guard still sends those to stock because the build instruction asks for it. "
           "Widening MAX_DISTANCE is a one-line change once the owner decides."),
    bench=bench_workloads,
    report=lambda so, no, args, kw: (f"leaf-path cost stock {path_cost(so, args[1]):.6g}, enabled {path_cost(no, args[1]):.6g} "
                                     f"(stock {100 * (path_cost(so, args[1]) / path_cost(no, args[1]) - 1):.2f}% above)"),
)
