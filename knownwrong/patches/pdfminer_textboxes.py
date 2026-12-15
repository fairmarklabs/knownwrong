"""Patch: pdfminer.six LTLayoutContainer.group_textboxes without the all-pairs heap.

Kind SAME_ANSWER_FASTER, OPT-IN. 'Same answer' means: the same LTTextGroup tree (same classes, same children order)
as the stock method when exact distance ties are broken by sequence number, the tie rule of pdfminer.six pull
request 1309. Unmodified stock breaks exact ties by memory address (issue 1308), so on pages with equal distances
its own output can change from run to run; there 'identical' means identical to the PR 1309 rule. That is why this
patch is opt-in: enable("pdfminer-textboxes") by name.
Checked work (build records, not published): RESULTS2.md, PROOF2.md, VERIFY2.md.
"""
from __future__ import annotations

import builtins
import math

from ..core import CertResult, Patch, SAME_ANSWER_FASTER, pin_class

MIN_BOXES = 1000        # below this the pure-Python method lost to stock on staircases up to ~800 boxes (VERIFY2)
MAX_ABS_COORD = 1e9     # above this, or non-finite: stock. pdfminer's own INF is 2**31-1 (about 2.1e9): above it stock clamps
                        # group boxes and the trees differ (found by the hostile check of this package at offset 1e10);
                        # inf crashed and 1e200 changed the order in VERIFY2 of the source build. 1e9 keeps a margin below INF.


def pin_values(stock) -> dict:
    """The patch's own pins: the Plane class stock relies on (source text + code of its functions). The core adds the
    target pins (source text and code object of LTLayoutContainer.group_textboxes, plus its identity checks)."""
    import pdfminer.layout as PL
    return pin_class(PL.Plane, "Plane class")


# Pins recomputed on 7 Dec 2026 under the core's hardened rule (core.record_pins("pdfminer-textboxes")); both
# source-text hashes are the same as before, the two code pins are new.
PINS = {"20260107": {
    "target function source text (inspect.getsource)": "4b001a3c148af6a2302046c55f295a30db5005b3062304bb05dd93f213134b73",
    "target function code object, defaults, closure (cpython-313)": "cef1529969fe4ed5d01da55be607aac3634231fc533d58ae867d177280af3e3c",
    "Plane class source text (inspect.getsource)": "8b95184fc365db56456ea7ab6e7c46ae8f24c80da9b758bf5ab0a17993b0dccd",
    "Plane class code of its functions (cpython-313)": "5a8845776648cc80d90392ff1737f6ddc50a7e5cbca4d6f582ff2728ded6f1aa",
}}


def guard(self, laparams, boxes, *args, **kwargs):
    if args or kwargs:
        return False, "extra arguments"
    try:
        n = len(boxes)
    except TypeError:
        return False, "boxes has no length"
    if n < MIN_BOXES:
        return False, f"fewer than {MIN_BOXES} boxes (round 2's patch could be slower than stock there)"
    lim = MAX_ABS_COORD
    isfinite = math.isfinite
    for v in self.bbox:
        if not (isfinite(v) and -lim <= v <= lim):
            return False, "page coordinate non-finite or above 1e9"
    for b in boxes:
        x0, y0, x1, y1 = b.x0, b.y0, b.x1, b.y1
        if not (-lim <= x0 <= lim and -lim <= y0 <= lim and -lim <= x1 <= lim and -lim <= y1 <= lim):
            return False, "a box coordinate is non-finite or above 1e9"   # nan fails every comparison too
    return True, ""


def _build(boxes, merges):
    import pdfminer.layout as PL
    vert = (PL.LTTextBoxVertical, PL.LTTextGroupTBRL)
    elems = list(boxes)
    for a, b in merges:
        o1, o2 = elems[a], elems[b]
        if isinstance(o1, vert) or isinstance(o2, vert):
            g = PL.LTTextGroupTBRL([o1, o2])
        else:
            g = PL.LTTextGroupLRTB([o1, o2])
        elems.append(g)
    return [elems[-1]]


def replacement(self, laparams, boxes):
    from ._pdfminer_exact import _group_textboxes_exact
    merges = _group_textboxes_exact([(b.x0, b.y0, b.x1, b.y1) for b in boxes], self.bbox)
    return _build(boxes, merges)


def stock_with_seq_ties(stock, self, laparams, boxes):
    """The installed stock method, with exact ties broken by sequence number (PR 1309): inside the call the module
    global `id` used by the heap keys maps a box to its index and a group to n, n+1, ... in creation order."""
    import pdfminer.layout as PL
    seq = {builtins.id(b): i for i, b in enumerate(boxes)}
    nxt = [len(boxes)]
    init = PL.LTTextGroup.__init__

    def grp_init(g, objs):
        init(g, objs)
        seq[builtins.id(g)] = nxt[0]
        nxt[0] += 1

    PL.id = lambda o: seq[builtins.id(o)]
    PL.LTTextGroup.__init__ = grp_init
    try:
        return stock(self, laparams, boxes)
    finally:
        del PL.id
        PL.LTTextGroup.__init__ = init


def tree_signature(groups, boxes) -> tuple:
    idx = {builtins.id(b): i for i, b in enumerate(boxes)}

    def sig(o):
        if builtins.id(o) in idx:
            return idx[builtins.id(o)]
        return (type(o).__name__, *(sig(c) for c in o))
    return tuple(sig(g) for g in groups)


def equal(stock_out, new_out, args, kwargs) -> bool:
    boxes = args[2] if len(args) > 2 else kwargs["boxes"]
    return tree_signature(stock_out, boxes) == tree_signature(new_out, boxes)


def make_layout(kind: str, n: int, seed: int, vertical_every: int = 0):
    """(container, boxes) built from real pdfminer objects."""
    import random
    import pdfminer.layout as PL
    rng = random.Random(seed)
    W, Hh = 612.0, 792.0
    ox, oy = (-306.0, -396.0) if kind.endswith("_neg") else (0.0, 0.0)
    rects = []
    if kind.startswith("grid"):
        c = max(1, int(math.sqrt(n)))
        for i in range(n):
            x, y = ox + 10 + (i % c) * (W - 20) / c, oy + 10 + (i // c) * (Hh - 20) / (n // c + 1)
            rects.append((x, y, x + 0.6 * (W - 20) / c, y + 7.0))
    elif kind.startswith("labels"):
        for i in range(n):
            x, y = ox + rng.uniform(0, W - 40), oy + rng.uniform(0, Hh - 10)
            rects.append((x, y, x + rng.choice([8.0, 12.0, 20.0, 31.5]), y + rng.choice([4.0, 6.0, 8.0])))
    elif kind.startswith("ties"):
        for i in range(n):
            x, y = ox + rng.randrange(0, 12) * 45.0, oy + rng.randrange(0, 30) * 25.0
            rects.append((x, y, x + 30.0, y + 10.0))
    else:  # overlap: wide boxes sticking out of the page, overlaps
        for i in range(n):
            x, y = ox + rng.uniform(-50, W), oy + rng.uniform(-20, Hh)
            rects.append((x, y, x + rng.uniform(0.0, 200.0), y + rng.uniform(0.0, 30.0)))
    boxes = []
    for i, r in enumerate(rects):
        b = PL.LTTextBoxVertical() if vertical_every and i % vertical_every == 0 else PL.LTTextBoxHorizontal()
        b.set_bbox(r)
        boxes.append(b)
    cont = PL.LTLayoutContainer((ox, oy, ox + W, oy + Hh))
    return cont, boxes


def _stock_fn():
    import pdfminer.layout as PL
    f = PL.LTLayoutContainer.__dict__["group_textboxes"]
    return getattr(f, "__forge_stock__", f)


def certificate(n_layouts: int = 200, seed: int = 20261207) -> CertResult:
    """Seeded fuzz: the replacement's tree equals stock's (PR 1309 ties) on random layouts of real pdfminer boxes
    (labels, grid, exact ties, overlaps and boxes outside the page, negative page origins, some vertical boxes),
    n = 2..160. The replacement is called directly (the guard is bypassed) so small layouts exercise it."""
    stock = _stock_fn()
    kinds = ("labels", "grid", "ties", "overlap", "labels_neg", "ties_neg", "overlap_neg")
    bad = []
    for t in range(n_layouts):
        kind = kinds[t % len(kinds)]
        n = 2 + (t * 37) % 159
        cont, boxes = make_layout(kind, n, seed + t, vertical_every=7 if t % 9 == 0 else 0)
        a = tree_signature(stock_with_seq_ties(stock, cont, None, boxes), boxes)
        b = tree_signature(replacement(cont, None, boxes), boxes)
        if a != b:
            bad.append((kind, n, seed + t))
    if bad:
        return CertResult(False, f"{len(bad)}/{n_layouts} layouts differ from stock (PR 1309 ties), first {bad[0]}")
    return CertResult(True, f"replacement tree == stock tree (PR 1309 ties) on {n_layouts}/{n_layouts} seeded layouts")


def bench_workloads():
    out = []
    for kind, n in (("grid", 1000), ("labels", 1000), ("grid", 1500)):
        cont, boxes = make_layout(kind, n, 7)
        out.append((f"{kind} layout, {n} real LTTextBoxHorizontal boxes", (cont, None, boxes), {}))
    cont, boxes = make_layout("labels", 200, 7)
    out.append(("falls back: 200 boxes (below the guard's 1,000)", (cont, None, boxes), {}))
    return out


VERIFY_QUOTE = (
    "Holds: site-packages untouched; the diff applies cleanly; 7 tests pass; identical tree and text on every real public PDF\n"
    "tried (the builder's subset + 47 new files + non-default LAParams) and in 4,800 more fuzz layouts against the real stock\n"
    "method; big end-to-end wins on dense IRS forms reproduce (f1120 35.2 -> 1.67 s, 21x; f990 17.7x; new f5471 18x)."
)

PATCH = Patch(
    id="pdfminer-textboxes",
    kind=SAME_ANSWER_FASTER,
    module="pdfminer.layout",
    qualname="LTLayoutContainer.group_textboxes",
    distribution="pdfminer.six",
    pins=PINS,
    pin_values=pin_values,
    guard=guard,
    replacement=replacement,
    certificate=certificate,
    equal=equal,
    claim=("On pages with at least 1,000 text boxes and finite coordinates up to 1e9, group_textboxes returns the "
           "same LTTextGroup tree as stock with the PR 1309 tie rule, without building the heap of all box pairs."),
    limits=("Identical to stock only under the PR 1309 tie rule (stock itself breaks exact ties by memory address, so "
            "raw stock may differ from itself and from this patch on pages with equal distances); opt-in for that "
            "reason. Pages with fewer than 1,000 boxes, any non-finite coordinate or any coordinate above 1e9 in "
            "size go to stock: the hostile check found the round-2 method 2-3x slower than stock on staircase "
            "layouts of 200-400 boxes, a crash on an infinite box and a different order with a 1e200 coordinate; a "
            "third round (RESULTS3.md, not yet written when this was built) is fixing those three gaps. Subclasses "
            "that override group_textboxes keep their own method; subclasses that inherit it get the patch."),
    cert_test="tests/test_patch_pdfminer_textboxes.py",
    verify_quote=VERIFY_QUOTE,
    verify_source="build record VERIFY2.md, not published (section Verdict)",
    opt_in=True,
    notes="Algorithm vendored from round 2 (r3/round2_patch/exact_pure.py) with INF = float('inf').",
    bench=bench_workloads,
    reference=stock_with_seq_ties,
)
