"""Exact sub-quadratic text-box grouping for pdfminer.six, vendored from the checked work's
exact_pure.py (round 2, hostile check VERIFY2.md; build records, not published).
One change, the one round 3 made for the same reason: INF is float('inf') here, not pdfminer.utils.INF (2**31 - 1),
because distances and coordinates can lie beyond 2**31 (round 3 calls it _XINF). Pure Python."""
import heapq
import math
from typing import Sequence

Rect = tuple
INF = float("inf")



# --- exact sub-quadratic text-box grouping (same merge order as the all-pairs heap with sequence-number ties) ---
#
# The all-pairs heap merges, at every step, the pair with the smallest key (dist, seq1, seq2) whose union box holds no
# other live element (as Plane.find sees it); if every live pair is blocked it merges the smallest pair overall.
# A blocked pair stays blocked while both members live (a blocker only grows when merged), so a pair can only be
# merged if it was unblocked when its younger member was created. Each element therefore only needs to offer its
# partners that are unblocked at that moment. Those all lie in a window bounded by the nearest "solid" element in
# each of the four directions (a solid element is inside the page with x0, y0 >= 0, so Plane.find always sees it).
# When that window is large (more than _EXACT_MAX_VISITS index visits or _EXACT_MAX_CANDS candidates), the element
# falls back to a lazy stream of all its older partners in key order. Candidates are re-tested when popped.
# When no live pair is unblocked, a lazy heap of each element's nearest older partner gives the smallest pair.

_EXACT_MAX_VISITS = 1500
_EXACT_MAX_CANDS = 160
_EXACT_STREAM_BUF = 64


class _ExactIndex:
    """Bounding boxes of all elements (boxes, then groups), the Plane.find predicate, and a loose multi-level grid."""

    def __init__(self, bboxes: Sequence[Rect], page: Rect, gridsize: int) -> None:
        self.n = n = len(bboxes)
        self.X0 = [float(b[0]) for b in bboxes]
        self.Y0 = [float(b[1]) for b in bboxes]
        self.X1 = [float(b[2]) for b in bboxes]
        self.Y1 = [float(b[3]) for b in bboxes]
        self.A = [(self.X1[i] - self.X0[i]) * (self.Y1[i] - self.Y0[i]) for i in range(n)]
        self.page = page
        self.gridsize = gridsize
        self.alive = [True] * n
        self.CR = [self.crange(self.X0[i], self.Y0[i], self.X1[i], self.Y1[i]) for i in range(n)]
        self.S = [self.solid(i) for i in range(n)]
        px0, py0, px1, py1 = page
        self.GX0 = min([px0, *self.X0]) - 1.0
        self.GY0 = min([py0, *self.Y0]) - 1.0
        self.GX1 = max([px1, *self.X1]) + 1.0
        self.GY1 = max([py1, *self.Y1]) + 1.0
        sizes = sorted(max(self.X1[i] - self.X0[i], self.Y1[i] - self.Y0[i]) for i in range(n))
        self.base = max(sizes[len(sizes) // 2], 1e-3)
        ext = max(self.GX1 - self.GX0, self.GY1 - self.GY0)
        self.L = max(1, int(math.ceil(math.log2(max(ext / self.base, 1.0)))) + 1)
        self.cs = [self.base * (2.0**lv) for lv in range(self.L)]
        self.cells: list[dict[tuple[int, int], set[int]]] = [{} for _ in range(self.L)]
        self.big: set[int] = set()
        self.where: dict[int, tuple[int, tuple[int, int]] | None] = {}

    def crange(self, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int] | None:
        """The grid cells Plane would use for this box (clipped to the page), or None if Plane ignores it."""
        px0, py0, px1, py1 = self.page
        if x1 <= px0 or px1 <= x0 or y1 <= py0 or py1 <= y0:
            return None
        g = self.gridsize
        a, b = int(max(px0, x0)) // g, int(min(px1, x1) + g) // g - 1
        c, d = int(max(py0, y0)) // g, int(min(py1, y1) + g) // g - 1
        if b < a or d < c:
            return None
        return (a, b, c, d)

    def solid(self, i: int) -> bool:
        px0, py0, px1, py1 = self.page
        x0, y0, x1, y1 = self.X0[i], self.Y0[i], self.X1[i], self.Y1[i]
        return (
            px0 <= x0 and x1 <= px1 and py0 <= y0 and y1 <= py1
            and x1 > px0 and x0 < px1 and y1 > py0 and y0 < py1 and x0 >= 0 and y0 >= 0
        )

    def new_group(self, a: int, b: int) -> int:
        x0 = min(self.X0[a], self.X0[b])
        y0 = min(self.Y0[a], self.Y0[b])
        x1 = max(self.X1[a], self.X1[b])
        y1 = max(self.Y1[a], self.Y1[b])
        g = len(self.X0)
        self.X0.append(x0)
        self.Y0.append(y0)
        self.X1.append(x1)
        self.Y1.append(y1)
        self.A.append((x1 - x0) * (y1 - y0))
        self.alive.append(True)
        self.CR.append(self.crange(x0, y0, x1, y1))
        self.S.append(self.solid(g))
        return g

    def key(self, e: int, o: int) -> tuple[float, int, int]:
        """The heap key of the pair, as the all-pairs heap holds it: (dist, seq1, seq2)."""
        if e < self.n and o < self.n:
            k1, k2 = (o, e) if o < e else (e, o)
        else:
            k1, k2 = (e, o) if e > o else (o, e)
        X0, Y0, X1, Y1, A = self.X0, self.Y0, self.X1, self.Y1, self.A
        d = (
            (max(X1[k1], X1[k2]) - min(X0[k1], X0[k2])) * (max(Y1[k1], Y1[k2]) - min(Y0[k1], Y0[k2]))
            - A[k1]
            - A[k2]
        )
        return d, k1, k2

    def add(self, o: int) -> None:
        s = max(self.X1[o] - self.X0[o], self.Y1[o] - self.Y0[o])
        lv = 0 if s <= self.base else int(math.ceil(math.log2(s / self.base)))
        while lv < self.L and s > self.cs[lv]:
            lv += 1
        if lv >= self.L:
            self.big.add(o)
            self.where[o] = None
            return
        cs = self.cs[lv]
        k = (math.floor(self.X0[o] / cs), math.floor(self.Y0[o] / cs))
        self.cells[lv].setdefault(k, set()).add(o)
        self.where[o] = (lv, k)

    def remove(self, o: int) -> None:
        w = self.where.pop(o)
        if w is None:
            self.big.discard(o)
            return
        lv, k = w
        c = self.cells[lv][k]
        c.discard(o)
        if not c:
            del self.cells[lv][k]

    def query(self, qx0: float, qy0: float, qx1: float, qy1: float, budget: float = INF) -> list[int] | None:
        """Live elements whose closed box meets the closed query box; None when more than `budget` are visited."""
        X0, Y0, X1, Y1 = self.X0, self.Y0, self.X1, self.Y1
        qx0 = max(qx0, self.GX0)
        qy0 = max(qy0, self.GY0)
        qx1 = min(qx1, self.GX1)
        qy1 = min(qy1, self.GY1)
        out = [o for o in self.big if X0[o] <= qx1 and X1[o] >= qx0 and Y0[o] <= qy1 and Y1[o] >= qy0]
        vis = len(self.big)
        for lv in range(self.L):
            cells = self.cells[lv]
            if not cells:
                continue
            cs = self.cs[lv]
            a, b = math.floor(qx0 / cs) - 2, math.floor(qx1 / cs) + 1
            c, d = math.floor(qy0 / cs) - 2, math.floor(qy1 / cs) + 1
            if (b - a + 1) * (d - c + 1) > len(cells):
                vis += len(cells) >> 2
                found = [v for k, v in cells.items() if a <= k[0] <= b and c <= k[1] <= d]
            else:
                vis += ((b - a + 1) * (d - c + 1)) >> 2
                found = [cells[k] for k in ((i, j) for j in range(c, d + 1) for i in range(a, b + 1)) if k in cells]
            for cell in found:
                vis += len(cell)
                if vis > budget:
                    return None
                for o in cell:
                    if X0[o] <= qx1 and X1[o] >= qx0 and Y0[o] <= qy1 and Y1[o] >= qy0:
                        out.append(o)
        return out

    def found(self, o: int, x0: float, y0: float, x1: float, y1: float, cu: tuple[int, int, int, int]) -> bool:
        """o in Plane.find((x0, y0, x1, y1)), where cu = self.crange of that box."""
        if self.X1[o] <= x0 or x1 <= self.X0[o] or self.Y1[o] <= y0 or y1 <= self.Y0[o]:
            return False
        co = self.CR[o]
        return co is not None and co[0] <= cu[1] and cu[0] <= co[1] and co[2] <= cu[3] and cu[2] <= co[3]

    def blocked(self, a: int, b: int) -> bool:
        """isany(a, b) of the all-pairs version is not empty."""
        x0 = min(self.X0[a], self.X0[b])
        y0 = min(self.Y0[a], self.Y0[b])
        x1 = max(self.X1[a], self.X1[b])
        y1 = max(self.Y1[a], self.Y1[b])
        cu = self.crange(x0, y0, x1, y1)
        if cu is None:
            return False
        hits = self.query(x0, y0, x1, y1)
        assert hits is not None
        return any(o != a and o != b and self.found(o, x0, y0, x1, y1, cu) for o in hits)


def _exact_window(ix: _ExactIndex, e: int) -> list[int] | None:
    """Live elements o that may form a pair (e, o) with an empty union now; None if the window is too large."""
    X0, Y0, X1, Y1, S = ix.X0, ix.Y0, ix.X1, ix.Y1, ix.S
    x0, y0, x1, y1 = X0[e], Y0[e], X1[e], Y1[e]
    budget = _EXACT_MAX_VISITS
    cu = ix.CR[e]
    if cu is not None:
        r = ix.query(x0, y0, x1, y1, budget)
        if r is None:
            return None
        over = [o for o in r if o != e and ix.found(o, x0, y0, x1, y1, cu)]
        if len(over) >= 2:  # each overlapper blocks every pair of e but its own
            return []
        if len(over) == 1:
            return over
    limits = []
    for side in range(4):
        reach = 2.0 * ix.base
        while True:
            if side == 0:
                r = ix.query(x1, y0, x1 + reach, y1, budget)
                hit = None if r is None else [X0[c] for c in r if c != e and S[c] and Y0[c] < y1 and Y1[c] > y0 and X1[c] > x1]
                end = INF if x1 + reach >= ix.GX1 else None
                pick = min
            elif side == 1:
                r = ix.query(x0 - reach, y0, x0, y1, budget)
                hit = None if r is None else [X1[c] for c in r if c != e and S[c] and Y0[c] < y1 and Y1[c] > y0 and X0[c] < x0]
                end = -INF if x0 - reach <= ix.GX0 else None
                pick = max
            elif side == 2:
                r = ix.query(x0, y1, x1, y1 + reach, budget)
                hit = None if r is None else [Y0[c] for c in r if c != e and S[c] and X0[c] < x1 and X1[c] > x0 and Y1[c] > y1]
                end = INF if y1 + reach >= ix.GY1 else None
                pick = min
            else:
                r = ix.query(x0, y0 - reach, x1, y0, budget)
                hit = None if r is None else [Y1[c] for c in r if c != e and S[c] and X0[c] < x1 and X1[c] > x0 and Y0[c] < y0]
                end = -INF if y0 - reach <= ix.GY0 else None
                pick = max
            if hit is None:
                return None
            budget -= len(r)
            if hit:
                limits.append(pick(hit))
                break
            if end is not None:
                limits.append(end)
                break
            reach *= 2.0
    xr, xl, yu, yd = limits
    r = ix.query(xl, yd, xr, yu, budget)
    if r is None or len(r) > _EXACT_MAX_CANDS:
        return None
    return r


def _group_textboxes_exact(bboxes: Sequence[Rect], page: Rect, gridsize: int = 50) -> list[tuple[int, int]]:
    """The merge sequence [(seq1, seq2), ...] of the all-pairs heap with sequence-number ties (boxes 0..n-1, then
    groups n, n+1, ... in creation order)."""
    ix = _ExactIndex(bboxes, page, gridsize)
    n = ix.n
    alive = ix.alive
    heap: list[tuple[float, int, int, int, int, int]] = []  # (dist, seq1, seq2, owner, partner, is_stream)
    buf: dict[int, list[tuple[float, int]]] = {}

    def fill(e: int, cd: float, co: int) -> list[tuple[float, int]]:
        cand = []
        for o in range(e):
            if alive[o]:
                d = ix.key(e, o)[0]
                if d > cd or (d == cd and o > co):
                    cand.append((d, o))
        best = heapq.nsmallest(_EXACT_STREAM_BUF, cand)
        best.reverse()
        return best

    def push_next(e: int, cd: float, co: int) -> None:
        b = buf.get(e)
        while True:
            if not b:
                b = fill(e, cd, co)
                buf[e] = b
                if not b:
                    del buf[e]
                    return
            cd, co = b.pop()
            if alive[co]:
                break
        k = ix.key(e, co)
        heapq.heappush(heap, (cd, k[1], k[2], e, co, 1))

    def start(e: int) -> None:
        w = _exact_window(ix, e)
        if w is None:
            push_next(e, -INF, -1)
            return
        for o in w:
            if o < e and alive[o]:
                k = ix.key(e, o)
                heapq.heappush(heap, (k[0], k[1], k[2], e, o, 0))

    # nearest older partner of each element, for the step where every live pair is blocked
    glob = (ix.GX1 - ix.GX0) * (ix.GY1 - ix.GY0)
    slack_area = 1e-12 * glob
    slack_len = 1e-9 * max(ix.GX1 - ix.GX0, ix.GY1 - ix.GY0)

    def nearest(e: int) -> tuple[float, int, int, int] | None:
        t = 0.25 * ix.base * ix.base
        w = ix.X1[e] - ix.X0[e]
        h = ix.Y1[e] - ix.Y0[e]
        while True:
            tm = t * (1 + 1e-9) + slack_area  # covers rounding in the computed dist
            ex = tm / h * (1 + 1e-9) + slack_len if h > 0 else INF
            ey = tm / w * (1 + 1e-9) + slack_len if w > 0 else INF
            qx0, qx1 = ix.X0[e] - ex, ix.X1[e] + ex
            qy0, qy1 = ix.Y0[e] - ey, ix.Y1[e] + ey
            full = qx0 <= ix.GX0 and qy0 <= ix.GY0 and qx1 >= ix.GX1 and qy1 >= ix.GY1
            best = None
            r = ix.query(qx0, qy0, qx1, qy1)
            assert r is not None
            for o in r:
                if o < e and alive[o]:
                    k = ix.key(e, o)
                    if (full or k[0] <= t) and (best is None or k < best[:3]):
                        best = (k[0], k[1], k[2], o)
            if best is not None or full:
                return best
            t *= 4.0

    nn: list[tuple[float, int, int, int, int]] = []  # (dist, seq1, seq2, owner, partner); -1 partner = unknown

    for e in range(n):
        ix.add(e)
    for e in range(n):
        start(e)
        heapq.heappush(nn, (-INF, 0, 0, e, -1))
    merges = []
    for _ in range(n - 1):
        pair = None
        while heap:
            d, k1, k2, e, o, is_stream = heapq.heappop(heap)
            if not alive[e]:
                continue
            if not alive[o] or ix.blocked(k1, k2):
                if is_stream:
                    push_next(e, d, o)
                continue
            pair = (k1, k2)
            break
        while pair is None:  # every live pair is blocked: merge the smallest pair overall
            d, k1, k2, e, o = heapq.heappop(nn)
            if not alive[e]:
                continue
            if o >= 0 and alive[o] and d != -INF:
                pair = (k1, k2)
                break
            c = nearest(e)
            if c is not None:
                heapq.heappush(nn, (c[0], c[1], c[2], e, c[3]))
        a, b = pair
        merges.append(pair)
        alive[a] = alive[b] = False
        buf.pop(a, None)
        buf.pop(b, None)
        ix.remove(a)
        ix.remove(b)
        g = ix.new_group(a, b)
        ix.add(g)
        start(g)
        heapq.heappush(nn, (-INF, 0, 0, g, -1))
    return merges

