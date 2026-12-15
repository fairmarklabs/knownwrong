"""Exact optimal leaf ordering, vendored unchanged from the checked work's
olo_core.py (a build record, not published; functions _square, path_cost, brute_orders, brute_opt, _minplus,
olo_exact). Hostile check: build record VERIFY.md. Needs numpy and scipy (leaves_list, squareform)."""
import numpy as np
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import leaves_list


def _square(y):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        return squareform(y, checks=False)
    return y


def path_cost(order, D):
    order = np.asarray(order)
    return float(D[order[:-1], order[1:]].sum())


# ----------------------------------------------------------------------------
# brute force: every tree-consistent order = one flip choice per internal node
# ----------------------------------------------------------------------------
def brute_orders(Z):
    n = Z.shape[0] + 1
    orders = {i: np.array([[i]], dtype=np.int32) for i in range(n)}
    for i in range(n - 1):
        a, b = orders.pop(int(Z[i, 0])), orders.pop(int(Z[i, 1]))
        A = np.repeat(a, len(b), axis=0)
        B = np.tile(b, (len(a), 1))
        orders[n + i] = np.vstack([np.hstack([A, B]), np.hstack([B, A])])
    return orders[2 * n - 2]


def brute_opt(Z, D):
    O = brute_orders(Z)
    c = D[O[:, :-1], O[:, 1:]].sum(axis=1)
    return float(c.min())


def _minplus(A, B):
    """C[i,j] = min_t A[i,t] + B[t,j]; loops over the smallest of the three dimensions."""
    a, b = A.shape; c = B.shape[1]
    if b <= a and b <= c:
        C = A[:, 0:1] + B[0:1, :]
        tmp = np.empty((a, c))
        for t in range(1, b):
            np.add(A[:, t:t + 1], B[t:t + 1, :], out=tmp)
            np.minimum(C, tmp, out=C)
        return C
    if a <= c:
        C = np.empty((a, c))
        tmp = np.empty((b, c))
        for i in range(a):
            np.add(A[i][:, None], B, out=tmp)
            tmp.min(axis=0, out=C[i])
        return C
    C = np.empty((c, a))
    At = np.ascontiguousarray(A)
    tmp = np.empty((a, b))
    for j in range(c):
        np.add(At, B[:, j][None, :], out=tmp)
        tmp.min(axis=1, out=C[j])
    return C.T


def olo_exact(Z, y, return_cost=False, root_trick=True):
    """Exact optimal leaf ordering (Bar-Joseph, Gifford, Jaakkola 2001), float64.

    Works in leaf positions of scipy's current leaves_list, so every cluster is a range
    [lo, hi).  Matrix S (n x n): for a node V = (L, R) with L before R,
        S[u, w] (u in L, w in R)  = best cost of an order of V that starts at u, ends at w
        S[w, u]                   = T[u, w] = min_m S[u, m] + D[m, w]   (helper, m opposite u in L)
    so both triangles are used and no argmin tables are kept; the backtrack recomputes the
    two argmins per node (O(n^2) total)."""
    Z = np.asarray(Z, dtype=np.float64)
    D0 = _square(y)
    n = Z.shape[0] + 1
    leaves = leaves_list(Z)
    D = np.ascontiguousarray(D0[np.ix_(leaves, leaves)])
    del D0
    pos = np.empty(n, dtype=np.int64); pos[leaves] = np.arange(n)
    lo = np.empty(2 * n - 1, dtype=np.int64); hi = np.empty(2 * n - 1, dtype=np.int64)
    lo[:n] = pos; hi[:n] = pos + 1
    ch = Z[:, :2].astype(np.int64)
    for i in range(n - 1):
        lo[n + i] = lo[ch[i, 0]]; hi[n + i] = hi[ch[i, 1]]
    S = np.zeros((n, n))

    def parts(v):
        """list of (end-range, opposite-range) for node v."""
        if v < n:
            return [((lo[v], hi[v]), (lo[v], hi[v]))]
        a, b = ch[v - n]
        ra, rb = (lo[a], hi[a]), (lo[b], hi[b])
        return [(ra, rb), (rb, ra)]

    def block(r1, r2):  # end-to-end values inside a child (upper triangle of S)
        (a0, a1), (b0, b1) = r1, r2
        if a0 == b0:                      # singleton: S[u,u] = 0
            return np.zeros((1, 1))
        return S[a0:a1, b0:b1] if a0 < b0 else S[b0:b1, a0:a1].T

    last = n - 2 if (root_trick and n > 2) else n - 1
    for i in range(last):
        L, R = ch[i]
        rL0, rL1, rR0, rR1 = lo[L], hi[L], lo[R], hi[R]
        # T[u, k] for u in L, k in R, stored at S[k, u]
        for (ue, mo) in parts(L):
            Suv = block(ue, mo)                          # |u| x |m|
            Dmk = D[mo[0]:mo[1], rR0:rR1]                # |m| x |R|
            S[rR0:rR1, ue[0]:ue[1]] = _minplus(Suv, Dmk).T
        # S[u, w] = min_k T[u, k] + S[k, w], k opposite w in R
        for (we, ko) in parts(R):
            T = S[ko[0]:ko[1], rL0:rL1].T                # |L| x |k|
            Skw = block(ko, we)                          # |k| x |w|
            S[rL0:rL1, we[0]:we[1]] = _minplus(T, Skw)
    root = n - 2
    L, R = ch[root]
    flip = np.zeros(n - 1, dtype=bool)
    if last == n - 2:
        # root trick (as in R seriation): the root's order is [L ... u][w ... R]; only the two
        # inner ends u, w meet, so best = min_{u,w} endL[u] + D[u,w] + endR[w]  (O(n^2))
        def ends(V):
            if V < n:
                return np.zeros(1), np.array([lo[V]])
            val = np.empty(hi[V] - lo[V]); arg = np.empty(hi[V] - lo[V], dtype=np.int64)
            for (ue, mo) in parts(V):
                b = block(ue, mo)
                val[ue[0] - lo[V]:ue[1] - lo[V]] = b.min(axis=1)
                arg[ue[0] - lo[V]:ue[1] - lo[V]] = mo[0] + b.argmin(axis=1)
            return val, arg
        eL, aL = ends(L); eR, aR = ends(R)
        tot = eL[:, None] + D[lo[L]:hi[L], lo[R]:hi[R]] + eR[None, :]
        iu, iw = np.unravel_index(np.argmin(tot), tot.shape)
        best = float(tot[iu, iw])
        u, w = lo[L] + iu, lo[R] + iw
        stack = []
        if L >= n: stack.append((L - n, int(aL[iu]), int(u)))   # L runs from m* to u
        if R >= n: stack.append((R - n, int(w), int(aR[iw])))   # R runs from w to k*
    else:
        blk = S[lo[L]:hi[L], lo[R]:hi[R]]
        u, w = np.unravel_index(np.argmin(blk), blk.shape)
        best = float(blk[u, w]); u += lo[L]; w += lo[R]
        stack = [(root, u, w)]          # node, left end, right end (positions)
    # top-down backtrack
    while stack:
        i, a, b = stack.pop()       # order of node i runs from leaf a to leaf b
        L, R = ch[i]
        if lo[L] <= a < hi[L]:
            u, w, fl = a, b, False
        else:
            u, w, fl = b, a, True   # the node is laid out R first: flip it
        flip[i] = fl
        # k opposite w in R, minimising T[u,k] + S[k,w]
        if R < n:
            k = w
        else:
            ko = [p for p in parts(R) if p[0][0] <= w < p[0][1]][0][1]
            cand = np.arange(ko[0], ko[1])
            vals = S[cand, u] + (S[cand, w] if cand[0] < w else S[w, cand])
            k = int(cand[np.argmin(vals)])
        if L < n:
            m = u
        else:
            mo = [p for p in parts(L) if p[0][0] <= u < p[0][1]][0][1]
            cand = np.arange(mo[0], mo[1])
            vals = (S[u, cand] if u < cand[0] else S[cand, u]) + D[cand, k]
            m = int(cand[np.argmin(vals)])
        # final layout of node i: [L from u to m][R from k to w], or its mirror if flipped
        if L >= n:
            stack.append((L - n, u, m) if not fl else (L - n, m, u))
        if R >= n:
            stack.append((R - n, k, w) if not fl else (R - n, w, k))
    out = Z.copy()
    out[flip, 0], out[flip, 1] = Z[flip, 1], Z[flip, 0]
    if return_cost:
        return out, best
    return out
