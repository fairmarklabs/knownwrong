"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_spatial_convexhull_incremental', 'library': 'scipy', 'function': 'scipy.spatial.ConvexHull(incremental=True).add_points', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'After add_points the hull volume is 0.667; the hull of the 4 points has area 1.0.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/spatial/NOTES.md finding 2'}


def run(emit):
    from fractions import Fraction as Fr
    from scipy.spatial import ConvexHull
    P = [[-1, 0], [0, 0], [2, 1]]; Q = [[-2, -1]]
    h = ConvexHull(P, incremental=True); h.add_points(Q); got = float(h.volume); h.close()
    pts = sorted(map(tuple, P + Q))
    cross = lambda o, a, b: (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, up = [], []
    for p in pts:                              # monotone chain, exact integers
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    hull = lo[:-1] + up[:-1]
    right = float(abs(Fr(sum(hull[i][0]*hull[i-1][1] - hull[i-1][0]*hull[i][1] for i in range(len(hull))), 2)))
    return dict(present=abs(got - right) > 1e-12, library_answer=got, right_answer=right)
