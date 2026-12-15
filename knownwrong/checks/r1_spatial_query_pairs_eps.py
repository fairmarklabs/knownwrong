"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_spatial_query_pairs_eps', 'library': 'scipy', 'function': 'scipy.spatial.cKDTree.query_pairs(eps > 0, p != 2)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'With r = 0.5, eps = 0.5, p = 1 a pair at L1 distance 3.6 is reported; the bound is r(1+eps) = 0.75.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/spatial/NOTES.md finding 1'}


def run(emit):
    import numpy as np
    from scipy.spatial import cKDTree
    X = np.array([[0.0, 0.0], [0.6, 3.0]])
    got = sorted(cKDTree(X).query_pairs(0.5, p=1, eps=0.5))
    d = abs(0.6 - 0.0) + abs(3.0 - 0.0)
    right = [(0, 1)] if d <= 0.5 * 1.5 else []      # pairs beyond r(1+eps) must never be reported
    return dict(present=[tuple(p) for p in got] != right, library_answer=got, right_answer=right)
