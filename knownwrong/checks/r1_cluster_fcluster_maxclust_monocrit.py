"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_cluster_fcluster_maxclust_monocrit', 'library': 'scipy', 'function': "scipy.cluster.hierarchy.fcluster(criterion='maxclust_monocrit')", 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'With monocrit = maxinconsts and t = 3, fcluster returns 1 cluster; the least threshold allows 3 clusters.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/cluster/NOTES.md F1'}


def run(emit):
    import numpy as np, scipy.cluster.hierarchy as H
    X = np.array([[-2.], [-3.], [1.], [-3.], [0.], [6.]])
    Z = H.linkage(X, 'average'); MI = H.maxinconsts(Z, H.inconsistent(Z, 2))
    t = 3
    got = len(set(H.fcluster(Z, t, 'maxclust_monocrit', monocrit=MI)))
    n = len(X)
    def count(r):                             # flat clusters: maximal nodes whose monocrit <= r, rest singletons
        covered, k = set(), 0
        for i in range(n - 2, -1, -1):
            if n + i in covered:
                continue
            if MI[i] <= r:
                k += 1
                stack = [n + i]
                while stack:
                    v = stack.pop(); covered.add(v)
                    if v >= n:
                        stack += [int(Z[v - n, 0]), int(Z[v - n, 1])]
        return k + sum(1 for j in range(n) if j not in covered)
    r = min(v for v in sorted(set(MI.tolist())) if count(v) <= t)   # least threshold with at most t clusters
    right = count(r)
    return dict(present=got != right, library_answer=got, right_answer=right)
