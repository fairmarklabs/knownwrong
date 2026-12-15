"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_53_cut_tree_centroid_inversion', 'library': 'scipy', 'function': 'scipy.cluster.hierarchy.cut_tree(Z, n_clusters=k) on centroid linkage with an inversion', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'cut_tree(centroid linkage of [[0,0],[0,4],[3,2]], n_clusters=2) returns one cluster [0,0,0]; applying the first merge gives the two clusters {0,2} and {1}.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #53', 'upstream': ['https://github.com/scipy/scipy/issues/7977', 'https://github.com/scipy/scipy/pull/26662'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 2}


def run(emit):
    import numpy as np
    import scipy.cluster.hierarchy as H
    X = np.array([[0., 0], [0, 4], [3, 2]])
    Z = H.linkage(X, 'centroid')
    n, k = 3, 2
    parent = list(range(2 * n - 1))   # apply the first n-k merges of Z in row order (the definition of the tree cut)

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for r in range(n - k):
        parent[find(int(Z[r, 0]))] = n + r
        parent[find(int(Z[r, 1]))] = n + r
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    right = sorted(groups.values())
    lab = H.cut_tree(Z, n_clusters=k).ravel().tolist()
    g2 = {}
    for i, l in enumerate(lab):
        g2.setdefault(l, []).append(i)
    got = sorted(g2.values())
    return dict(present=got != right, library_answer=lab, right_answer=right)
