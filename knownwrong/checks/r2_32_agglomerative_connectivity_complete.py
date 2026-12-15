"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_32_agglomerative_connectivity_complete', 'library': 'sklearn', 'function': "sklearn AgglomerativeClustering(linkage='complete', connectivity=...)", 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'With a 1-NN connectivity graph, complete linkage merges the wrong pair: {0,1,3},{2} instead of {1,2,3},{0}.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #32'}


def run(emit):
    import itertools
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.neighbors import kneighbors_graph
    X = np.array([[-1.2974, -1.9382], [-1.0491, 1.1466], [1.0681, 0.3320], [-0.8022, -0.1308]])
    A = kneighbors_graph(X, 1, include_self=False); A = A.maximum(A.T)
    got = AgglomerativeClustering(2, linkage='complete', connectivity=A).fit(X).labels_
    E = A.toarray() > 0
    cl = [{i} for i in range(len(X))]
    D = lambda a, b: max(float(np.linalg.norm(X[i] - X[j])) for i in a for j in b)
    while len(cl) > 2:                       # brute force: complete linkage over connected cluster pairs only
        best = min((D(a, b), ia, ib) for (ia, a), (ib, b) in itertools.combinations(enumerate(cl), 2)
                   if any(E[i, j] for i in a for j in b))
        _, ia, ib = best
        cl = [c for k, c in enumerate(cl) if k not in (ia, ib)] + [cl[ia] | cl[ib]]
    right = sorted(sorted(c) for c in cl)
    gotp = sorted(sorted(int(i) for i in np.where(got == k)[0]) for k in set(got))
    return dict(present=gotp != right, library_answer=gotp, right_answer=right)
