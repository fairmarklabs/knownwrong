"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_cluster_kmeans2_crash', 'library': 'scipy', 'function': "scipy.cluster.vq.kmeans2(minit='random') on collinear data", 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'kmeans2 of 3 collinear 2-D points with k=2 raises LinAlgError (singular covariance) on valid input.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/cluster/NOTES.md F4'}


def run(emit):
    import itertools
    import numpy as np
    from scipy.cluster.vq import kmeans2
    X = np.array([[0., 0], [1, 1], [2, 2]])
    best = min(sum(((X[list(g)] - X[list(g)].mean(0)) ** 2).sum() for g in (s, tuple(set(range(3)) - set(s))))
               for r in (1,) for s in itertools.combinations(range(3), r))     # brute-force best 2-means
    try:
        c, lab = kmeans2(X, 2, seed=0); got = dict(labels=lab.tolist()); present = False
    except Exception as e:
        got, present = f"raises {type(e).__name__}", True
    return dict(present=present, library_answer=got, right_answer=f"a 2-clustering (best inertia {best})")
