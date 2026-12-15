"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_30_davies_bouldin_same_centroid', 'library': 'sklearn', 'function': 'sklearn.metrics.davies_bouldin_score', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'Two spread clusters with the same centroid score 0.0 (perfectly separated); by the formula the ratio is 2/0 = inf.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #30'}


def run(emit):
    import math
    import numpy as np
    from sklearn.metrics import davies_bouldin_score
    X = np.array([[-1.], [1.], [-1.], [1.]]); lab = np.array([0, 0, 1, 1])
    got = float(davies_bouldin_score(X, lab))
    ks = sorted(set(lab)); c = {k: X[lab == k].mean(0) for k in ks}
    s = {k: float(np.mean(np.linalg.norm(X[lab == k] - c[k], axis=1))) for k in ks}
    def ratio(i, j):
        d = float(np.linalg.norm(c[i] - c[j]))
        return (s[i] + s[j]) / d if d > 0 else math.inf
    right = float(np.mean([max(ratio(i, j) for j in ks if j != i) for i in ks]))
    return dict(present=got != right, library_answer=got, right_answer=right)
