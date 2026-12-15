"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_01_pca_covariance_eigh', 'library': 'sklearn', 'function': 'sklearn.decomposition.PCA() (auto -> covariance_eigh)', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'Data with a 1e8 mean offset loses the second component: explained_variance_ ~[6.2, 0] instead of ~[8.7, 0.94].', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #01'}


def run(emit):
    import numpy as np
    from fractions import Fraction as Fr
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2)) * [3, 1] + 1e8
    got = PCA().fit(X).explained_variance_
    n = len(X)
    cols = [[Fr(float(v)) for v in X[:, j]] for j in range(2)]
    mu = [sum(c) / n for c in cols]
    c = [[sum((cols[i][k] - mu[i]) * (cols[j][k] - mu[j]) for k in range(n)) / (n - 1) for j in range(2)] for i in range(2)]
    a, b, d = float(c[0][0]), float(c[0][1]), float(c[1][1])     # exact covariance, then 2x2 eigenvalues
    m, r = (a + d) / 2, ((a - d) ** 2 / 4 + b * b) ** 0.5
    right = [m + r, m - r]
    err = max(abs(g - t) / t for g, t in zip(got, right))
    return dict(present=err > 1e-3, library_answer=[float(v) for v in got], right_answer=right)
