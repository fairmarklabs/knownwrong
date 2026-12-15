"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_44_pca_arpack_constant', 'library': 'sklearn', 'function': "PCA(svd_solver='arpack') and NearestCentroid on constant X", 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'PCA arpack on an all-ones matrix raises ArpackError; the right answer is explained variance 0.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #44'}


def run(emit):
    import numpy as np
    from sklearn.decomposition import PCA
    X = np.ones((4, 3))
    right = [0.0]                             # centred X is all zeros: every variance is 0
    try:
        got = PCA(n_components=1, svd_solver='arpack').fit(X).explained_variance_.tolist()
    except Exception as e:
        got = f"raises {type(e).__name__}"
    return dict(present=got != right, library_answer=got, right_answer=right)
