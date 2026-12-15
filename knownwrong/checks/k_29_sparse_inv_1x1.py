"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_29_sparse_inv_1x1', 'library': 'scipy', 'function': 'scipy.sparse.linalg.inv, 1x1 input', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'inv(csc_array([[2.]])) returns a dense ndarray of shape (1,); the documented result is a sparse (1, 1) array holding 0.5.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #29', 'upstream': ['https://github.com/scipy/scipy/issues/5551', 'https://github.com/scipy/scipy/pull/26800'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 1}


def run(emit):
    import scipy.sparse as sp
    from scipy.sparse.linalg import inv
    r = inv(sp.csc_array([[2.]]))
    ok = sp.issparse(r) and tuple(r.shape) == (1, 1)
    if ok:
        ok = float(r.toarray()[0, 0]) == 0.5     # 1 / 2
    return dict(present=not ok, library_answer=type(r).__name__ + str(tuple(r.shape)), right_answer='sparse (1, 1) holding 0.5')
