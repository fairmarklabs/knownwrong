"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_37_coo_vector_matmul_shape', 'library': 'scipy', 'function': 'scipy.sparse.coo_array @ 1-D vector when the array has shape (1,n) or (m,1)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'For coo_array A of shape (2,1), v @ A and A.T @ v with v of length 2 return a 0-d scalar; the right result is a vector of shape (1,) holding [3].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #37', 'upstream': ['https://github.com/scipy/scipy/issues/26856'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import numpy as np
    import scipy.sparse as sp
    col, v = [2, 3], [0, 1]
    right = [sum(x * y for x, y in zip(v, col))]   # the single entry of v @ A is the dot product; the shape is (1,)
    A = sp.coo_array(np.array([[2], [3]]))
    r1 = np.arange(2) @ A
    r2 = A.T @ np.arange(2)
    shapes = [tuple(np.shape(r1)), tuple(np.shape(r2))]
    ok = all(s == (1,) for s in shapes) and np.ravel(r1).tolist() == right and np.ravel(r2).tolist() == right
    return dict(present=not ok, library_answer=dict(shapes=shapes), right_answer=dict(shape=(1,), values=right))
