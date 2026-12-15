"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_csgraph_laplacian_function_form', 'library': 'scipy', 'function': "scipy.sparse.csgraph.laplacian(form='function') on a 1-D vector", 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'L(x) for a 1-D x returns a 3x3 array instead of the vector (D - A) x.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/csgraph/NOTES.md finding 1'}


def run(emit):
    import numpy as np
    from scipy.sparse import csgraph as cg
    A = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float); x = np.array([1., 2, 3])
    right = [sum((A[i].sum() if i == j else 0) * x[j] - A[i, j] * x[j] for j in range(3)) for i in range(3)]
    got = np.asarray(cg.laplacian(A, form='function')(x))
    ok = got.shape == (3,) and np.allclose(got, right)
    return dict(present=not ok, library_answer=got.tolist(), right_answer=[float(v) for v in right])
