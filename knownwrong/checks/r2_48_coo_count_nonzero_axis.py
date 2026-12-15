"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_48_coo_count_nonzero_axis', 'library': 'scipy', 'function': 'scipy.sparse.coo_array.count_nonzero(axis=...) on an array of 3 or more axes', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'coo_array(ones((2,3,4))).count_nonzero(axis=1) returns [12, 12]; the right answer is a (2,4) table of 3s.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'seeded search of n-D coo operations against numpy, 7 Dec 2026'}


def run(emit):
    import numpy as np, scipy.sparse as sp
    D = np.ones((2, 3, 4))
    right = [[sum(1 for j in range(3) if D[i, j, k] != 0) for k in range(4)] for i in range(2)]   # counted by hand
    try:
        got = np.asarray(sp.coo_array(D).count_nonzero(axis=1)).tolist()
    except Exception as e:                                   # a refusal is not a wrong count
        got = f"raises {type(e).__name__}"
    return dict(present=isinstance(got, list) and got != right, library_answer=got, right_answer=right)
