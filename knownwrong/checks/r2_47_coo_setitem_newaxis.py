"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_47_coo_setitem_newaxis', 'library': 'scipy', 'function': 'scipy.sparse.coo_array.__setitem__ with None (a new axis) and an index list in the key', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A = coo_array(zeros(2)); A[None, [0, 1]] = 7.0 writes one cell, [7, 0]; numpy writes both, [7, 7].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'seeded search of n-D coo operations against numpy, 7 Dec 2026'}


def run(emit):
    import numpy as np, scipy.sparse as sp
    key = (None, [0, 1])
    R = np.zeros(2); R[key] = 7.0
    right = R.tolist()                                       # [7.0, 7.0]
    A = sp.coo_array(np.zeros(2))
    try:
        A[key] = 7.0
        if any(len(c) and (int(c.min()) < 0 or int(c.max()) >= n) for c, n in zip(A.coords, A.shape)):
            got = "coordinates outside the array"            # never made dense
        else:
            got = A.toarray().tolist()
    except Exception as e:                                   # a refusal writes nothing wrong: not this fault
        got = f"raises {type(e).__name__}"
    return dict(present=isinstance(got, str) and got.startswith("coordinates") or (isinstance(got, list) and got != right),
                library_answer=got, right_answer=right)
