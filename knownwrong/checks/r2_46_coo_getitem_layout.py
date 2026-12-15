"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_46_coo_getitem_layout', 'library': 'scipy', 'function': 'scipy.sparse.coo_array.__getitem__ with a slice, an index list, a slice and an integer (4 or more axes)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A = coo_array of shape (2,3,2,2); A[:, [0,1,2], :, 1] raises ValueError (axis 0 index 2 exceeds matrix dimension 2); numpy returns the (3,2,2) block.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'seeded search of n-D coo operations against numpy, 7 Dec 2026'}


def run(emit):
    import numpy as np, scipy.sparse as sp
    D = np.arange(1.0, 25.0).reshape(2, 3, 2, 2)
    key = (slice(None), [0, 1, 2], slice(None), 1)
    right = D[key].tolist()                                  # numpy's block, shape (3, 2, 2)
    try:
        R = sp.coo_array(D)[key]
        if any(len(c) and (int(c.min()) < 0 or int(c.max()) >= n) for c, n in zip(R.coords, R.shape)):
            got = "coordinates outside the result's shape"   # never made dense
        else:
            got = R.toarray().tolist()
    except Exception as e:
        got = f"raises {type(e).__name__}"
    return dict(present=got != right, library_answer=got, right_answer=right)
