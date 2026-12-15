"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_45_coo_setitem_coords_outside', 'library': 'scipy', 'function': 'scipy.sparse.coo_array.__setitem__ with a slice, an index list, a slice and an integer (4 or more axes)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A = coo_array of shape (2,3,2,2); A[:, [0,1,2], :, 1] = 5.0 stores coordinate 2 on the first axis, which has length 2; numpy puts the twelve values inside the array.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'side finding of the seventh core check, 7 Dec 2026'}


def run(emit):
    # Only A.coords is read. Nothing here turns A into a dense array or hands it to compiled code:
    # with a coordinate outside the shape that can write outside the array's memory.
    import numpy as np, scipy.sparse as sp
    key = (slice(None), [0, 1, 2], slice(None), 1)
    R = np.zeros((2, 3, 2, 2)); R[key] = 5.0
    right = [int(i.max()) for i in np.nonzero(R)]            # the largest coordinate on each axis: [1, 2, 1, 1]
    A = sp.coo_array(np.zeros((2, 3, 2, 2)))
    try:
        A[key] = 5.0
        got = [int(c.max()) if len(c) else -1 for c in A.coords]
    except Exception as e:                                   # a refusal stores nothing: not this fault
        got = f"raises {type(e).__name__}"
    outside = isinstance(got, list) and any(g >= n for g, n in zip(got, A.shape))
    return dict(present=outside, library_answer=got, right_answer=right)
