"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_35_dia_add_mixed_dtype', 'library': 'scipy', 'function': 'scipy.sparse.dia_array + dia_array (int64 plus int16, different offsets)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'dia_array int64 [[100000,0],[0,0]] plus dia_array int16 with offsets 0 and 1 returns int16 and wraps 100001 to -31071; the right sum is 100001 in int64.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #35', 'upstream': ['https://github.com/scipy/scipy/issues/26567', 'https://github.com/scipy/scipy/pull/26582'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 3}


def run(emit):
    import numpy as np
    import scipy.sparse as sp

    def dense(data, offsets, n):
        # the dia definition: data[k][j] sits at row j - offset, column j; Python ints, no numpy arithmetic
        out = [[0] * n for _ in range(n)]
        for row, off in zip(data, offsets):
            for j, v in enumerate(row):
                i = j - off
                if 0 <= i < n and 0 <= j < n:
                    out[i][j] += int(v)
        return out
    da, oa = [[100000, 0]], [0]
    db, ob = [[1, 1], [2, 2]], [0, 1]
    x, y = dense(da, oa, 2), dense(db, ob, 2)
    right = [[x[i][j] + y[i][j] for j in range(2)] for i in range(2)]
    A = sp.dia_array((np.array(da, 'int64'), oa), shape=(2, 2))
    B = sp.dia_array((np.array(db, 'int16'), ob), shape=(2, 2))
    try:
        S = A + B
        got = S.toarray().tolist()
        ok = got == right and S.dtype == np.dtype('int64')   # int64 + int16 promotes to int64
        return dict(present=not ok, library_answer=dict(dtype=str(S.dtype), values=got), right_answer=dict(dtype='int64', values=right))
    except Exception as e:
        return dict(present=True, library_answer='raises ' + type(e).__name__, right_answer=right)
