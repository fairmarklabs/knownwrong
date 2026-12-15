"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_22_dok_setitem_repeat', 'library': 'scipy', 'function': 'scipy.sparse.dok_array.__setitem__, repeated fancy index, value 0', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A[:, [1, 1]] = 0 on a dok_array raises KeyError; numpy gives [[0,0,0],[1,0,0]].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #22'}


def run(emit):
    import numpy as np, scipy.sparse as sp
    D = np.array([[0, 5, 0], [1, 0, 0]])
    R = D.copy(); R[:, [1, 1]] = 0
    right = R.tolist()
    try:
        A = sp.dok_array(D); A[:, [1, 1]] = 0; got = A.toarray().tolist()
    except Exception as e:
        got = f"raises {type(e).__name__}: {e}"
    return dict(present=got != right, library_answer=got, right_answer=right)
