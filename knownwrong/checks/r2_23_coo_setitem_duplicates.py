"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_23_coo_setitem_duplicates', 'library': 'scipy', 'function': 'scipy.sparse.coo_array.__setitem__ with duplicate indices', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A[[0,0],[1,1]] = [3,4] keeps the first value 3; numpy, lil, dok and csr keep the last, 4.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #23'}


def run(emit):
    import numpy as np, scipy.sparse as sp
    R = np.zeros((2, 2), int); R[[0, 0], [1, 1]] = [3, 4]
    A = sp.coo_array(np.zeros((2, 2), int)); A[[0, 0], [1, 1]] = [3, 4]
    got, right = A.toarray().tolist(), R.tolist()
    return dict(present=got != right, library_answer=got, right_answer=right)
