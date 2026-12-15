"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_37_lil_int8_scalar_mul', 'library': 'scipy', 'function': 'scipy.sparse.lil_array * int on int8 data', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'lil_array(int8) * 100 raises OverflowError; numpy and the other sparse formats wrap (3*100 -> 44).', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #37'}


def run(emit):
    import numpy as np, scipy.sparse as sp
    d = np.array([[3, 0], [0, -2]], 'int8')
    right = (d * 100).tolist()           # numpy wraps in int8, as csr, coo and dense do
    try:
        got = (sp.lil_array(d) * 100).toarray().tolist()
    except Exception as e:
        got = f"raises {type(e).__name__}"
    return dict(present=got != right, library_answer=got, right_answer=right)
