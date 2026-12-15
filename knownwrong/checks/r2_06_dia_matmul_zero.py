"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_06_dia_matmul_zero', 'library': 'scipy', 'function': 'scipy.sparse.dia_array @ dia_array with an all-zero operand', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'dia_array(zeros) @ dia_array(eye) raises ValueError or RuntimeError instead of returning the zero matrix.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #06'}


def run(emit):
    import numpy as np, scipy.sparse as sp
    Z = sp.dia_array(np.zeros((2, 2))); I = sp.dia_array(np.eye(2))
    right = (np.zeros((2, 2)) @ np.eye(2)).tolist()
    got = []
    for a, b in ((Z, I), (I, Z)):
        try:
            got.append((a @ b).toarray().tolist())
        except Exception as e:
            got.append(f"raises {type(e).__name__}")
    return dict(present=any(g != right for g in got), library_answer=got, right_answer=[right, right])
