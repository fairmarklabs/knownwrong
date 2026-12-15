"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_20_solveh_banded_n1', 'library': 'scipy', 'function': 'scipy.linalg.solveh_banded, n = 1 with a 2-row band', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A 1x1 system given as a (2,1) band array raises ValueError instead of returning [0.5].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #20'}


def run(emit):
    import numpy as np, scipy.linalg as sl
    right = [2.0 / 4.0]
    got = []
    for ab, lower in ((np.array([[0.], [4.]]), False), (np.array([[4.], [0.]]), True)):
        try:
            got.append(sl.solveh_banded(ab, np.array([2.]), lower=lower).tolist())
        except Exception as e:
            got.append(f"raises {type(e).__name__}")
    return dict(present=any(g != right for g in got), library_answer=got, right_answer=[right, right])
