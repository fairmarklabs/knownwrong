"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_25_isclose_int64', 'library': 'numpy', 'function': 'numpy.isclose / allclose on int64 above 2**53', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': 'isclose(int64(2**62+1), int64(2**62), rtol=0, atol=0) is True although the values differ.', 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #25'}


def run(emit):
    import numpy as np
    a, b = 2 ** 62 + 1, 2 ** 62
    got = bool(np.isclose(np.int64(a), np.int64(b), rtol=0, atol=0))
    right = abs(a - b) <= 0               # exact integer test of |a-b| <= atol + rtol*|b|
    return dict(present=got != right, library_answer=got, right_answer=right)
