"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_39_timedelta_floor_divide_negative', 'library': 'numpy', 'function': 'numpy.floor_divide / // of timedelta64 by an integer, negative inexact quotient', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': "np.timedelta64(-7,'s') // 2 gives -3 seconds (truncated toward zero); the floor is -4 seconds, as for -7 // 2 and for m8 // m8.", 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #39', 'upstream': ['https://github.com/numpy/numpy/issues/32522', 'https://github.com/numpy/numpy/pull/32526'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import numpy as np
    cases = [(-7, 2), (7, -2), (-9, 4)]
    got, right = [], []
    for x, k in cases:
        right.append(x // k)   # Python integer floor division
        got.append(int((np.timedelta64(x, 's') // k).astype('m8[s]').astype('int64')))
    return dict(present=got != right, library_answer=got, right_answer=right)
