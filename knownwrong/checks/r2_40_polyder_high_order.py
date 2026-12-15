"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_40_polyder_high_order', 'library': 'numpy', 'function': 'numpy.polyder(list, m) with m >= number of coefficients', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': 'polyder([1,2,3], 3) returns an empty array instead of the zero polynomial [0].', 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #40'}


def run(emit):
    import numpy as np
    got = np.polyder([1, 2, 3], 3).tolist()
    c = [1, 2, 3]
    for _ in range(3):                        # differentiate the coefficient list by hand
        c = [v * (len(c) - 1 - i) for i, v in enumerate(c[:-1])] or [0]
    return dict(present=got != c, library_answer=got, right_answer=c)
