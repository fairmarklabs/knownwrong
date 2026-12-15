"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_26_bandwidth_nonsquare', 'library': 'scipy', 'function': 'scipy.linalg.bandwidth (non-square input)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'bandwidth(np.array([[0.],[2.]])) returns (0, 0) and bandwidth([[0,0,0],[0,0,2.]]) returns (0, 0); the right answers are (1, 0) and (0, 1).', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #26', 'upstream': ['https://github.com/scipy/scipy/issues/26579'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 3}


def run(emit):
    import numpy as np
    from scipy.linalg import bandwidth
    cases = [np.array([[0.], [2.]]), np.array([[0, 2]]), np.array([[0., 0, 0], [0, 0, 2]]),
             np.array([[0., 0], [0, 0], [3, 0]]), np.array([[1., 0, 0, 0], [0, 1, 0, 0]])]
    got, right = [], []
    for a in cases:
        # definition: lower = max(i - j), upper = max(j - i) over nonzero entries
        nz = [(i, j) for i in range(a.shape[0]) for j in range(a.shape[1]) if a[i, j] != 0]
        right.append((max([0] + [i - j for i, j in nz]), max([0] + [j - i for i, j in nz])))
        got.append(tuple(int(v) for v in bandwidth(a)))
    return dict(present=got != right, library_answer=got, right_answer=right)
