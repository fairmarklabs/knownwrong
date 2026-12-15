"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_27_eig_banded_1x1', 'library': 'scipy', 'function': 'scipy.linalg.eigvals_banded / eig_banded, 1x1 upper form with extra rows', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'eigvals_banded([[0.],[3.]]) returns [0.]; the 1x1 matrix has the diagonal 3 (last row in upper form), so the eigenvalue is 3.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #27', 'upstream': ['https://github.com/scipy/scipy/issues/26776', 'https://github.com/scipy/scipy/pull/26829'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import numpy as np
    from scipy.linalg import eig_banded, eigvals_banded
    ab = np.array([[0.], [3.]])
    right = 3.0   # a 1x1 matrix is its diagonal entry; upper form stores the diagonal in the last row
    g1 = [float(v) for v in eigvals_banded(ab)]
    g2 = [float(v) for v in eig_banded(ab)[0]]
    present = g1 != [right] or g2 != [right]
    return dict(present=bool(present), library_answer=[g1, g2], right_answer=[right])
