"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_08_polydiv_remainder', 'library': 'numpy', 'function': 'numpy.polydiv remainder trimming', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': 'Remainder terms below 1e-8 are dropped: polydiv([1e-9,1e-9,5e-9],[1,0,0]) gives r=[5e-9], right [1e-9, 5e-9].', 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #08'}


def run(emit):
    from fractions import Fraction as Fr
    import numpy as np
    u, v = [1e-9, 1e-9, 5e-9], [1.0, 0.0, 0.0]
    q, r = np.polydiv(u, v)
    U, Vv = [Fr(c) for c in u], [Fr(c) for c in v]       # exact long division
    Q = []
    while len(U) >= len(Vv):
        c = U[0] / Vv[0]; Q.append(c)
        U = [a - c * b for a, b in zip(U, Vv + [Fr(0)] * (len(U) - len(Vv)))][1:]
    while len(U) > 1 and U[0] == 0:
        U = U[1:]
    right = [float(c) for c in U]
    got = [float(c) for c in r]
    ok = len(got) == len(right) and all(abs(a - b) <= 1e-12 * abs(b) for a, b in zip(got, right))
    return dict(present=not ok, library_answer=got, right_answer=right)
