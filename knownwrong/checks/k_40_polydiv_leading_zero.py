"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_40_polydiv_leading_zero', 'library': 'numpy', 'function': 'numpy.polydiv(u, v), divisor with a leading zero coefficient', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': 'polydiv([1,2,3],[0,4]) returns q=[inf,-inf], r=[nan,nan,inf]; right is q=[0.25,0.5,0.75], r=[0].', 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #40', 'upstream': ['https://github.com/numpy/numpy/issues/33422'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import warnings
    from fractions import Fraction
    import numpy as np
    u = [Fraction(1), Fraction(2), Fraction(3)]
    v = [Fraction(0), Fraction(4)]
    while v and v[0] == 0:          # a polynomial does not change with leading zeros
        v = v[1:]
    q, r = [], list(u)              # schoolbook long division in exact arithmetic
    while len(r) >= len(v):
        c = r[0] / v[0]
        q.append(c)
        r = [r[i] - c * v[i] if i < len(v) else r[i] for i in range(len(r))][1:]
    right_q = [float(c) for c in q]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gq, gr = np.polydiv([1, 2, 3], [0, 4])
    gq = [float(c) for c in np.atleast_1d(gq)]
    gr = [float(c) for c in np.atleast_1d(gr)]
    ok = (len(gq) == len(right_q) and all(abs(a - b) < 1e-12 for a, b in zip(gq, right_q))
          and all(abs(c) < 1e-12 for c in gr))     # remainder must be zero (no entry nan or inf)
    return dict(present=not ok, library_answer=dict(q=gq, r=gr), right_answer=dict(q=right_q, r=[0.0]))
