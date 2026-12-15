"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_41_rgi_cubic_node_values', 'library': 'scipy', 'function': 'scipy.interpolate.RegularGridInterpolator(method=cubic), default solver, values at the nodes', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A 1-D cubic interpolator on 6 nodes of a quintic polynomial returns node values off by 0.0355 (values up to 4667); an interpolant must return the data exactly.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #41', 'upstream': ['https://github.com/scipy/scipy/issues/26427', 'https://github.com/scipy/scipy/pull/26613'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 3}


def run(emit):
    from fractions import Fraction
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator
    g = [Fraction(-9, 2), Fraction(-3, 2), Fraction(-1), Fraction(1, 4), Fraction(3, 4), Fraction(9, 2)]
    coef = [2, -2, 2, 1, -1, 1]     # Horner evaluation of 2x^5-2x^4+2x^3+x^2-x+1 in exact fractions
    exact = []
    for x in g:
        s = Fraction(0)
        for c in coef:
            s = s * x + c
        exact.append(s)
    gx = np.array([float(x) for x in g])
    vals = np.array([float(s) for s in exact])
    r = RegularGridInterpolator((gx,), vals, method='cubic')
    got = r(gx[:, None])
    err = max(abs(Fraction(float(a)) - s) for a, s in zip(got, exact))
    return dict(present=float(err) > 1e-9, library_answer='max node error %.4g' % float(err), right_answer='max node error 0 (interpolant equals the data)', node_error=float(err))
