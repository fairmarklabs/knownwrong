"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_17_triang_sf', 'library': 'scipy', 'function': 'scipy.stats.triang.sf near the upper end', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'Relative error grows as 1e-16/sf: triang.sf(0.9999999, 0.5) is 1.9984e-14, true 2.0e-14.', 'requires': ['scipy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #17'}


def run(emit):
    from fractions import Fraction as Fr
    from scipy import stats
    x, c = 0.9999999, 0.5
    got = float(stats.triang.sf(x, c))
    right = float((1 - Fr(x)) ** 2 / (1 - Fr(c)))      # sf = (1-x)^2/(1-c) for c <= x <= 1, exact in rationals
    return dict(present=abs(got - right) > 1e-8 * right, library_answer=got, right_answer=right)
