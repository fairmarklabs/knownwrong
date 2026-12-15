"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_36_kappa3_ppf', 'library': 'scipy', 'function': 'scipy.stats.kappa3.ppf for tiny q', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'kappa3.ppf(2.5e-14, 22.8) returns 0.0; the true quantile is about 2.9e-14.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #36'}


def run(emit):
    import mpmath as mp
    from scipy import stats
    mp.mp.dps = 50
    q, a = mp.mpf(2.5e-14), mp.mpf(22.8)
    cdf = lambda x: x * (a + x ** a) ** (-1 / a)
    right = float(mp.findroot(lambda x: cdf(x) - q, q * a ** (1 / a)))
    got = float(stats.kappa3.ppf(2.5e-14, 22.8))
    return dict(present=abs(got - right) > 1e-6 * right, library_answer=got, right_answer=right)
