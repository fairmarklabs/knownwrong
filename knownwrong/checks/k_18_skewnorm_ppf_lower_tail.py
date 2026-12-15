"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_18_skewnorm_ppf_lower_tail', 'library': 'scipy', 'function': 'scipy.stats.skewnorm.ppf(q, a) in the lower tail', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'skewnorm.ppf(1e-30, 1.4) returns -6.2198 whose cdf is 2.6e-28; the right value is about -6.51 where the cdf is 1e-30.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #18', 'upstream': ['https://github.com/scipy/scipy/pull/26400'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 3}


def run(emit):
    import mpmath as mp
    from scipy import stats
    mp.mp.dps = 30
    a, q = mp.mpf('1.4'), mp.mpf('1e-30')
    # cdf(x) = integral from -inf to x of 2 phi(t) Phi(a t) dt (the definition)
    phi = lambda t: mp.exp(-t * t / 2) / mp.sqrt(2 * mp.pi)
    Phi = lambda t: mp.erfc(-t / mp.sqrt(2)) / 2
    cdf = lambda x: mp.quad(lambda t: 2 * phi(t) * Phi(a * t), [-mp.inf, -12, x])
    got = float(stats.skewnorm.ppf(1e-30, 1.4))
    right = mp.findroot(lambda x: mp.log(cdf(x)) - mp.log(q), (mp.mpf(-7), mp.mpf(-6)), solver='anderson', tol=1e-20)
    rel = float(abs(got - right) / abs(right))
    return dict(present=rel > 1e-9, library_answer=got, right_answer=float(right), rel_error=rel)
