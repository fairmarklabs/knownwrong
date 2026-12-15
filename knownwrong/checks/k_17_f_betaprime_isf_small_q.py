"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_17_f_betaprime_isf_small_q', 'library': 'scipy', 'function': 'scipy.stats.f.isf and scipy.stats.betaprime.isf (small q)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'f.isf(1e-12, 5, 10) gives x whose survival function is 9.99978e-13, not 1e-12 (f.isf falls back to ppf(1-q)); betaprime.isf is off by a similar amount.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #17', 'upstream': ['https://github.com/scipy/scipy/pull/26696'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import mpmath as mp
    from scipy import stats
    mp.mp.dps = 40
    d1, d2, q = 5, 10, 1e-12
    # F(d1,d2) survival: regularized incomplete beta I_{d2/(d2+d1 x)}(d2/2, d1/2); betaprime(5,10): I_{1/(1+x)}(10, 5)
    sf_f = lambda t: mp.betainc(mp.mpf(d2) / 2, mp.mpf(d1) / 2, 0, mp.mpf(d2) / (d2 + d1 * t), regularized=True)
    sf_bp = lambda t: mp.betainc(mp.mpf(d2), mp.mpf(d1), 0, 1 / (1 + t), regularized=True)
    gots = (float(stats.f.isf(q, d1, d2)), float(stats.betaprime.isf(q, d1, d2)))
    worst, right_all = 0.0, []
    for got, sf in zip(gots, (sf_f, sf_bp)):
        right = mp.findroot(lambda t: mp.log(sf(t)) - mp.log(mp.mpf(q)), (mp.mpf(got) * 0.5, mp.mpf(got) * 2), solver='anderson', tol=1e-30)
        worst = max(worst, float(abs(got - right) / right))
        right_all.append(float(right))
    return dict(present=worst > 1e-9, library_answer=list(gots), right_answer=right_all, rel_error=worst)
