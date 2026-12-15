"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_16_truncnorm_isf_small_q', 'library': 'scipy', 'function': 'scipy.stats.truncnorm.isf(q, a, b) with a < 0, q below 1e-16', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'truncnorm.isf(1e-17, -1, 10) returns 8.218 (same as for 1e-22), the right value is about 8.51 where sf equals 1e-17.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #16', 'upstream': ['https://github.com/scipy/scipy/pull/26451'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import mpmath as mp
    from scipy import stats
    mp.mp.dps = 40
    a, b = -1, 10
    Q = lambda t: mp.erfc(mp.mpf(t) / mp.sqrt(2)) / 2          # upper normal tail
    sf = lambda t: (Q(t) - Q(b)) / (Q(a) - Q(b))               # definition of the truncated survival function
    worst, got_all, right_all = 0.0, [], []
    for q in (1e-17, 1e-22):
        got = float(stats.truncnorm.isf(q, a, b))
        right = mp.findroot(lambda t: mp.log(sf(t)) - mp.log(mp.mpf(q)), (mp.mpf(7), mp.mpf("9.99")), solver='anderson', tol=1e-30)
        worst = max(worst, float(abs(got - right) / right))
        got_all.append(got)
        right_all.append(float(right))
    return dict(present=worst > 1e-9, library_answer=got_all, right_answer=right_all, rel_error=worst)
