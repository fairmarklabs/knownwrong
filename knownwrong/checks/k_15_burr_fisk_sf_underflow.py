"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_15_burr_fisk_sf_underflow', 'library': 'scipy', 'function': 'scipy.stats.burr.sf / logsf and fisk.sf far tail', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'burr.sf(1e6, 3, 1) returns 0.0 and logsf -inf where the survival function is 1e-18; fisk.sf(1e7, 3) returns 0.0 where it is 1e-21.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #15', 'upstream': ['https://github.com/scipy/scipy/pull/26401'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import warnings
    import mpmath as mp
    from scipy import stats
    mp.mp.dps = 40

    def sf_right(x, c, d):   # Burr III definition (scipy burr): cdf = (1 + x**-c)**-d, sf = 1 - cdf
        return 1 - (1 + mp.mpf(x) ** (-c)) ** (-d)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        got = [float(stats.burr.sf(1e6, 3.0, 1.0)), float(stats.burr.logsf(1e6, 3.0, 1.0)), float(stats.fisk.sf(1e7, 3.0))]
    right = [float(sf_right(1e6, 3, 1)), float(mp.log(sf_right(1e6, 3, 1))), float(sf_right(1e7, 3, 1))]
    bad = [abs(g - r) > 1e-6 * abs(r) for g, r in zip(got, right)]
    return dict(present=any(bad), library_answer=got, right_answer=right)
