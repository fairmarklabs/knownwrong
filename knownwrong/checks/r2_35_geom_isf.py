"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_35_geom_isf', 'library': 'scipy', 'function': 'scipy.stats.geom.isf for tiny p', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'geom.isf(1.95e-12, 3.71e-9) returns 7263171774; the right k is 7263178059.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #35'}


def run(emit):
    import mpmath as mp
    from scipy import stats
    mp.mp.dps = 50
    q, p = 1.9549461172397793e-12, 3.7119644067554275e-09
    got = float(stats.geom.isf(q, p))
    k = int(mp.ceil(mp.log(mp.mpf(q)) / mp.log1p(-mp.mpf(p))))
    sf = lambda k: (1 - mp.mpf(p)) ** k          # P(X > k) for support 1, 2, ...
    while sf(k - 1) <= q:
        k -= 1
    while sf(k) > q:
        k += 1
    return dict(present=got != k, library_answer=got, right_answer=k)
