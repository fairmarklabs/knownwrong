"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_18_zipf_ppf_hang', 'library': 'scipy', 'function': 'scipy.stats.zipf.ppf(0.5, 1.01)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'zipf.ppf(0.5, 1.01) does not return and grows past 1 GB; the true median is large but finite.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 12, 'memory_mb': 600, 'hang_means_present': True, 'source': 'new_findings.json #18'}


def run(emit):
    import mpmath as mp
    mp.mp.dps = 30
    a = mp.mpf('1.01'); z = mp.zeta(a)
    sf = lambda k: mp.zeta(a, k + 1) / z          # P(X > k)
    lo, hi = 1, 2
    while sf(hi) > 0.5:
        hi *= 2
    while hi - lo > 1:                            # smallest k with cdf(k) >= 0.5
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if sf(mid) > 0.5 else (lo, mid)
    emit("right_answer", f"median k = {hi} (smallest k with cdf >= 0.5, Hurwitz zeta in mpmath)")
    from scipy import stats
    got = stats.zipf.ppf(0.5, 1.01)
    return dict(present=float(got) != hi, library_answer=float(got), right_answer=hi)
