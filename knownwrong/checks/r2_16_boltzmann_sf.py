"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_16_boltzmann_sf', 'library': 'scipy', 'function': 'scipy.stats.boltzmann.sf', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'boltzmann.sf(49, 0.9365804688208781, 100) returns 0.0; the true value is about 4.6e-21.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #16'}


def run(emit):
    import mpmath as mp
    from scipy import stats
    mp.mp.dps = 50
    k, lam, N = 49, 0.9365804688208781, 100
    got = float(stats.boltzmann.sf(k, lam, N))
    L = mp.mpf(lam)
    right = float((mp.exp(-L * (k + 1)) - mp.exp(-L * N)) / (1 - mp.exp(-L * N)))   # sum of pmf over k+1..N-1
    return dict(present=abs(got - right) > 1e-6 * right, library_answer=got, right_answer=right)
