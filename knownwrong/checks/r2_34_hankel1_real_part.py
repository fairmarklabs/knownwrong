"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_34_hankel1_real_part', 'library': 'scipy', 'function': 'scipy.special.hankel1(v, x).real for small x', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'hankel1(10, 0.1).real is -1.564; the real part is J_10(0.1) = 2.69e-20.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #34'}


def run(emit):
    import mpmath as mp
    from scipy import special as sp
    mp.mp.dps = 40
    got = float(sp.hankel1(10, 0.1).real)
    right = float(mp.besselj(10, mp.mpf('0.1')))
    return dict(present=abs(got - right) > 1e-6 * abs(right), library_answer=got, right_answer=right)
