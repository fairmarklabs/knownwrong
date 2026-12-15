"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_15_hurwitz_zeta_accuracy', 'library': 'scipy', 'function': 'scipy.special.zeta(x, q) (Hurwitz)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'About 1e-9 relative error for x in 16..60, q in 100..1000: zeta(24.3, 277.28).', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #15'}


def run(emit):
    import mpmath as mp
    from scipy import special as sp
    mp.mp.dps = 40
    got = float(sp.zeta(24.3, 277.28))
    right = float(mp.zeta(mp.mpf(24.3), mp.mpf(277.28)))
    rel = abs(got - right) / right
    return dict(present=rel > 1e-12, library_answer=got, right_answer=right, rel_error=rel)
