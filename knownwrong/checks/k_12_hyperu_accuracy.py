"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_12_hyperu_accuracy', 'library': 'scipy', 'function': 'scipy.special.hyperu(a, b, x) for b<0, x>=5; NaN for a<-7', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'hyperu(2, -1, 10) is off by 2e-6 relative (0.005389008865 against 0.005389020287), and hyperu(-7.31, 9.85, 17.97) returns nan where the value is about -1.8e6.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #12', 'upstream': ['https://github.com/scipy/scipy/issues/2287', 'https://github.com/scipy/scipy/issues/25818'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import math
    import mpmath as mp
    from scipy import special as sp
    mp.mp.dps = 40
    cases = [(2.0, -1.0, 10.0), (1.0, -2.0, 10.0), (-7.31171262716892, 9.853519744975857, 17.966359687781356)]
    worst = 0.0
    got, right = [], []
    for a, b, x in cases:
        g = float(sp.hyperu(a, b, x))
        r = float(mp.hyperu(mp.mpf(a), mp.mpf(b), mp.mpf(x)))
        rel = float('inf') if math.isnan(g) else abs(g - r) / abs(r)
        worst = max(worst, rel)
        got.append(g)
        right.append(r)
    return dict(present=worst > 1e-9, library_answer=got, right_answer=right)
