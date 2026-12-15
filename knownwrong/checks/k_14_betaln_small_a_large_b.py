"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_14_betaln_small_a_large_b', 'library': 'scipy', 'function': 'scipy.special.betaln(a, b) small a, b of 1e5 to 1e6', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'betaln(0.153, 1e5) returns 0.04547726805 where log(abs(B)) is 0.04547726829, a 5e-9 relative error.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #14', 'upstream': ['https://github.com/scipy/scipy/issues/26423'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 1}


def run(emit):
    import mpmath as mp
    from scipy import special as sp
    mp.mp.dps = 40
    got = float(sp.betaln(0.153, 1e5))
    right = float(mp.log(abs(mp.beta(mp.mpf(0.153), mp.mpf(100000)))))
    rel = abs(got - right) / abs(right)
    return dict(present=rel > 1e-10, library_answer=got, right_answer=right, rel_error=rel)
