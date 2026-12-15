"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_13_hyp2f1_eval_chebyt', 'library': 'scipy', 'function': 'scipy.special.hyp2f1 / eval_chebyt with large |a|,|b| or non-integer order', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'eval_chebyt(16.86, -0.724) gives -0.7612982 while cos(v*arccos(x)) is -0.7612903; hyp2f1(-v, v, 0.5, (1-x)/2) is off in the same digit.', 'requires': ['scipy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #13', 'upstream': [], 'upstream_state': 'unclear', 'severity': 2}


def run(emit):
    import mpmath as mp
    from scipy import special as sp
    mp.mp.dps = 40
    v, x = 16.860720322780914, -0.7240118173629357
    got_t = float(sp.eval_chebyt(v, x))
    right_t = float(mp.cos(mp.mpf(v) * mp.acos(mp.mpf(x))))   # T_v(x) = cos(v acos x) for |x|<=1
    z = (1 - x) / 2
    got_h = float(sp.hyp2f1(-v, v, 0.5, z))
    right_h = float(mp.hyp2f1(mp.mpf(-v), mp.mpf(v), mp.mpf('0.5'), mp.mpf(z)))
    rel = max(abs(got_t - right_t) / abs(right_t), abs(got_h - right_h) / abs(right_h))
    return dict(present=rel > 1e-9, library_answer=[got_t, got_h], right_answer=[right_t, right_h], rel_error=rel)
