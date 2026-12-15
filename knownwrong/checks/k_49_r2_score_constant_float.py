"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_49_r2_score_constant_float', 'library': 'sklearn', 'function': 'sklearn.metrics.r2_score and explained_variance_score, force_finite=True, constant float y_true', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'r2_score([0.1]*3,[0.2,0.3,0.4]) returns -2.4e+32; with force_finite=True a constant y_true and an imperfect prediction must give 0.0.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #49', 'upstream': ['https://github.com/scikit-learn/scikit-learn/issues/35372'], 'upstream_state': 'unclear', 'severity': 4}


def run(emit):
    from fractions import Fraction
    from sklearn.metrics import r2_score, explained_variance_score
    cases = [('r2', [0.1] * 3, [0.2, 0.3, 0.4], None), ('r2', [0.1, 0.1, 0.1], [0, 0, 1], [1, 2, 3]),
             ('r2', [-3e-12, -3e-12], [-1e-12, 5e-12], [1, 2]), ('ev', [123.456] * 2, [122.456, 125.456], [2, 8])]
    got, right, bad = [], [], False
    for kind, yt, yp, w in cases:
        # exact: constant y_true gives denominator exactly 0; force_finite then says 1.0 for a perfect prediction else 0.0
        ft = [Fraction(v) for v in yt]
        assert len(set(ft)) == 1
        exact = 1.0 if [Fraction(v) for v in yp] == ft else 0.0
        f = r2_score if kind == 'r2' else explained_variance_score
        g = float(f(yt, yp, sample_weight=w, force_finite=True))
        got.append(g)
        right.append(exact)
        bad = bad or g != exact
    return dict(present=bad, library_answer=got, right_answer=right)
