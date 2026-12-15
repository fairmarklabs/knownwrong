"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_50_sag_saga_sample_weight', 'library': 'sklearn', 'function': "sklearn.linear_model.Ridge(solver='sag' or 'saga').fit with sample_weight", 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'Ridge(alpha=1, no intercept) on X=[1,2,-2], y=[8,6,-5], weights [3,4,2] with solver sag or saga diverges (to about 1e60 or more) or raises; the exact weighted ridge coefficient is 23/7.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #50', 'upstream': ['https://github.com/scikit-learn/scikit-learn/issues/21305', 'https://github.com/scikit-learn/scikit-learn/pull/35560', 'https://github.com/scikit-learn/scikit-learn/pull/31837'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import warnings
    from fractions import Fraction
    import numpy as np
    from sklearn.linear_model import Ridge
    X = [1, 2, -2]; y = [8, 6, -5]; w = [3, 4, 2]; alpha = 1
    # one feature, no intercept: the minimiser of sum w (y - c x)^2 + alpha c^2 is  sum w x y / (sum w x^2 + alpha)
    right = Fraction(sum(wi * xi * yi for wi, xi, yi in zip(w, X, y)), sum(wi * xi * xi for wi, xi in zip(w, X)) + alpha)
    got, bad = {}, False
    for s in ('sag', 'saga'):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = Ridge(alpha=1.0, solver=s, fit_intercept=False, random_state=0)
                m.fit(np.array(X, float).reshape(-1, 1), np.array(y, float), sample_weight=np.array(w, float))
            c = float(m.coef_[0])
            got[s] = c
            if not abs(c - float(right)) <= 1e-2 * float(right):
                bad = True
        except Exception as e:
            got[s] = 'raises ' + type(e).__name__
            bad = True
    return dict(present=bad, library_answer=got, right_answer=float(right))
