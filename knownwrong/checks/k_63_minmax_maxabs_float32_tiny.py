"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_63_minmax_maxabs_float32_tiny', 'library': 'sklearn', 'function': 'sklearn.preprocessing.MaxAbsScaler / MinMaxScaler on float32 data of magnitude 1e-12', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'MaxAbsScaler on float32 [1e-12,5e-13,-1e-12] returns it unchanged instead of [1,0.5,-1]; MinMaxScaler returns [2e-12,1.5e-12,0] instead of [1,0.75,0].', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'source': 'known_findings.json #63', 'upstream': ['https://github.com/scikit-learn/scikit-learn/issues/17794', 'https://github.com/scikit-learn/scikit-learn/pull/19788'], 'upstream_state': 'unclear', 'severity': 1}


def run(emit):
    from fractions import Fraction
    import numpy as np
    from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler
    X = np.array([[1e-12], [5e-13], [-1e-12]], dtype=np.float32)
    ex = [Fraction(float(v)) for v in X.ravel()]   # exact value of each float32
    m = max(abs(v) for v in ex)
    right_abs = [float(v / m) for v in ex]
    lo, hi = min(ex), max(ex)
    right_mm = [float((v - lo) / (hi - lo)) for v in ex]
    got_abs = [float(v) for v in MaxAbsScaler().fit_transform(X).ravel()]
    got_mm = [float(v) for v in MinMaxScaler().fit_transform(X).ravel()]
    bad = any(abs(g - r) > 1e-5 for g, r in zip(got_abs, right_abs)) or any(abs(g - r) > 1e-5 for g, r in zip(got_mm, right_mm))
    return dict(present=bad, library_answer={'maxabs': got_abs, 'minmax': got_mm}, right_answer={'maxabs': right_abs, 'minmax': right_mm})
