"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_29_spline_transformer_degree0', 'library': 'sklearn', 'function': "sklearn SplineTransformer(degree=0, extrapolation='constant')", 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'A value below the fitted minimum gives [0,0] instead of the boundary row [1,0]; above the maximum raises.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #29'}


def run(emit):
    import numpy as np
    from sklearn.preprocessing import SplineTransformer
    X = np.array([[0.], [1.], [2.], [3.]])
    st = SplineTransformer(n_knots=3, degree=0, extrapolation='constant').fit(X)
    right = [st.transform([[0.]]).tolist(), st.transform([[3.]]).tolist()]   # constant = value at the boundary
    got = []
    for v in (-1., 4.):
        try:
            got.append(st.transform([[v]]).tolist())
        except Exception as e:
            got.append(f"raises {type(e).__name__}")
    return dict(present=got != right, library_answer=got, right_answer=right)
