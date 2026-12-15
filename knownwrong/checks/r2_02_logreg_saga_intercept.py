"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_02_logreg_saga_intercept', 'library': 'sklearn', 'function': "sklearn.linear_model.LogisticRegression(solver='saga', l1_ratio=1)", 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'When the penalty sets every coefficient to 0, saga stops after 1 epoch and the intercept is not the optimum log(p/(1-p)).', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #02'}


def run(emit):
    import math, warnings
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2)); y = (rng.random(40) < .8).astype(int); y[:2] = [0, 1]
    C = 0.01
    m = LogisticRegression(l1_ratio=1, C=C, solver='saga', tol=1e-12, max_iter=100000).fit(X, y)
    p = y.mean(); b = math.log(p / (1 - p))
    # KKT of C*sum(logloss) + |w|_1 at w = 0, intercept b: |C * X^T (sigmoid(b) - y)|_inf <= 1
    kkt = float(np.max(np.abs(C * X.T @ (1 / (1 + math.exp(-b)) - y))))
    zero_opt = kkt <= 1
    got = float(m.intercept_[0])
    present = bool(zero_opt and np.all(m.coef_ == 0) and abs(got - b) > 1e-3)
    return dict(present=present, library_answer=dict(coef=m.coef_.tolist(), intercept=got, n_iter=m.n_iter_.tolist()),
                right_answer=dict(coef=[[0.0, 0.0]], intercept=b, kkt_max=kkt))
