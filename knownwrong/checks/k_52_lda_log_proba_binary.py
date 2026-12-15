"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_52_lda_log_proba_binary', 'library': 'sklearn', 'function': 'sklearn.discriminant_analysis.LinearDiscriminantAnalysis.predict_log_proba (binary, confident point)', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'LDA on 1-D data 0,1,2 vs 10,11,12, predict_log_proba at 100 returns -708.396 (log of the smallest float) for class 0; the true value is -1410.', 'requires': ['sklearn', 'numpy', 'mpmath'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #52', 'upstream': ['https://github.com/scikit-learn/scikit-learn/issues/35490'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    from fractions import Fraction
    import mpmath as mp
    import numpy as np
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    mp.mp.dps = 40
    c0 = [0, 1, 2]; c1 = [10, 11, 12]; x = 100
    m0 = Fraction(sum(c0), 3); m1 = Fraction(sum(c1), 3)
    var = Fraction(sum((v - m0) ** 2 for v in c0) + sum((v - m1) ** 2 for v in c1), 6)   # pooled within-class variance, divisor n
    # equal priors: log-odds of class 1 against class 0 is ((x-m0)^2-(x-m1)^2)/(2 var)
    q = ((x - m0) ** 2 - (x - m1) ** 2) / (2 * var)
    t = mp.mpf(q.numerator) / q.denominator
    right = float(-mp.log1p(mp.e ** (-t)) - t)   # log p0 = -log(1+e^t)
    X = np.array([[0.], [1.], [2.], [10.], [11.], [12.]])
    got = float(LDA().fit(X, [0, 0, 0, 1, 1, 1]).predict_log_proba([[float(x)]])[0, 0])
    return dict(present=not abs(got - right) <= 1e-6 * abs(right), library_answer=got, right_answer=right)
