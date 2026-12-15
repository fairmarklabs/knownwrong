"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_10_statistics_correlation_overflow', 'library': 'python', 'function': 'statistics.correlation / linear_regression', 'seen_on': ['Python 3.13.15'], 'description': 'correlation([1e200,2e200,3e200],[1,2,3]) returns 0.0; the right answer is 1.0.', 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #10'}


def run(emit):
    import statistics as S
    from fractions import Fraction as Fr
    xs, ys = [1e200, 2e200, 3e200], [1, 2, 3]
    got = S.correlation(xs, ys)
    X, Y = [Fr(v) for v in xs], [Fr(v) for v in ys]
    mx, my = sum(X) / 3, sum(Y) / 3
    sxy = sum((a - mx) * (b - my) for a, b in zip(X, Y))
    sxx = sum((a - mx) ** 2 for a in X); syy = sum((b - my) ** 2 for b in Y)
    r2 = sxy * sxy / (sxx * syy)               # exact r^2, then the sign
    right = (1 if sxy > 0 else -1) * float(r2) ** 0.5
    return dict(present=abs(got - right) > 1e-12, library_answer=got, right_answer=right)
