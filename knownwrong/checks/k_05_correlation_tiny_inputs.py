"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_05_correlation_tiny_inputs', 'library': 'python', 'function': 'statistics.correlation, tiny inputs (scale 1e-80)', 'seen_on': ['python 3.13.15', 'Python 3.13.15'], 'description': 'correlation of exactly linear data scaled by 1e-80 returns 1.0000006257527874; the right answer is 1.0.', 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #05', 'upstream': ['https://github.com/python/cpython/issues/161259'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 1}


def run(emit):
    import statistics
    from fractions import Fraction
    from decimal import Decimal, getcontext
    getcontext().prec = 50
    s = 1e-80
    x = [v * s for v in (1.0, 2.0, 3.0, 4.0)]
    y = [v * s for v in (2.0, 4.0, 6.0, 8.0)]
    fx, fy = [Fraction(v) for v in x], [Fraction(v) for v in y]
    mx, my = sum(fx) / 4, sum(fy) / 4
    sxx = sum((a - mx) ** 2 for a in fx)
    syy = sum((b - my) ** 2 for b in fy)
    sxy = sum((a - mx) * (b - my) for a, b in zip(fx, fy))
    r2 = sxy * sxy / (sxx * syy)                      # exact r squared, sign positive (sxy > 0)
    right = float((Decimal(r2.numerator) / Decimal(r2.denominator)).sqrt())
    try:
        got = statistics.correlation(x, y)
    except Exception as e:
        return dict(present=True, library_answer='raises ' + type(e).__name__, right_answer=right)
    return dict(present=abs(got - right) > 1e-12, library_answer=got, right_answer=right)
