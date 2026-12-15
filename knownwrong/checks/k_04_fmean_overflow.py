"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_04_fmean_overflow', 'library': 'python', 'function': 'statistics.fmean, large finite values', 'seen_on': ['python 3.13.15', 'Python 3.13.15'], 'description': 'fmean([1.7e308, 1.7e308]) raises OverflowError; the mean 1.7e308 is representable.', 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #04', 'upstream': ['https://github.com/python/cpython/issues/158756', 'https://github.com/python/cpython/issues/132667'], 'upstream_state': 'unclear', 'severity': 1}


def run(emit):
    import statistics
    from fractions import Fraction
    a = 1.7e308
    right = float((Fraction(a) + Fraction(a)) / 2)   # exact mean
    try:
        got = statistics.fmean([a, a])
    except Exception as e:
        return dict(present=True, library_answer='raises ' + type(e).__name__, right_answer=right)
    return dict(present=got != right, library_answer=got, right_answer=right)
