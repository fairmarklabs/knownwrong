"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_03_median_overflow', 'library': 'python', 'function': 'statistics.median, even length, two large middle values', 'seen_on': ['python 3.13.15', 'Python 3.13.15'], 'description': 'median([1.7e308, 1.7e308]) returns inf; the mean of the two middle values is 1.7e308.', 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #03', 'upstream': ['https://github.com/python/cpython/issues/158753'], 'upstream_state': 'unclear', 'severity': 1}


def run(emit):
    import statistics
    from fractions import Fraction
    a = 1.7e308
    right = float((Fraction(a) + Fraction(a)) / 2)   # exact mean of the middle pair
    got = statistics.median([a, a])
    return dict(present=got != right, library_answer=got, right_answer=right)
