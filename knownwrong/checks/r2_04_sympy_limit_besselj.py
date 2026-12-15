"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_04_sympy_limit_besselj', 'library': 'sympy', 'function': 'sympy.limit(besselj(0, x) - 1, x, 0)', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'limit(besselj(0,x) - 1, x, 0) returns -1; the right value is 0 (series -x**2/4).', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #04'}


def run(emit):
    from sympy import Symbol, besselj, limit, series
    x = Symbol('x')
    got = limit(besselj(0, x) - 1, x, 0)
    right = series(besselj(0, x) - 1, x, 0, 6).removeO().subs(x, 0)   # power series, evaluated at 0
    return dict(present=bool(got != right), library_answer=str(got), right_answer=str(right))
