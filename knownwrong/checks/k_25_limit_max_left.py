"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_25_limit_max_left', 'library': 'sympy', 'function': "sympy.limit of Max/Min expressions, dir='-'", 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': "limit(Max(x, 0), x, 1, '-') raises TypeError and limit(Max(0, x)/x, x, 1, '-') raises NotImplementedError; both limits are 1.", 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #25', 'upstream': ['https://github.com/sympy/sympy/issues/30568'], 'upstream_state': 'unclear', 'severity': 2}


def run(emit):
    from fractions import Fraction
    from sympy import Max, Symbol, limit
    x = Symbol('x', real=True)
    # right answers: evaluate exactly at 1 - 10**-30 (left of 1, so Max(x, 0) = x) and round to the integer it approaches
    e = Fraction(1, 10 ** 30)
    xl = 1 - e
    right = [round(max(xl, 0)), round(max(Fraction(0), xl) / xl)]
    got = []
    for expr in (Max(x, 0), Max(0, x) / x):
        try:
            got.append(limit(expr, x, 1, '-'))
        except Exception as ex:
            got.append('raises ' + type(ex).__name__)
    present = any(isinstance(g, str) or g != r for g, r in zip(got, right))
    return dict(present=bool(present), library_answer=[str(g) for g in got], right_answer=right)
