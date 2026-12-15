"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_24_minmax_frac', 'library': 'sympy', 'function': 'sympy.Min / sympy.Max constructor with frac(x)', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': "Min(1, frac(x)) for real x raises AttributeError; the right answer is frac(x), because 0 <= frac(x) < 1.", 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #24', 'upstream': ['https://github.com/sympy/sympy/issues/31281'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import math
    from fractions import Fraction
    from sympy import Max, Min, Rational, Symbol, frac
    x = Symbol('x', real=True)
    try:
        got = Min(1, frac(x))
        got2 = Max(-1, frac(x))
    except Exception as ex:
        return dict(present=True, library_answer='raises ' + type(ex).__name__, right_answer='frac(x)')
    # right answer by the definition frac(v) = v - floor(v), exact Fractions: min(1, frac) = frac, max(-1, frac) = frac
    for v in (Fraction(7, 3), Fraction(-7, 3), Fraction(5, 2), Fraction(0)):
        f = v - math.floor(v)
        assert 0 <= f < 1
        if Fraction(str(got.subs(x, Rational(v.numerator, v.denominator)))) != f:
            return dict(present=True, library_answer=str(got), right_answer='frac(x)')
        if Fraction(str(got2.subs(x, Rational(v.numerator, v.denominator)))) != f:
            return dict(present=True, library_answer=str(got2), right_answer='frac(x)')
    return dict(present=False, library_answer=str(got), right_answer='frac(x)')
