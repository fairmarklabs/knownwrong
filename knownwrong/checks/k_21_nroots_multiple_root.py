"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_21_nroots_multiple_root', 'library': 'sympy', 'function': 'sympy.Poly.nroots with a triple root, maxsteps raised to 500', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'Poly(2*(x-2)**3, x).nroots(maxsteps=500) raises NoConvergence (also at maxsteps=50000), the documented remedy does not help; the right answer is [2, 2, 2].', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #21', 'upstream': ['https://github.com/sympy/sympy/issues/25316'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    from fractions import Fraction
    from sympy import Poly, symbols
    x = symbols('x')
    # 2*(x-2)**3 = 2x^3 - 12x^2 + 24x - 16: exact check with Fractions that 2 is a root of p, p', p'' (multiplicity 3)
    c = [Fraction(v) for v in (2, -12, 24, -16)]
    ev = lambda co, t: sum(ci * t ** (len(co) - 1 - i) for i, ci in enumerate(co))
    d1 = [c[i] * (3 - i) for i in range(3)]
    d2 = [d1[i] * (2 - i) for i in range(2)]
    assert ev(c, 2) == 0 and ev(d1, 2) == 0 and ev(d2, 2) == 0
    right = [2.0, 2.0, 2.0]
    try:
        got = [complex(r) for r in Poly(2 * (x - 2) ** 3, x).nroots(maxsteps=500)]
    except Exception as e:
        return dict(present=True, library_answer='raises ' + type(e).__name__, right_answer=right)
    present = len(got) != 3 or any(abs(g - 2) > 1e-4 for g in got)
    return dict(present=present, library_answer=[str(g) for g in got], right_answer=right)
