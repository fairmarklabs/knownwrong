"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_23_refine_pow_odd', 'library': 'sympy', 'function': 'sympy.refine of sqrt(x**3) for real x', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'refine(sqrt(x**3)) returns Abs(x)**(3/2), which at x=-2 is 2.83 while the input is 2.83*I.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #23', 'upstream': ['https://github.com/sympy/sympy/issues/29684'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    from sympy import Symbol, refine, sqrt
    x = Symbol('x', real=True)
    r = refine(sqrt(x ** 3))
    got = complex(r.subs(x, -2).evalf(30))
    right = 1j * 8 ** 0.5                      # principal sqrt of (-2)**3 = -8 is i*sqrt(8), i.e. 2.83*I
    return dict(present=abs(got - right) > 1e-9, library_answer=str(got), right_answer=str(right), refined=str(r))
