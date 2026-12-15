"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_22_limit_piecewise_jump', 'library': 'sympy', 'function': 'sympy.limit of Piecewise at a jump, one-sided dir', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': "limit(Piecewise((x, x<2), (5, True)), x, 2, '-') returns 5; the left limit is 2.", 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #22', 'upstream': ['https://github.com/sympy/sympy/issues/23836'], 'upstream_state': 'open', 'severity': 4}


def run(emit):
    from fractions import Fraction
    from sympy import Piecewise, Symbol, limit
    x = Symbol('x', real=True)
    P = Piecewise((x, x < 2), (5, True))
    Q = Piecewise((x, x <= 0), (x + 3, True))
    # right answers: evaluate the branches exactly (Fractions) at points 10**-30 on the stated side of the jump
    e = Fraction(1, 10 ** 30)
    xl, xr = 2 - e, 0 + e                      # xl < 2 uses branch x; xr > 0 uses branch x + 3
    assert xl < 2 and xr > 0
    right_P = round(xl)                        # 2 - 1e-30 is within 1e-30 of the integer 2
    right_Q = round(xr + 3)
    gP = limit(P, x, 2, '-')
    gQ = limit(Q, x, 0, '+')
    return dict(present=bool(gP != right_P or gQ != right_Q), library_answer=[str(gP), str(gQ)], right_answer=[right_P, right_Q])
