"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_10_matrix_pow_singular', 'library': 'sympy', 'function': 'sympy.Matrix.__pow__ negative exponent, singular diagonal matrix', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'diag(1, 0)**-1 returns a matrix holding zoo instead of raising; the matrix has determinant 0 so it has no inverse.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #10', 'upstream': ['https://github.com/sympy/sympy/issues/30900'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    from fractions import Fraction
    from sympy import diag
    m = [[1, 0], [0, 0]]
    det = Fraction(m[0][0]) * m[1][1] - Fraction(m[0][1]) * m[1][0]   # 2x2 determinant by definition
    assert det == 0
    right = 'raises (singular, determinant 0)'
    try:
        got = diag(1, 0) ** -1
    except Exception as e:
        return dict(present=False, library_answer='raises ' + type(e).__name__, right_answer=right)
    return dict(present=True, library_answer=str(got.tolist()), right_answer=right)
