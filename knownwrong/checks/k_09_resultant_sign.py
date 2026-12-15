"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_09_resultant_sign', 'library': 'sympy', 'function': 'sympy.resultant(f, g, x) with deg f < deg g, both odd', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'resultant(x-1, x**3-2, x) returns 1; the Sylvester determinant is -1.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #09', 'upstream': ['https://github.com/sympy/sympy/issues/10666', 'https://github.com/sympy/sympy/pull/30329'], 'upstream_state': 'open', 'severity': 4}


def run(emit):
    from fractions import Fraction
    from sympy import resultant, symbols
    x = symbols('x')

    def sylvester_det(f, g):   # coefficient lists, highest first; exact Gaussian elimination
        m, n = len(f) - 1, len(g) - 1
        N = m + n
        rows = [[0] * i + f + [0] * (N - m - 1 - i) for i in range(n)]
        rows += [[0] * i + g + [0] * (N - n - 1 - i) for i in range(m)]
        A = [[Fraction(v) for v in r] for r in rows]
        det = Fraction(1)
        for c in range(N):
            p = next((r for r in range(c, N) if A[r][c] != 0), None)
            if p is None:
                return Fraction(0)
            if p != c:
                A[c], A[p] = A[p], A[c]
                det = -det
            det *= A[c][c]
            for r in range(c + 1, N):
                k = A[r][c] / A[c][c]
                A[r] = [a - k * b for a, b in zip(A[r], A[c])]
        return det
    cases = [([1, -1], [1, 0, 0, -2], x - 1, x**3 - 2), ([1, 2], [1, 0, 0, 0, 0, 1], x + 2, x**5 + 1)]
    got = [int(resultant(fe, ge, x)) for _, _, fe, ge in cases]
    right = [int(sylvester_det(f, g)) for f, g, _, _ in cases]
    return dict(present=got != right, library_answer=got, right_answer=right)
