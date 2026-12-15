"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_14_sympy_charpoly_typeerror', 'library': 'sympy', 'function': 'sympy.Matrix.charpoly', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': "charpoly of diag(sqrt(2)*I, 2) raises TypeError 'Invalid comparison of non-real'.", 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #14'}


def run(emit):
    from sympy import I, Matrix, expand, sqrt, symbols
    x = symbols('x')
    right = expand((x - sqrt(2) * I) * (x - 2))      # characteristic polynomial of a diagonal matrix
    try:
        got = Matrix([[sqrt(2) * I, 0], [0, 2]]).charpoly(x).as_expr()
        present = expand(got - right) != 0
    except Exception as e:
        got, present = f"raises {type(e).__name__}: {e}", True
    return dict(present=present, library_answer=str(got), right_answer=str(right))
