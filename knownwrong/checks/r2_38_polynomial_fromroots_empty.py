"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_38_polynomial_fromroots_empty', 'library': 'numpy', 'function': 'numpy.polynomial.Polynomial.fromroots([])', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': "Polynomial.fromroots([]) raises 'Coefficient array is empty'; the product over no roots is the constant 1.", 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #38'}


def run(emit):
    from numpy.polynomial import Polynomial
    right = [1.0]
    try:
        got = Polynomial.fromroots([]).coef.tolist()
    except Exception as e:
        got = f"raises {type(e).__name__}"
    return dict(present=got != right, library_answer=got, right_answer=right)
