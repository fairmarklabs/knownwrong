"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_20_nonlinsolve_constant_eq', 'library': 'sympy', 'function': 'sympy.nonlinsolve with constant equations and one unknown', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'nonlinsolve([1], [x]) returns {(EmptySet,)} instead of EmptySet, and nonlinsolve([0], [x, y]) raises KeyError.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #20', 'upstream': ['https://github.com/sympy/sympy/issues/28713', 'https://github.com/sympy/sympy/issues/28706'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 1}


def run(emit):
    from sympy import Integer, symbols, nonlinsolve, S
    x, y = symbols('x y')
    # 1 = 0 has no solution, so the solution set is empty (the definition); 0 = 0 holds for every (x, y), so no error may be raised
    got1 = nonlinsolve([Integer(1)], [x])
    try:
        got2 = str(nonlinsolve([Integer(0)], [x, y]))
    except Exception as e:
        got2 = 'raises ' + type(e).__name__
    bad1 = got1 != S.EmptySet
    bad2 = got2.startswith('raises')
    return dict(present=bool(bad1 or bad2), library_answer=[str(got1), got2], right_answer=['EmptySet', 'every (x, y), no error'])
