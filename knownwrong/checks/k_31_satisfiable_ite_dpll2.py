"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_31_satisfiable_ite_dpll2', 'library': 'sympy', 'function': 'sympy.logic.inference.satisfiable (dpll2 default) with ITE having a constant branch', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': "satisfiable(~a & ITE(b, a, False)) returns the model {a: False, b: False}; the formula is unsatisfiable, so the right answer is False.", 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #31', 'upstream': ['https://github.com/sympy/sympy/issues/30714', 'https://github.com/sympy/sympy/pull/30715'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 4}


def run(emit):
    import itertools
    from sympy import ITE, symbols
    from sympy.logic.inference import satisfiable
    a, b = symbols('a b')

    def holds(f, env):
        return bool(f.xreplace({k: bool(v) for k, v in env.items()}))
    bad = []
    for f in (~a & ITE(b, a, False), ITE(b, a, False)):
        # right answer by enumerating all assignments of a, b
        sat = [v for v in itertools.product((False, True), repeat=2) if holds(f, dict(zip((a, b), v)))]
        got = satisfiable(f)
        if (got is False) != (not sat) or (got is not False and not holds(f, got)):
            bad.append((str(f), str(got), 'UNSAT' if not sat else 'SAT'))
        for m in satisfiable(f, all_models=True):
            if m is not False and not holds(f, m):
                bad.append((str(f), 'all_models gave ' + str(m), 'does not satisfy'))
                break
    return dict(present=bool(bad), library_answer=[list(x) for x in bad[:2]], right_answer='first formula UNSAT (False); every returned model must satisfy the formula')
