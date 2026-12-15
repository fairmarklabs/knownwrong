"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_32_bool_map_wrong_mapping', 'library': 'sympy', 'function': 'sympy.logic.boolalg.bool_map with variables of equal fingerprint', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'bool_map((b&c&~a)|(a&~b&~c), (a&c&~b)|(b&~a&~c)) returns the identity mapping, which does not make the first equal to the second; a->b, b->a, c->c does.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #32', 'upstream': ['https://github.com/sympy/sympy/issues/31291'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import itertools
    from sympy import symbols, Or, And, Not
    from sympy.logic.boolalg import bool_map
    a, b, c = symbols('a b c')
    e1 = Or(And(b, c, Not(a)), And(a, Not(b), Not(c)))
    e2 = Or(And(a, c, Not(b)), And(b, Not(a), Not(c)))
    vs = [a, b, c]

    def table(e, m=None):
        out = []
        ee = e.xreplace(m) if m else e
        for vals in itertools.product([False, True], repeat=3):
            out.append(bool(ee.xreplace(dict(zip(vs, vals)))))
        return out
    target = table(e2)
    # the right answer: a renaming of the variables of e1 that makes it equal e2, found by brute force
    right = None
    for perm in itertools.permutations(vs):
        m = dict(zip(vs, perm))
        if table(e1, m) == target:
            right = m
            break
    res = bool_map(e1, e2)
    if not isinstance(res, tuple) or len(res) != 2:
        return dict(present=True, library_answer=repr(res), right_answer=str(right))
    f, mp = res
    ok = isinstance(mp, dict) and table(f, mp) == target
    return dict(present=not ok, library_answer=str(mp), right_answer=str(right))
