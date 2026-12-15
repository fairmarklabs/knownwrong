"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_34_to_anf_keeps_ite', 'library': 'sympy', 'function': 'sympy.logic.boolalg.to_anf of an ITE', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'to_anf(ITE(a, b, c)) returns ITE(a, b, c) unchanged, not the algebraic normal form c ^ a&b ^ a&c.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #34', 'upstream': ['https://github.com/sympy/sympy/issues/31291'], 'upstream_state': 'open', 'severity': 1}


def run(emit):
    import itertools
    from sympy import symbols, ITE, Xor, And, Symbol
    from sympy.logic.boolalg import to_anf
    a, b, c = symbols('a b c')
    # right answer: Moebius transform (XOR over sub-assignments) of the truth table of "if a then b else c"
    f = {v: (v[1] if v[0] else v[2]) for v in itertools.product([0, 1], repeat=3)}
    right = []
    for m in itertools.product([0, 1], repeat=3):
        s = 0
        for sub in itertools.product([0, 1], repeat=3):
            if all(x <= y for x, y in zip(sub, m)):
                s ^= f[sub]
        if s:
            right.append(''.join(n for n, bit in zip('abc', m) if bit) or '1')
    right = sorted(right)
    res = to_anf(ITE(a, b, c))

    def monomials(e):
        # sorted monomial names if e is built only from Xor, And and symbols/True, else None
        terms = e.args if isinstance(e, Xor) else (e,)
        out = []
        for t in terms:
            if isinstance(t, Symbol):
                out.append(t.name)
            elif isinstance(t, And) and all(isinstance(x, Symbol) for x in t.args):
                out.append(''.join(sorted(x.name for x in t.args)))
            elif t == True:
                out.append('1')
            else:
                return None
        return sorted(out)
    got = monomials(res)
    return dict(present=got != right, library_answer=str(res), right_answer=right)
