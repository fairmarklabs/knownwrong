"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_33_sopform_not_minimal', 'library': 'sympy', 'function': 'sympy.logic.boolalg.SOPform with don\'t-cares', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'SOPform of 4 variables, ones [1,2,5,12,13,14], dont-cares [0,3,6,7,8,9,10,11] has 6 literals although a 5-literal cover exists.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #33', 'upstream': ['https://github.com/sympy/sympy/issues/13649'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import itertools
    from sympy import symbols, Symbol, preorder_traversal
    from sympy.logic.boolalg import SOPform
    a, b, c, d = symbols('a b c d')
    ones, dc = [1, 2, 5, 12, 13, 14], [0, 3, 6, 7, 8, 9, 10, 11]
    zeros = [m for m in range(16) if m not in ones and m not in dc]

    # a cube fixes each variable to 0, 1 or None (free); bit order a = most significant
    def covers(cube, m):
        bits = [(m >> (3 - i)) & 1 for i in range(4)]
        return all(x is None or x == y for x, y in zip(cube, bits))
    valid = [cu for cu in itertools.product([0, 1, None], repeat=4)
             if not any(covers(cu, z) for z in zeros) and any(covers(cu, o) for o in ones)]

    def contains(big, small):
        return big != small and all(x is None or x == y for x, y in zip(big, small))
    primes = [cu for cu in valid if not any(contains(o, cu) for o in valid)]
    best = None
    for k in range(1, len(primes) + 1):
        for sub in itertools.combinations(primes, k):
            if all(any(covers(cu, o) for cu in sub) for o in ones):
                s = sum(x is not None for cu in sub for x in cu)
                if best is None or s < best:
                    best = s
    expr = SOPform([a, b, c, d], ones, dc)
    got = sum(1 for n in preorder_traversal(expr) if isinstance(n, Symbol))
    return dict(present=got > best, library_answer=dict(expr=str(expr), literals=got), right_answer=dict(min_literals=best))
