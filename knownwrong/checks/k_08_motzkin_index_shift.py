"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_08_motzkin_index_shift', 'library': 'sympy', 'function': 'sympy.motzkin(n) index shifted', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'motzkin(5) returns 9 (that is M_4); the count of Motzkin paths of length 5 (steps up, down, flat, never below 0, ending at 0) is 21.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #08', 'upstream': ['https://github.com/sympy/sympy/issues/31281', 'https://github.com/sympy/sympy/pull/31526'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 3}


def run(emit):
    import itertools
    from sympy import motzkin

    def count(n):
        c = 0
        for steps in itertools.product((1, 0, -1), repeat=n):
            h = 0
            ok = True
            for s in steps:
                h += s
                if h < 0:
                    ok = False
                    break
            c += ok and h == 0
        return c
    ns = [3, 4, 5, 6]
    got = [int(motzkin(n)) for n in ns]
    right = [count(n) for n in ns]
    return dict(present=got != right, library_answer=got, right_answer=right)
