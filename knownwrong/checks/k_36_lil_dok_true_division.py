"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_36_lil_dok_true_division', 'library': 'scipy', 'function': 'scipy.sparse.lil_array / dok_array true division by an integer scalar', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'lil_array and dok_array of int [[1,0],[3,5]] divided by 2 give the floored [[0,0],[1,2]] instead of [[0.5,0],[1.5,2.5]].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #36', 'upstream': ['https://github.com/scipy/scipy/issues/26857'], 'upstream_state': 'open', 'severity': 4}


def run(emit):
    from fractions import Fraction
    import numpy as np
    import scipy.sparse as sp
    d = [[1, 0], [3, 5]]
    right = [[Fraction(v, 2) for v in row] for row in d]   # exact quotients
    got = {}
    bad = False
    for name, cls in (('lil', sp.lil_array), ('dok', sp.dok_array)):
        r = (cls(np.array(d)) / 2).toarray().tolist()
        got[name] = r
        if any(Fraction(v) != w for rr, rw in zip(r, right) for v, w in zip(rr, rw)):
            bad = True
    return dict(present=bad, library_answer=got, right_answer=[[float(v) for v in row] for row in right])
