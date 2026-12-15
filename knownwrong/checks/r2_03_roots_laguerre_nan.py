"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_03_roots_laguerre_nan', 'library': 'scipy', 'function': 'scipy.special.roots_laguerre(n), n >= 364', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'From n = 364 every Gauss-Laguerre weight is NaN; the right weights are finite, positive and sum to 1.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #03'}


def run(emit):
    import warnings
    import numpy as np
    from scipy import special as sp
    warnings.simplefilter("ignore")
    x, w = sp.roots_laguerre(364)
    nn = int(np.isnan(w).sum())
    # integral of exp(-x) on [0, inf) is exactly 1, so the weights must sum to 1
    return dict(present=nn > 0, library_answer=f"{nn} of 364 weights NaN, sum {float(np.sum(w))}",
                right_answer="364 finite positive weights summing to 1 (integral of exp(-x) over [0, inf))")
