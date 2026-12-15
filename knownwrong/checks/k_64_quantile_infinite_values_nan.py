"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_64_quantile_infinite_values_nan', 'library': 'numpy', 'function': 'numpy.quantile / percentile (linear) when the quantile lands on or between infinite values', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': 'np.quantile([inf], 0.5) and np.quantile([2, inf], 0.75) return nan with a warning; the right answer is inf.', 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'source': 'known_findings.json #64', 'upstream': ['https://github.com/numpy/numpy/issues/21091', 'https://github.com/numpy/numpy/issues/12282', 'https://github.com/numpy/numpy/pull/33361'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import math
    import warnings
    import numpy as np
    inf = float('inf')
    cases = [([inf], 0.5), ([2.0, inf], 0.75), ([1.0, inf, inf], 1.0), ([1.0, 2.0, inf, inf], 0.5), ([-inf, -inf], 0.3)]
    got, right, bad = [], [], False
    for data, q in cases:
        s = sorted(data)
        # Hyndman-Fan type 7 definition: h = (n-1)q; result = x[lo] + frac*(x[lo+1]-x[lo]); positive weight on an infinity gives that infinity
        h = (len(s) - 1) * q
        lo = int(math.floor(h))
        fr = h - lo
        if fr == 0 or lo + 1 >= len(s):
            r = s[lo]
        elif math.isinf(s[lo + 1]) or math.isinf(s[lo]):
            r = s[lo + 1] if math.isinf(s[lo + 1]) else s[lo]
        else:
            r = s[lo] + fr * (s[lo + 1] - s[lo])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g = float(np.quantile(np.array(data), q))
        got.append(g)
        right.append(r)
        if not (g == r):
            bad = True
    return dict(present=bad, library_answer=[str(x) for x in got], right_answer=[str(x) for x in right])
