"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_43_correlation_lags_same', 'library': 'scipy', 'function': "scipy.signal.correlation_lags(in1_len, in2_len, mode='same'), len(in1) odd and len(in2) even", 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': "correlation_lags(5, 2, 'same') returns [0,1,2,3,4] but the output of correlate([1,2,3,4,5],[1,10],'same') is at lags [-1,0,1,2,3].", 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #43', 'upstream': ['https://github.com/scipy/scipy/issues/27023'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import numpy as np
    from scipy.signal import correlate, correlation_lags
    a, b = [1, 2, 3, 4, 5], [1, 10]
    out = [int(x) for x in correlate(np.array(a), np.array(b), 'same')]
    # definition: c[k] = sum_n a[n+k]*b[n]; each value of the 'same' output is matched to its lag
    c = {k: sum(a[n + k] * b[n] for n in range(len(b)) if 0 <= n + k < len(a)) for k in range(-(len(b) - 1), len(a))}
    right = []
    for val in out:
        ks = [k for k, x in c.items() if x == val]
        assert len(ks) == 1
        right.append(ks[0])
    got = [int(k) for k in correlation_lags(len(a), len(b), 'same')]
    return dict(present=got != right, library_answer=got, right_answer=right)
