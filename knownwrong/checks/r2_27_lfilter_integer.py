"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_27_lfilter_integer', 'library': 'scipy', 'function': 'scipy.signal.lfilter / sosfilt with all-integer inputs', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'lfilter([1,2],[1],[1,2,3]) raises NotImplementedError instead of returning [1,4,7].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #27'}


def run(emit):
    import numpy as np
    from scipy.signal import lfilter
    b, x = [1, 2], [1, 2, 3]
    right = [sum(b[k] * x[n - k] for k in range(len(b)) if n - k >= 0) for n in range(len(x))]  # FIR, a = [1]
    try:
        got = [float(v) for v in lfilter(b, [1], np.array(x))]
    except Exception as e:
        got = f"raises {type(e).__name__}"
    return dict(present=got != right, library_answer=got, right_answer=right)
