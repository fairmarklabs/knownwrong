"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_44_savgol_even_window', 'library': 'scipy', 'function': 'scipy.signal.savgol_filter(x, window_length even, polyorder)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'savgol_filter(2*x-1, 10, 1) is off by 1.0 (half a sample times the slope) at interior points; a degree-1 fit to a straight line must return the line.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #44', 'upstream': ['https://github.com/scipy/scipy/issues/24512', 'https://github.com/scipy/scipy/pull/24513'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import numpy as np
    from scipy.signal import savgol_filter
    n = 19
    sig_int = [2 * i - 1 for i in range(n)]       # exact straight line; a degree-1 least-squares fit reproduces it
    sig = np.array(sig_int, dtype=float)
    got = savgol_filter(sig, 10, 1)
    err = max(abs(float(g) - s) for g, s in zip(got, sig_int))
    return dict(present=err > 1e-8, library_answer='max error %.4g' % err, right_answer='max error 0 (the line itself)', max_error=err)
