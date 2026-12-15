"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_41_zoom_fft_m1_endpoint', 'library': 'scipy', 'function': 'scipy.signal.zoom_fft(x, fn, m=1, endpoint=True)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'm=1 with endpoint=True raises ZeroDivisionError; the one output is the DTFT at fn[0].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #41'}


def run(emit):
    import cmath
    import numpy as np
    from scipy.signal import zoom_fft
    x = list(range(8)); fs = 2.0; f0 = 0.1
    right = [sum(v * cmath.exp(-2j * cmath.pi * f0 * n / fs) for n, v in enumerate(x))]
    try:
        g = zoom_fft(np.arange(8.), [0.1, 0.3], 1, fs=2, endpoint=True)
        got = [complex(v) for v in np.atleast_1d(g)]
        present = len(got) != 1 or abs(got[0] - right[0]) > 1e-9
    except Exception as e:
        got, present = f"raises {type(e).__name__}", True
    return dict(present=present, library_answer=str(got), right_answer=str(right))
