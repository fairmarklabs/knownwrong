"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_signal_correlate2d_same', 'library': 'scipy', 'function': "scipy.signal.correlate2d(mode='same') with an even kernel", 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': "correlate2d([[1,2,3,4]], [[0,1]], 'same') is shifted one sample: [[2,3,4,0]] instead of [[1,2,3,4]].", 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/ndimage/NOTES.md finding 4'}


def run(emit):
    import numpy as np
    from scipy import signal
    A, B = [1, 2, 3, 4], [0, 1]
    got = signal.correlate2d(np.array([A]), np.array([B]), 'same').tolist()[0]
    full = [sum(A[i + k] * B[i] for i in range(len(B)) if 0 <= i + k < len(A)) for k in range(-(len(B) - 1), len(A))]
    s = (len(full) - len(A)) // 2                # 'same' = centred part of full (as signal.correlate, np.correlate)
    right = full[s:s + len(A)]
    return dict(present=got != right, library_answer=got, right_answer=right)
