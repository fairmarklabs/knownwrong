"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_61_rank_filter_1d_long_window', 'library': 'scipy', 'function': 'scipy.ndimage.median_filter / rank_filter (1-D, mode mirror or wrap, window longer than the array)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': "median_filter([5.0], size=3, mode='mirror') returns uninitialised memory such as -3.8e-270; the right value is 5.0, and rank_filter([0,1], 2, size=4, mode='wrap', origin=1) gives [0,1] instead of [1,1].", 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #61', 'upstream': ['https://github.com/scipy/scipy/pull/26697', 'https://github.com/scipy/scipy/pull/26675'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import numpy as np
    from scipy import ndimage as ndi

    def brute(a, rank, size, mode, origin):   # window of 'size' cells about each point, boundary extended by the mode's definition
        n = len(a); c = size // 2; out = []
        for i in range(n):
            vals = []
            for k in range(size):
                j = i + k - c - origin
                if mode == 'wrap':
                    j %= n
                else:   # mirror: reflect about the end cells, period 2(n-1)
                    p = 2 * (n - 1)
                    j = 0 if p == 0 else j % p
                    j = p - j if j >= n else j
                vals.append(a[j])
            out.append(sorted(vals)[rank])
        return out
    got1 = ndi.median_filter(np.array([5.0]), size=3, mode='mirror').tolist()
    right1 = brute([5.0], 1, 3, 'mirror', 0)
    got2 = ndi.rank_filter(np.array([0., 1.]), 2, size=4, mode='wrap', origin=1).tolist()
    right2 = brute([0., 1.], 2, 4, 'wrap', 1)
    return dict(present=got1 != right1 or got2 != right2, library_answer=[got1, got2], right_answer=[right1, right2])
