"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_60_rank_filter_1d_footprint_holes', 'library': 'scipy', 'function': 'scipy.ndimage.rank_filter (1-D input, footprint with zeros)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'rank_filter(arange(10.), 2, footprint=[1,1,0,1,1]) starts [0,1,2,...] because the 1-D path ignores the zero in the footprint; the right start is [1,2,3,...].', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #60', 'upstream': ['https://github.com/scipy/scipy/pull/26698', 'https://github.com/scipy/scipy/pull/26584'], 'upstream_state': 'open', 'severity': 4}


def run(emit):
    import numpy as np
    from scipy import ndimage as ndi
    a = [float(v) for v in range(10)]; fp = [1, 1, 0, 1, 1]; rank = 2; c = len(fp) // 2
    right = []
    for i in range(len(a)):   # only the cells the footprint selects; outside the array = 0 (mode constant)
        vals = sorted((a[i + k - c] if 0 <= i + k - c < len(a) else 0.0) for k in range(len(fp)) if fp[k])
        right.append(vals[rank])
    got = ndi.rank_filter(np.array(a), rank, footprint=np.array(fp, bool), mode='constant').tolist()
    return dict(present=got != right, library_answer=got, right_answer=right)
