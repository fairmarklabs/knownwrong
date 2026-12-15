"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_38_strings_replace_truncates', 'library': 'numpy', 'function': 'numpy.strings.replace / numpy.char.replace with Python str old/new longer than the array itemsize', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': "np.strings.replace(np.array(['a','b']), 'a', 'hello') returns ['h','b'] because new is cut to the input itemsize; str.replace gives ['hello','b'].", 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #38', 'upstream': ['https://github.com/numpy/numpy/issues/32518', 'https://github.com/numpy/numpy/pull/32519'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 4}


def run(emit):
    import numpy as np
    cases = [(['a', 'b'], 'a', 'hello'), (['ab'], 'abc', 'X')]
    got, right = [], []
    for arr, old, new in cases:
        right.append([s.replace(old, new) for s in arr])   # Python str.replace is the definition
        got.append(np.strings.replace(np.array(arr), old, new).tolist())
    return dict(present=got != right, library_answer=got, right_answer=right)
