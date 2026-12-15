"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_24_np_strings_upper_width', 'library': 'numpy', 'function': 'numpy.strings.upper / lower when the mapping lengthens a string', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': "upper(['ß']) gives ['S']; the right answer is 'SS' (the result is cut to the input width).", 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #24'}


def run(emit):
    import numpy as np
    a = ['ß', 'aß']
    got = np.strings.upper(np.array(a)).tolist()
    right = [s.upper() for s in a]
    return dict(present=got != right, library_answer=got, right_answer=right)
