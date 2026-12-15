"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_07_np_strings_partition', 'library': 'numpy', 'function': 'numpy.strings.partition / rpartition with a long sep', 'seen_on': ['numpy 2.5.3', 'Python 3.13.15'], 'description': "sep is cut to the array's string width: partition(['b'], 'bc') gives ('', 'b', '') instead of ('b', '', '').", 'requires': ['numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #07'}


def run(emit):
    import numpy as np
    got = [x.tolist()[0] for x in np.strings.partition(np.array(['b']), 'bc')]
    right = list('b'.partition('bc'))
    got2 = [x.tolist()[0] for x in np.strings.rpartition(np.array(['ab']), 'aba')]
    right2 = list('ab'.rpartition('aba'))
    return dict(present=got != right or got2 != right2, library_answer=[got, got2], right_answer=[right, right2])
