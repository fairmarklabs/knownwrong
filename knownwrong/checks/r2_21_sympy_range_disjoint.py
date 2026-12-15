"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_21_sympy_range_disjoint', 'library': 'sympy', 'function': 'sympy Range.is_disjoint on empty Ranges', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'Range(0,0).is_disjoint(Range(0,0)) is False; two empty sets are disjoint (True).', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #21'}


def run(emit):
    from sympy import Range
    e = Range(0, 0)
    got = e.is_disjoint(e)
    right = len(list(e)) == 0 or not (set(e) & set(e))       # the empty set is disjoint from every set
    return dict(present=got is not True, library_answer=str(got), right_answer=right)
