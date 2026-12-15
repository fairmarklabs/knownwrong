"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_13_sympy_partitions_empty', 'library': 'sympy', 'function': 'sympy.utilities.iterables.partitions(n, m, k) with m*k < n', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'partitions(3, m=1, k=2) yields one empty dict {} (sums to 0); the right result is no partitions at all.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #13'}


def run(emit):
    from sympy.utilities.iterables import partitions
    got = [p.copy() for p in partitions(3, m=1, k=2)]
    def brute(n, m, k, mx=None):               # partitions of n into at most m parts, each at most k
        mx = k if mx is None else mx
        if n == 0:
            yield {}
            return
        if m == 0:
            return
        for part in range(min(n, mx), 0, -1):
            for rest in brute(n - part, m - 1, k, part):
                d = dict(rest); d[part] = d.get(part, 0) + 1
                yield d
    right = list(brute(3, 1, 2))
    return dict(present=got != right, library_answer=got, right_answer=right)
