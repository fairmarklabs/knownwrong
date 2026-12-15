"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_cluster_is_isomorphic', 'library': 'scipy', 'function': 'scipy.cluster.hierarchy.is_isomorphic', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'is_isomorphic([0,1,2,3], [0,1,0,2]) returns True; 4 clusters cannot map one-to-one onto 3.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/cluster/NOTES.md F2'}


def run(emit):
    from scipy.cluster.hierarchy import is_isomorphic
    a, b = [0, 1, 2, 3], [0, 1, 0, 2]
    got = bool(is_isomorphic(a, b))
    f, g = {}, {}
    right = all(f.setdefault(x, y) == y and g.setdefault(y, x) == x for x, y in zip(a, b))   # bijection test
    return dict(present=got != right, library_answer=got, right_answer=right)
