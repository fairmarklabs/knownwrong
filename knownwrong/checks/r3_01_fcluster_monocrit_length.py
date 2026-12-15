"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r3_01_fcluster_monocrit_length', 'library': 'scipy', 'function': "scipy.cluster.hierarchy.fcluster(criterion='monocrit' or 'maxclust_monocrit'), monocrit shorter than n-1", 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'A tree of 6 points needs a monocrit of 5 values. Given 3, fcluster raises no error and reads the 2 values after the end of the array: the same 3 values give different clusters when the memory behind them differs.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'found on 12 Dec 2026 while repairing a test of the fcluster replacement'}


def run(emit):
    import numpy as np, scipy.cluster.hierarchy as H
    X = np.array([[-2.], [-3.], [1.], [-3.], [0.], [6.]])
    Z = H.linkage(X, 'average'); MI = H.maxinconsts(Z, H.inconsistent(Z, 2))
    need = Z.shape[0]                                   # one monocrit value for each row of Z
    tails = ((0.0, 0.0), (0.5, 0.9), (float('nan'), float('nan')))
    refused, answers = 0, {'monocrit': [], 'maxclust_monocrit': []}
    for tail in tails:
        buf = np.concatenate([MI[:3], np.array(tail)])  # 5 values in memory; fcluster is given a view of the first 3
        short = buf[:3]
        try:
            answers['monocrit'].append(H.fcluster(Z, 0.5, 'monocrit', monocrit=short).tolist())
        except Exception:
            refused += 1
        try:
            answers['maxclust_monocrit'].append(H.fcluster(Z, 3, 'maxclust_monocrit', monocrit=short).tolist())
        except Exception:
            refused += 1
    distinct = {k: len({tuple(a) for a in v}) for k, v in answers.items()}
    got = (f"no error in {2 * len(tails) - refused} of {2 * len(tails)} calls; for the same 3 values, "
           f"{distinct['monocrit']} different answers with 'monocrit' and {distinct['maxclust_monocrit']} with "
           f"'maxclust_monocrit' as the 2 values behind them in memory change")
    right = f"an error each time: monocrit must hold {need} values, it holds 3"
    return dict(present=refused < 2 * len(tails), library_answer=got if refused < 2 * len(tails) else "an error each time",
                right_answer=right)
