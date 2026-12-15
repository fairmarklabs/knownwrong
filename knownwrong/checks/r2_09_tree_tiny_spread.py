"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_09_tree_tiny_spread', 'library': 'sklearn', 'function': 'sklearn.tree.DecisionTreeClassifier on a feature with spread 1e-8', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'A feature 0..7 x 1e-8 separates the classes perfectly but the tree has 1 node and accuracy 0.5.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #09'}


def run(emit):
    import numpy as np
    from sklearn.tree import DecisionTreeClassifier
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1]); X = (np.arange(8) * 1e-8).reshape(-1, 1)
    got = float(DecisionTreeClassifier(random_state=0).fit(X, y).score(X, y))
    xs = X[:, 0]
    # a perfect split exists if some threshold between consecutive distinct values separates the labels
    right = 1.0 if any(set(y[xs <= t]) .isdisjoint(set(y[xs > t])) for t in xs[:-1]) else None
    return dict(present=got < right, library_answer=got, right_answer=right)
