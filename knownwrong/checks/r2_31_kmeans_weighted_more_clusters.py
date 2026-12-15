"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_31_kmeans_weighted_more_clusters', 'library': 'sklearn', 'function': 'sklearn KMeans with sample_weight, n_clusters >= distinct points', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'X = [0,0,1], weights [1,2,3], k = 3 gives inertia 8.33 and a centre outside the data; the optimum is 0.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #31'}


def run(emit):
    import warnings
    import numpy as np
    from sklearn.cluster import KMeans
    warnings.simplefilter("ignore")
    X = np.array([[0.], [0.], [1.]]); w = np.array([1., 2., 3.])
    m = KMeans(n_clusters=3, n_init=1, random_state=0).fit(X, sample_weight=w)
    right = 0.0 if len(np.unique(X, axis=0)) <= 3 else None    # a centre on each distinct point
    return dict(present=m.inertia_ > 1e-12, library_answer=dict(inertia=float(m.inertia_),
                centres=m.cluster_centers_.ravel().tolist()), right_answer=right)
