import scipy.spatial as sp
t = sp.KDTree(X)
t.query_pairs(0.1, 2.0, 0.01)
