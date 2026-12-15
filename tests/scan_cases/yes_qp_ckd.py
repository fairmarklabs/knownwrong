from scipy.spatial import cKDTree
t = cKDTree(X)
pairs = t.query_pairs(0.1, eps=0.01)
