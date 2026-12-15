
from scipy.spatial import cKDTree
tree = cKDTree(pts)
pairs = tree.query_pairs(r=0.2, p=1, eps=0.1)
