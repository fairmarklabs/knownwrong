
from scipy.cluster.hierarchy import cut_tree, centroid
Z = centroid(X)
c = cut_tree(Z, n_clusters=2)
