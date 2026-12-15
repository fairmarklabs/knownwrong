from scipy.cluster.hierarchy import linkage
linkage(y, 'average', optimal_ordering=True)
