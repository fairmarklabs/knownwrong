
import scipy.cluster.hierarchy as h
Z = h.linkage(y, method='average', optimal_ordering=True)
