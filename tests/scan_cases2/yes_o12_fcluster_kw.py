
from scipy.cluster.hierarchy import fcluster, linkage, maxRstat
Z = linkage(X, 'ward')
labels = fcluster(Z, t=3, criterion='maxclust_monocrit', monocrit=maxRstat(Z, R, 3))
