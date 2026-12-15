import scipy.cluster.hierarchy as sch
sch.fcluster(Z, 3, criterion='maxclust_monocrit', monocrit=M)
