from scipy.cluster import hierarchy as h
h.fcluster(Z, t=3, criterion='maxclust_monocrit', monocrit=M)
