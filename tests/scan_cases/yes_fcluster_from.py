from scipy.cluster.hierarchy import fcluster
fcluster(Z, 3, 'maxclust_monocrit', monocrit=M)
