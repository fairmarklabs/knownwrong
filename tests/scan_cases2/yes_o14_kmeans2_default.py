
from scipy.cluster.vq import kmeans2, whiten
centroid, label = kmeans2(whiten(obs), 3, seed=0)
