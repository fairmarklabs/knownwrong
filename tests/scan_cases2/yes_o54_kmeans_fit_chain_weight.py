
from sklearn.cluster import KMeans
km = KMeans(n_clusters=3, n_init=10).fit(X, sample_weight=w)
