from sklearn.cluster import KMeans
km = KMeans(n_clusters=3)
km.fit(X, sample_weight=w)
