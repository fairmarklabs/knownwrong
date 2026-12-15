from sklearn.cluster import KMeans as KM
KM(3).fit(X, sample_weight=w)
