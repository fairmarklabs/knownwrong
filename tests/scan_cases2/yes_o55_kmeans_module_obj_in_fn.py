
from sklearn.cluster import KMeans
model = KMeans(4)
def train(X, w):
    return model.fit_predict(X, sample_weight=w)
