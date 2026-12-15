
from sklearn import linear_model
clf = linear_model.LogisticRegression(solver="saga", max_iter=500).fit(X, y)
