
from sklearn.linear_model import Ridge
m = Ridge(alpha=1.0, solver='sag').fit(X, y, sample_weight=w)
