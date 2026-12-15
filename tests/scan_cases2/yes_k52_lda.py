
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
lda = LDA().fit(X, y)
lp = lda.predict_log_proba(Xt)
