from sklearn.cluster import AgglomerativeClustering as AC
AC(linkage='complete', connectivity=knn)
