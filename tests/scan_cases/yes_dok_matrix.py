import scipy.sparse as sp
D = sp.dok_matrix((5, 5))
D[idx, idx] = v
