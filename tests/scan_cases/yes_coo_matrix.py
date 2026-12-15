import scipy.sparse as sp
A = sp.coo_matrix(M)
A[r, c] = v
