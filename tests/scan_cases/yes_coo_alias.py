import scipy.sparse as sp
A = sp.coo_array(M)
A[r, c] = v
