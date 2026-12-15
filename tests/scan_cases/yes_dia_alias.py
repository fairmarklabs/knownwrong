import scipy.sparse as sp
A = sp.dia_matrix((d, o), shape=(4, 4))
B = A @ A
