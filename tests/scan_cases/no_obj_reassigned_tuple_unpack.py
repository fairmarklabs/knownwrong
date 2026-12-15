
from scipy.sparse import coo_array
A = coo_array((3, 3))
A, b = A.tocsr(), 1
A[0, 0] = 1
