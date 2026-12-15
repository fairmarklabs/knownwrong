
from scipy.sparse import coo_array
A = coo_array((3, 3))
A = A.tocsr()
A[0, 0] = 1
