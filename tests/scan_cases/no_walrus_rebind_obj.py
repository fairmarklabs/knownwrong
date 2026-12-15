
from scipy.sparse import coo_array
A = coo_array((3, 3))
if (A := A.tocsr()) is not None:
    A[0, 0] = 1
