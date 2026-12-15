
from scipy.sparse import coo_array
A = coo_array((3, 3))
for A in matrices:
    A[0, 0] = 1
