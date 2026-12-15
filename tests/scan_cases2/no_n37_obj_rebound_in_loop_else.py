
from scipy.sparse import coo_array
A = coo_array((3, 3))
for _ in range(3):
    pass
else:
    A = A.tocsr()
A[0, 0] = 1
