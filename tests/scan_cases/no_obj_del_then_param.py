
from scipy.sparse import coo_array
A = coo_array((3, 3))
def g(A):
    A[0, 0] = 1
