
from scipy.sparse import coo_array
def outer():
    A = coo_array((3, 3))
    def inner(A):
        A[0, 0] = 1
    return inner
