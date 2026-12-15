
from scipy.sparse import coo_array
def outer():
    A = coo_array((3, 3))
    def conv():
        nonlocal A
        A = A.tocsr()
    conv()
    A[0, 0] = 1
