
from scipy.sparse import coo_array
def build():
    global A
    A = coo_array((3, 3))
build()
A[0, 0] = 1
