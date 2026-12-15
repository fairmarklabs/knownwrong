
from scipy.sparse import coo_array
A = coo_array((3, 3))
set0 = lambda A: A.__setitem__((0, 0), 1) or A[0, 0]
