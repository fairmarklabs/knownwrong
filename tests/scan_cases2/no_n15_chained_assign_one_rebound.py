
from scipy.sparse import coo_array
a = b = coo_array((3, 3))
b = b.tocsr()
b[0, 0] = 1
