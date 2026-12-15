
from scipy.sparse import coo_array
A = coo_array((3, 3))
class K:
    def set(self, A):
        A[0, 0] = 1
