
from scipy.sparse import coo_array
A = coo_array((3, 3))
class C:
    def m(self):
        A[[0, 0], [1, 1]] = [1, 2]
