
from scipy.sparse import dia_array
A = dia_array((3, 3))
B = A.tocsr()
del A
A = B
C = A @ B
