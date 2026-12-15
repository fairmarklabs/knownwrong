
from scipy.sparse import coo_array
A = coo_array(M)
y = A.T @ v
