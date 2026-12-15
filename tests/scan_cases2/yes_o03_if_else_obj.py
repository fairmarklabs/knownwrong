
from scipy.sparse import coo_array
import numpy as np
if sparse:
    A = coo_array((n, n))
else:
    A = np.zeros((n, n))
A[i, j] = v
