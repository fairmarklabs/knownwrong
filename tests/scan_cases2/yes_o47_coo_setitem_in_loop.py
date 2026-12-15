
import scipy.sparse as sparse
A = sparse.coo_array((n, n))
for i, j, v in triples:
    A[i, j] = v
