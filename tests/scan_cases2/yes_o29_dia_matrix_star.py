
import scipy.sparse as sp
D = sp.dia_matrix((data, [0]), shape=(4, 4))
E = D * D
