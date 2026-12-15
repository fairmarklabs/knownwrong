
import scipy.sparse.csgraph as csg
L = csg.laplacian(G, normed=True, form='lo')
