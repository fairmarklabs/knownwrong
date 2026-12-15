
import numpy as np
from scipy.spatial import KDTree
pairs = KDTree(pts).query_pairs(0.2, np.inf, 0.1)
