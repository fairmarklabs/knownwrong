
from scipy.sparse import dok_array
M = dok_array((5, 5))
M[[0, 0], [1, 1]] = [1, 2]
