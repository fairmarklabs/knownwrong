
from scipy.sparse import dia_array
D = dia_array((data, [0]), shape=(4, 4))
y = x @ D
