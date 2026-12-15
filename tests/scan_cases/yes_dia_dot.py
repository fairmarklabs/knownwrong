from scipy.sparse import dia_array
A = dia_array((d, o), shape=(4, 4))
B = A.dot(x)
