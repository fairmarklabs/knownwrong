import scipy.sparse as sp
B = sp.dia_array((d, o), shape=(4, 4)) @ x
