
from sympy import Matrix, symbols
lam = symbols('lam')
M = Matrix([[1, 2], [3, 4]])
p = M.charpoly(lam)
