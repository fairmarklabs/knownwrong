
from sympy import Poly, symbols
x = symbols('x')
r = Poly(x - 1, x).resultant(Poly(x**3 - 2, x))
