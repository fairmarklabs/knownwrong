
from sympy import Poly, symbols
x = symbols('x')
rts = Poly(2*(x - 2)**3, x).nroots(maxsteps=500)
