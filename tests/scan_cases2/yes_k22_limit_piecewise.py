
from sympy import Piecewise, limit, symbols
x = symbols('x')
L = limit(Piecewise((x, x < 2), (5, True)), x, 2, dir='-')
