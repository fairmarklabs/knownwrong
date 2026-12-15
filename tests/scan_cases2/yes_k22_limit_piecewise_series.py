
from sympy import Piecewise, symbols
from sympy.series import limit
x = symbols('x')
L = limit(Piecewise((x, x < 2), (5, True)), x, 2, '-')
