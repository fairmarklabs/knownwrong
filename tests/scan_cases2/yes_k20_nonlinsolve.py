
from sympy import nonlinsolve, symbols
x, y = symbols('x y')
sol = nonlinsolve(eqs, [x, y])
