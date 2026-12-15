
from sympy import rsolve, Function, symbols
n = symbols('n', integer=True)
y = Function('y')
sol = rsolve(y(n + 2) - y(n), y(n))
