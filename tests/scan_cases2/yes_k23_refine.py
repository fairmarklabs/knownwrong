
from sympy import refine, sqrt, Q, symbols
x = symbols('x', real=True)
e = refine(sqrt(x**3))
