
import sympy as sp
x = sp.symbols('x')
L = sp.limit(sp.besselj(1, x) / x, x, 0)
