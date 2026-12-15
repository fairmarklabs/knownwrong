from sympy import limit, besselj, oo, Symbol
x = Symbol('x')
limit(besselj(1, x), x, oo)
