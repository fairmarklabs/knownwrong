from sympy import limit as lim, besselj
lim(besselj(1, x)/x, x, 0)
