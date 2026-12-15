
from sympy import SOPform, symbols
w, x, y, z = symbols('w x y z')
e = SOPform([w, x, y, z], minterms, dontcares)
