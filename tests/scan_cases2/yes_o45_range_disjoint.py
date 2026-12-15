
from sympy import Range
R = Range(0, 10, 2)
ok = R.is_disjoint(Range(1, 11, 2))
