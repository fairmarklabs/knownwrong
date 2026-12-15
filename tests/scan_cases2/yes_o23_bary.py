
from scipy.interpolate import BarycentricInterpolator
P = BarycentricInterpolator(xi, yi)
P.add_xi(x2, y2)
