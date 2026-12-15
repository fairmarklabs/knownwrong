import scipy.interpolate as si
P = si.BarycentricInterpolator(xi)
P.add_xi(x2)
