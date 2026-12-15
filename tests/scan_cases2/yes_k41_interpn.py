
from scipy.interpolate import interpn
v = interpn(points, values, xi, method='cubic')
