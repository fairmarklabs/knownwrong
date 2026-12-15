
from scipy.interpolate import RegularGridInterpolator
f = RegularGridInterpolator((x,), y, 'cubic')
