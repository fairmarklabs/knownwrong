
from scipy.ndimage import rank_filter
y = rank_filter(x, 2, footprint=[1, 1, 0, 1, 1])
