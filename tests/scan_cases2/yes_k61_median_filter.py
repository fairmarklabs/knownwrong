
import scipy.ndimage as ndi
y = ndi.median_filter(x, size=3, mode='mirror')
