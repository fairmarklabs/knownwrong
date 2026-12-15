
from scipy import ndimage
out = ndimage.binary_erosion(img, structure=s, iterations=2, origin=(0, 1))
