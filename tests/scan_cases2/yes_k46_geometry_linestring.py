
from shapely.geometry import LineString
ring = LineString([(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)])
band = ring.buffer(0.3, single_sided=True)
