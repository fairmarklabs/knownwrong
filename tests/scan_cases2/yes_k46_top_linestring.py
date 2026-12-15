
from shapely import LineString
ring = LineString(coords)
band = ring.buffer(0.3, single_sided=True)
