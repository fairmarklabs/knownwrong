
from scipy.spatial import ConvexHull
hull = ConvexHull(points, incremental=True)
hull.add_points(more)
