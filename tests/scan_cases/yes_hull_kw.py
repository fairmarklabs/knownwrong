from scipy.spatial import ConvexHull
h = ConvexHull(p, incremental=True)
h.add_points(q)
