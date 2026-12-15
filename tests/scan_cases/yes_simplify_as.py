from shapely import simplify as simp
simp(g, tolerance=0.5, preserve_topology=True)
