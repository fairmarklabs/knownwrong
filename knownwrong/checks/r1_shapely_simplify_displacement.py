"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_shapely_simplify_displacement', 'library': 'shapely', 'function': 'shapely.simplify(polygon, tolerance, preserve_topology=True)', 'seen_on': ['shapely 2.1.2 (GEOS 3.13.1)', 'Python 3.13.15'], 'description': 'An original vertex ends up 1.046 from the simplified boundary with tolerance 1 (depends on the ring start).', 'requires': ['shapely'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/shapely/NOTES.md (simplify)'}


def run(emit):
    import shapely
    from shapely import Polygon
    c = [(2, 2), (-1, -3), (4, 1), (4, 4), (2, 3)]; tol = 1
    s = shapely.simplify(Polygon(c), tol, preserve_topology=True)
    ring = list(s.exterior.coords)
    def dseg(p, a, b):                        # exact-formula point-segment distance
        ax, ay = b[0]-a[0], b[1]-a[1]; L = ax*ax + ay*ay
        t = 0 if L == 0 else max(0, min(1, ((p[0]-a[0])*ax + (p[1]-a[1])*ay) / L))
        return ((p[0]-a[0]-t*ax)**2 + (p[1]-a[1]-t*ay)**2) ** 0.5
    disp = max(min(dseg(p, ring[i], ring[i+1]) for i in range(len(ring)-1)) for p in c)
    return dict(present=disp > tol + 1e-12, library_answer=dict(simplified=s.wkt, max_displacement=disp),
                right_answer=f"every original vertex within {tol} of the result (Douglas-Peucker bound)")
