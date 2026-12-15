"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_48_buffer_single_sided_exception', 'library': 'shapely', 'function': 'shapely buffer(single_sided=True) on a simple open LineString', 'seen_on': ['shapely 2.1.2', 'Python 3.13.15'], 'description': 'LINESTRING (0 -2, -3 -3, 6 -5) is simple, yet buffer(2, single_sided=True) raises GEOSException TopologyException; a polygon is the right answer.', 'requires': ['shapely'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #48', 'upstream': ['https://github.com/libgeos/geos/issues/1310'], 'upstream_state': 'unclear', 'severity': 1}


def run(emit):
    import math
    from fractions import Fraction
    import shapely
    pts = [(0, -2), (-3, -3), (6, -5)]
    # simple by definition: two segments sharing only their middle vertex, i.e. not collinear (cross product nonzero)
    (x0, y0), (x1, y1), (x2, y2) = pts
    cross = Fraction((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))
    assert cross != 0
    line = shapely.from_wkt('LINESTRING (0 -2, -3 -3, 6 -5)')
    try:
        b = line.buffer(2, single_sided=True)
    except Exception as ex:
        return dict(present=True, library_answer='raises ' + type(ex).__name__, right_answer='a polygon')
    length = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
    bound = 2 * length + len(pts) * math.pi * 4
    ok = (not b.is_empty) and b.area <= bound
    return dict(present=not ok, library_answer='polygon of area %.3f' % b.area, right_answer='a polygon of area at most %.1f' % bound)
