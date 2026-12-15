"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_28_concave_hull_not_covering', 'library': 'shapely', 'function': 'shapely.concave_hull(ratio=0) on a polygon', 'seen_on': ['shapely 2.1.2 (GEOS 3.13.1)', 'Python 3.13.15'], 'description': "The 'hull' of a valid polygon leaves 2.0 area units of the input outside it; a hull must cover its input.", 'requires': ['shapely'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #28'}


def run(emit):
    import shapely
    g = shapely.from_wkt('POLYGON ((5 2, 3 6, 6 -2, 6 2, 5 2))')
    h = shapely.concave_hull(g, ratio=0)
    outside = g.difference(h).area
    return dict(present=outside > 1e-9 or not h.covers(g), library_answer=dict(hull=h.wkt, input_area_outside=outside),
                right_answer=dict(input_area_outside=0.0, covers=True))
