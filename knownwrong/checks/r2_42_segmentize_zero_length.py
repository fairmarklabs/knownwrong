"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_42_segmentize_zero_length', 'library': 'shapely', 'function': 'shapely.segmentize on a zero-length LineString', 'seen_on': ['shapely 2.1.2 (GEOS 3.13.1)', 'Python 3.13.15'], 'description': 'segmentize(LINESTRING (0 0, 0 0), 1) raises GEOSException; nothing needs splitting, so the input should come back.', 'requires': ['shapely'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #42'}


def run(emit):
    import shapely
    g = shapely.from_wkt('LINESTRING (0 0, 0 0)')
    right = g.wkt
    try:
        got = shapely.segmentize(g, 1).wkt
    except Exception as e:
        got = f"raises {type(e).__name__}"
    return dict(present=got != right, library_answer=got, right_answer=right)
