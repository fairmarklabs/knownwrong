"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_shapely_make_valid_structure', 'library': 'shapely', 'function': "shapely.make_valid(method='structure')", 'seen_on': ['shapely 2.1.2 (GEOS 3.13.1)', 'Python 3.13.15'], 'description': "make_valid(..., method='structure') returns an invalid MultiPolygon (self-intersection at 0 0).", 'requires': ['shapely'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/shapely/NOTES.md (make_valid)'}


def run(emit):
    import shapely
    p = shapely.from_wkt('POLYGON ((0 0, 0 -2, 1 -2, -1 2, 0 1, 1 -2, 0 0))')
    r = shapely.make_valid(p, method='structure')
    return dict(present=not r.is_valid, library_answer=dict(result=r.wkt, reason=shapely.is_valid_reason(r)),
                right_answer="a valid geometry (the function's contract); validity by GEOS is_valid, audited clean")
