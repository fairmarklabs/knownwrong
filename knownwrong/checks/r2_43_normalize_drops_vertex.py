"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_43_normalize_drops_vertex', 'library': 'shapely', 'function': 'shapely.normalize on polygons with a repeated vertex', 'seen_on': ['shapely 2.1.2 (GEOS 3.13.1)', 'Python 3.13.15'], 'description': 'normalize silently drops one of two repeated vertices for one ring start but keeps it for another.', 'requires': ['shapely'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #43'}


def run(emit):
    import shapely
    ws = ['POLYGON ((0 0, 0 0, 1 0, 0 1, 0 0))', 'POLYGON ((0 0, 0 1, 1 0, 0 0, 0 0))']
    gs = [shapely.from_wkt(w) for w in ws]
    got = [int(shapely.get_num_coordinates(shapely.normalize(g))) for g in gs]
    right = [int(shapely.get_num_coordinates(g)) for g in gs]   # normalising only reorders coordinates
    return dict(present=got != right, library_answer=got, right_answer=right)
