"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_46_buffer_single_sided_closed', 'library': 'shapely', 'function': 'shapely.LineString.buffer(d, single_sided=True) on a closed or nearly closed line', 'seen_on': ['shapely 2.1.2', 'Python 3.13.15'], 'description': 'The closed square line buffered single-sided by -0.3 or 0.3 returns the filled square (area 11.56 or 16), far above the area bound of a strip 0.3 wide (about 6).', 'requires': ['shapely'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #46', 'upstream': ['https://github.com/shapely/shapely/issues/2303'], 'upstream_state': 'open', 'severity': 3}


def run(emit):
    import math
    from shapely import LineString
    sq = [(0, 0), (0, 4), (4, 4), (4, 0), (0, 0)]
    cases = [(sq, -0.3), (sq, 0.3), ([(0, 0), (0, 4), (4, 4), (4, 0), (0, 1)], 0.3)]
    res = []
    bad = False
    for pts, d in cases:
        length = sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))
        # a point of the one-sided buffer is within |d| of the line, so it lies in a half rectangle
        # (area |d|*length) of some segment or in a disk round a vertex (area pi*d^2 each): area <= bound
        bound = abs(d) * length + len(pts) * math.pi * d * d
        try:
            a = LineString(pts).buffer(d, single_sided=True).area
        except Exception as ex:
            a = 'raises ' + type(ex).__name__
            bad = True
        else:
            bad = bad or a > bound
        res.append([d, a if isinstance(a, str) else round(a, 3), round(bound, 3)])
    return dict(present=bad, library_answer=res, right_answer='area at most the bound in the last column of each entry')
