"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_30_triangle_excenters', 'library': 'sympy', 'function': 'sympy.geometry.Triangle.excenters', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'Triangle((0,0),(4,0),(0,3)).excenters gives (20,9/4), (-20,9/2), (20,-3/2); the true excenters are (6,6), (3,-3), (-2,2).', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #30', 'upstream': ['https://github.com/sympy/sympy/pull/28262', 'https://github.com/sympy/sympy/issues/31275'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 4}


def run(emit):
    from fractions import Fraction
    from sympy import Point, Triangle
    P = [(Fraction(0), Fraction(0)), (Fraction(4), Fraction(0)), (Fraction(0), Fraction(3))]

    def L(p, q):
        d2 = (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2
        r = Fraction(round(float(d2) ** 0.5))
        assert r * r == d2          # 3-4-5 triangle: the side lengths are exact integers
        return r
    a, b, c = L(P[1], P[2]), L(P[2], P[0]), L(P[0], P[1])   # sides opposite vertices P0, P1, P2
    # excenter opposite vertex k = (sum of signed side * vertex) / (sum of signed sides), the side opposite k taken negative
    right = set()
    for ws in ((-a, b, c), (a, -b, c), (a, b, -c)):
        s = sum(ws)
        right.add((sum(ws[i] * P[i][0] for i in range(3)) / s, sum(ws[i] * P[i][1] for i in range(3)) / s))
    t = Triangle(Point(0, 0), Point(4, 0), Point(0, 3))
    got = set()
    for e in t.excenters.values():
        got.add((Fraction(int(e.x.p), int(e.x.q)), Fraction(int(e.y.p), int(e.y.q))))

    def fmt(s):
        return sorted((str(u), str(v)) for u, v in s)
    return dict(present=got != right, library_answer=fmt(got), right_answer=fmt(right))
