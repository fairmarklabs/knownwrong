"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_05_sympy_inradius_sign', 'library': 'sympy', 'function': 'sympy.geometry.Triangle.inradius / incircle / exradii', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'With clockwise vertices the inradius is negative: Triangle((0,0),(0,3),(4,0)).inradius is -1, right 1.', 'requires': ['sympy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #05'}


def run(emit):
    from fractions import Fraction as Fr
    from sympy import Point, Triangle
    P = [(0, 0), (0, 3), (4, 0)]
    got = Triangle(*[Point(*p) for p in P]).inradius
    area = abs(Fr((P[1][0]-P[0][0])*(P[2][1]-P[0][1]) - (P[2][0]-P[0][0])*(P[1][1]-P[0][1]), 2))
    sides = [((P[i][0]-P[i-1][0])**2 + (P[i][1]-P[i-1][1])**2) ** 0.5 for i in range(3)]   # 3, 5, 4 exactly
    right = 2 * area / Fr(int(round(sum(sides))))
    return dict(present=bool(got != right), library_answer=str(got), right_answer=str(right))
