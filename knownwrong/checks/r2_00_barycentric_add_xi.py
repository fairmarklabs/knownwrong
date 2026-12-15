"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_00_barycentric_add_xi', 'library': 'scipy', 'function': 'scipy.interpolate.BarycentricInterpolator.add_xi', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'After add_xi the interpolant is wrong: x^2 data at 0,1 plus (2,4) gives b(1.5) = -3.0 instead of 2.25.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/_round2_check/new_findings.json #00'}


def run(emit):
    from fractions import Fraction as Fr
    from scipy.interpolate import BarycentricInterpolator as B
    b = B([0., 1.], [0., 1.]); b.add_xi([2.], [4.])
    got = float(b(1.5))
    xs, ys, x = [0, 1, 2], [0, 1, 4], Fr(3, 2)
    right = 0
    for i in range(3):          # exact Lagrange form
        t = Fr(ys[i])
        for j in range(3):
            if j != i:
                t *= (x - xs[j]) / Fr(xs[i] - xs[j])
        right += t
    right = float(right)
    return dict(present=not abs(got - right) <= 1e-12, library_answer=got, right_answer=right)
