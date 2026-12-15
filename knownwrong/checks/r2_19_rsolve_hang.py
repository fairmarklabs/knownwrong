"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_19_rsolve_hang', 'library': 'sympy', 'function': 'sympy.rsolve, order-3 linear recurrence with initial conditions', 'seen_on': ['sympy 1.14.0', 'Python 3.13.15'], 'description': 'rsolve of y(n) = -y(n-1) - 2y(n-2) + y(n-3) + 5 with y(0..2) = -1,-1,-2 does not return (over 100 s).', 'requires': ['sympy'], 'timeout_s': 20, 'memory_mb': 700, 'hang_means_present': True, 'source': 'new_findings.json #19'}


def run(emit):
    ys = [-1, -1, -2]
    for n in range(3, 10):
        ys.append(-ys[n - 1] - 2 * ys[n - 2] + ys[n - 3] + 5)
    emit("right_answer", f"y(0..9) = {ys} (direct recurrence); a closed form exists (constant coefficients)")
    from sympy import Function, rsolve, symbols
    n = symbols('n', integer=True, nonnegative=True); y = Function('y')
    sol = rsolve(y(n) - (-y(n - 1) - 2 * y(n - 2) + y(n - 3) + 5), y(n), {y(0): -1, y(1): -1, y(2): -2})
    vals = [complex(sol.subs(n, k).evalf()) for k in range(10)]
    ok = all(abs(v - t) < 1e-6 for v, t in zip(vals, ys))
    return dict(present=not ok, library_answer=str(sol)[:200], right_answer=ys)
