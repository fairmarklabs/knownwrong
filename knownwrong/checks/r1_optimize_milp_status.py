"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r1_optimize_milp_status', 'library': 'scipy', 'function': 'scipy.optimize.milp on an infeasible integer problem with an equality row', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': "milp returns status 4 'Solve error' instead of status 2 (infeasible); enumeration shows no feasible point.", 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'audit/optimize/NOTES.md (milp)'}


def run(emit):
    import itertools
    from scipy.optimize import milp, LinearConstraint, Bounds
    r = milp([2, 0, 0, -4], constraints=LinearConstraint([[0, 2, 2, 3]], [-6], [-6]),
             bounds=Bounds([2, 0, -2, -1], [4, 2, -2, 3]), integrality=[1, 1, 1, 1])
    feas = [x for x in itertools.product(range(2, 5), range(0, 3), [-2], range(-1, 4))
            if 2 * x[1] + 2 * x[2] + 3 * x[3] == -6]
    right = 2 if not feas else 0
    return dict(present=r.status != right, library_answer=dict(status=int(r.status), message=r.message),
                right_answer=dict(status=right, feasible_points=len(feas)))
