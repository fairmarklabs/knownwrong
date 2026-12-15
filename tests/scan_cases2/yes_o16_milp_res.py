
from scipy.optimize import milp, LinearConstraint, Bounds
res = milp(c=c, constraints=LinearConstraint(A, lb, ub), integrality=np.ones_like(c))
