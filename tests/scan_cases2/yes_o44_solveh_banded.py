
from scipy.linalg import solveh_banded
x = solveh_banded(ab, b, lower=True)
