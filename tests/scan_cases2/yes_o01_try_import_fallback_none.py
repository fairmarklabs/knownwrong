
try:
    import numpy as np
except ImportError:
    np = None
def div(a, b):
    return np.polydiv(a, b)
