
import numpy as np
def deco(f): return f
@deco
def f(x, np=MyNp()):
    return np.polydiv(x, x)
