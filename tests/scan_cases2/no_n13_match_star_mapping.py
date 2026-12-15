
import numpy as np
match obj:
    case [*np]:
        np.polydiv(a, b)
    case {**np}:
        np.polydiv(a, b)
