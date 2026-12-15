import numpy as np
p = np.poly1d([1, 2])
q, r = divmod(p, np.poly1d([1e-20, 1]))
