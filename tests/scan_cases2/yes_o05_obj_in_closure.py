
from scipy.sparse import dia_array
def outer(x):
    D = dia_array((data, offs), shape=(3, 3))
    def inner():
        return D @ x
    return inner
