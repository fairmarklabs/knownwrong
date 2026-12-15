
from scipy.signal import lfilter
y, zf = lfilter(b, a, x, zi=zi)
