
from scipy.signal import zoom_fft
X = zoom_fft(x, [0, 1], m=1, endpoint=True)
