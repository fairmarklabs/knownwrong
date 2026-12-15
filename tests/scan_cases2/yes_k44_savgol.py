
from scipy.signal import savgol_filter
ys = savgol_filter(y, window_length=10, polyorder=1)
