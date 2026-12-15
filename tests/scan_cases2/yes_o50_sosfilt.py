
from scipy.signal import sosfilt, butter
sos = butter(4, 0.1, output='sos')
y = sosfilt(sos, counts)
