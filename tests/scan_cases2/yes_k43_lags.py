
from scipy import signal
lags = signal.correlation_lags(len(a), len(b), mode='same')
