
from scipy import signal
corr = signal.correlate2d(img, tmpl, boundary='symm', mode='same')
