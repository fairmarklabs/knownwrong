
try:
    from mylib.compat import unescape
except ImportError:
    def unescape(s): return s
unescape(s)
