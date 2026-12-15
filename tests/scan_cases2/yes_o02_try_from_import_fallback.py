
try:
    from html import unescape
except ImportError:
    unescape = None
unescape(s)
