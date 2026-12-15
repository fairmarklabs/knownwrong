
from html import unescape
def f():
    global unescape
    unescape = str
    return unescape(s)
