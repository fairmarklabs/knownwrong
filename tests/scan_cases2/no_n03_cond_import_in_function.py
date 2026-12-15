
import html
def f(flag):
    if flag:
        import myhtml as html
    else:
        html = None
    return html.unescape(s)
