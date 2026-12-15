
html = MyHtml()
def outer():
    import html
    def inner():
        global html
        return html.unescape(s)
    return inner
