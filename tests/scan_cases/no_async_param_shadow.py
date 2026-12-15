
import html
async def f(html):
    async with html as h:
        return html.unescape(s)
