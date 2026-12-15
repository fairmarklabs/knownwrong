
import html
async def f(stream, ctx):
    async for html in stream:
        html.unescape(s)
    async with ctx as html:
        html.unescape(s)
