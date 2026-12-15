
import html, numpy as np
with ctx() as (html, np):
    html.unescape(s)
    np.polydiv(a, b)
