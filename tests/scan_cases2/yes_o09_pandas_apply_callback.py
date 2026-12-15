
import html
df['t'] = df['t'].apply(html.unescape)
