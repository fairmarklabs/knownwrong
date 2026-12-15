"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_11_html_unescape_controls', 'library': 'python', 'function': 'html.unescape numeric references to control characters', 'seen_on': ['Python 3.13.15'], 'description': '&#1;, &#127; and &#xfffe; vanish; HTML5 keeps the characters (only 0, surrogates, > 10FFFF become U+FFFD).', 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #11'}


def run(emit):
    import html, re
    s = '&#1;x&#127;y&#xfffe;'
    got = html.unescape(s)
    def h5(m):                                     # HTML5 numeric character reference rules
        t = m.group(1)
        cp = int(t[1:], 16) if t[:1] in 'xX' else int(t)
        if cp == 0 or 0xD800 <= cp <= 0xDFFF or cp > 0x10FFFF:
            return '\ufffd'
        if 0x80 <= cp <= 0x9F:
            try:
                return bytes([cp]).decode('cp1252')
            except UnicodeDecodeError:
                return chr(cp)
        return chr(cp)
    right = re.sub(r'&#([xX][0-9a-fA-F]+|[0-9]+);', h5, s)
    return dict(present=got != right, library_answer=ascii(got), right_answer=ascii(right))
