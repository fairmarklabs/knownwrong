"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_06_punycode_incremental', 'library': 'python', 'function': 'codecs.getincrementaldecoder/encoder("punycode") when input is split in chunks', 'seen_on': ['python 3.13.15', 'Python 3.13.15'], 'description': "Chunked incremental decode of the punycode of e-acute plus euro returns a wrong astral character instead of the one-shot result, and chunked encode of two e-acute gives b'9ca9ca' instead of b'9caa'.", 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #06', 'upstream': ['https://github.com/python/cpython/issues/160308', 'https://github.com/python/cpython/pull/162349', 'https://github.com/python/cpython/issues/64331'], 'upstream_state': 'open', 'severity': 2}


def run(emit):
    import codecs
    text = '\xe9\u20ac'
    data = text.encode('punycode')
    right_dec = data.decode('punycode')
    d = codecs.getincrementaldecoder('punycode')('strict')
    got_dec = d.decode(data[:3]) + d.decode(data[3:], True)
    e = codecs.getincrementalencoder('punycode')()
    got_enc = e.encode('\xe9') + e.encode('\xe9', True)
    right_enc = '\xe9\xe9'.encode('punycode')
    return dict(present=(got_dec != right_dec) or (got_enc != right_enc), library_answer=[ascii(got_dec), str(got_enc)], right_answer=[ascii(right_dec), str(right_enc)])
