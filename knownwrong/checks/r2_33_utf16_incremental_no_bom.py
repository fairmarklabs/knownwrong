"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_33_utf16_incremental_no_bom', 'library': 'python', 'function': "codecs incremental decoder for 'utf-16' (and io.TextIOWrapper)", 'seen_on': ['Python 3.13.15'], 'description': "b'a\\x00b\\x00'.decode('utf-16') gives 'ab' but the incremental decoder raises 'Stream does not start with BOM'.", 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #33'}


def run(emit):
    import codecs
    b = b'a\x00b\x00'
    right = b.decode('utf-16')
    try:
        got = codecs.getincrementaldecoder('utf-16')().decode(b, True)
    except Exception as e:
        got = f"raises {type(e).__name__}"
    return dict(present=got != right, library_answer=got, right_answer=right)
