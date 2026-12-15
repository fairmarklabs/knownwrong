"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_07_urljoin_dot_segments', 'library': 'python', 'function': 'urllib.parse.urljoin, network-path reference with dot segments or empty path segments', 'seen_on': ['python 3.13.15', 'Python 3.13.15'], 'description': "urljoin('http://h/', '//n/a/../b') returns 'http://n/a/../b' where RFC 3986 gives 'http://n/b', and urljoin('http://h/a//b/', 'c') collapses the empty segment.", 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #07', 'upstream': ['https://github.com/python/cpython/issues/69589', 'https://github.com/python/cpython/issues/96015', 'https://github.com/python/cpython/pull/126679', 'https://github.com/python/cpython/issues/158767'], 'upstream_state': 'open', 'severity': 3}


def _remove_dots(path):
    # RFC 3986 section 5.2.4
    out = []
    segs = path.split('/')
    for i, s in enumerate(segs):
        last = i == len(segs) - 1
        if s == '.':
            if last:
                out.append('')
        elif s == '..':
            if len(out) > 1:
                out.pop()
            if last:
                out.append('')
        else:
            out.append(s)
    return '/'.join(out)


def _merge(base_path, ref_path):
    return base_path[:base_path.rfind('/') + 1] + ref_path


def run(emit):
    from urllib.parse import urljoin
    cases = [
        ('http://h/', '//n/a/../b', 'http://n' + _remove_dots('/a/../b')),
        ('http://h/', '//n/a/./b', 'http://n' + _remove_dots('/a/./b')),
        ('http://h/a//b/', 'c', 'http://h' + _remove_dots(_merge('/a//b/', 'c'))),
    ]
    got = [urljoin(b, r) for b, r, _ in cases]
    right = [x for _, _, x in cases]
    return dict(present=got != right, library_answer=got, right_answer=right)
