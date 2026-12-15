"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_45_lfilter_empty_zi', 'library': 'scipy', 'function': 'scipy.signal.lfilter(b, a, x=empty, zi=zi) and sosfilt on empty input', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'lfilter([2,1],[1,-1],[],zi=[5.0]) returns a final state that is not [5.0] (nan or 10.0), lfilter([1,2],[1],[]) raises and sosfilt of empty input raises; the right answers are zi unchanged and empty outputs.', 'requires': ['scipy', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #45', 'upstream': ['https://github.com/scipy/scipy/issues/26406', 'https://github.com/scipy/scipy/pull/26415', 'https://github.com/scipy/scipy/pull/26408'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 2}


def run(emit):
    import numpy as np
    from scipy.signal import lfilter, sosfilt
    e = np.array([])
    zi = [5.0]          # with no samples the filter state cannot change: right zf is zi
    got = {}
    try:
        zf = lfilter([2, 1], [1, -1], e, zi=zi)[1]
        got['zf'] = [float(z) for z in zf]
    except Exception as ex:
        got['zf'] = 'raises ' + type(ex).__name__
    try:
        got['fir'] = len(lfilter([1, 2], [1], e))
    except Exception as ex:
        got['fir'] = 'raises ' + type(ex).__name__
    try:
        got['sos'] = len(sosfilt(np.array([[1, 0, 0, 1, 0, 0.]]), e))
    except Exception as ex:
        got['sos'] = 'raises ' + type(ex).__name__
    right = dict(zf=[5.0], fir=0, sos=0)
    present = str(got) != str(right)      # nan never equals itself, so compare as text
    return dict(present=present, library_answer=got, right_answer=right)
