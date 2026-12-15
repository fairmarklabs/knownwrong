"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_62_kbins_tiny_range_zero_bins', 'library': 'sklearn', 'function': 'sklearn.preprocessing.KBinsDiscretizer(strategy=quantile).fit / inverse_transform on a column of range 4e-9', 'seen_on': ['scikit-learn 1.9.1', 'Python 3.13.15'], 'description': 'KBinsDiscretizer(n_bins=3, quantile) on [0,1e-9,2e-9,3e-9,4e-9] keeps 0 bins and inverse_transform raises IndexError; it should return values, as the fixed version does with one bin.', 'requires': ['sklearn', 'numpy'], 'timeout_s': 30, 'memory_mb': 700, 'source': 'known_findings.json #62', 'upstream': ['https://github.com/scikit-learn/scikit-learn/issues/35300', 'https://github.com/scikit-learn/scikit-learn/pull/35324', 'https://github.com/scikit-learn/scikit-learn/pull/35368'], 'upstream_state': 'closed, fix not in the installed version', 'severity': 1}


def run(emit):
    import warnings
    import numpy as np
    from sklearn.preprocessing import KBinsDiscretizer
    X = np.array([[0.0], [1e-9], [2e-9], [3e-9], [4e-9]])
    # right answer: a fitted column keeps at least 1 bin (a fix may merge to 1 bin, so the bin count is not tested) and inverse_transform must not raise
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        kb = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile').fit(X)
        got_bins = int(kb.n_bins_[0])
        try:
            kb.inverse_transform(kb.transform(X))
            err = None
        except Exception as e:
            err = type(e).__name__
    return dict(present=(got_bins < 1) or err is not None, library_answer='n_bins_=%d, inverse_transform %s' % (got_bins, 'raises ' + err if err else 'ok'), right_answer='n_bins_>=1, inverse_transform ok')
