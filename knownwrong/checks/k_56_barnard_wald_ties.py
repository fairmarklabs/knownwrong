"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'k_56_barnard_wald_ties', 'library': 'scipy', 'function': 'scipy.stats.barnard_exact (pooled Wald, tables tying the observed statistic)', 'seen_on': ['scipy 1.18.1', 'Python 3.13.15'], 'description': 'barnard_exact([[1,1],[0,2]]).pvalue returns 0.3125 because a tied Wald statistic differs in the last bit; the exact p-value is 0.5.', 'requires': ['scipy'], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'known_findings.json #56', 'upstream': ['https://github.com/scipy/scipy/issues/18798', 'https://github.com/scipy/scipy/pull/26813'], 'upstream_state': 'open', 'severity': 4}


def run(emit):
    from fractions import Fraction
    from math import comb
    from scipy import stats
    table = [[1, 1], [0, 2]]
    x1, x2 = table[0]; n1 = table[0][0] + table[1][0]; n2 = table[0][1] + table[1][1]

    def t2(a, b):   # squared pooled Wald statistic, exact (0 when the pooled proportion is 0 or 1)
        p = Fraction(a + b, n1 + n2)
        if p in (0, 1):
            return Fraction(0)
        return (Fraction(a, n1) - Fraction(b, n2)) ** 2 / (p * (1 - p) * (Fraction(1, n1) + Fraction(1, n2)))
    obs = t2(x1, x2)
    region = [(a, b) for a in range(n1 + 1) for b in range(n2 + 1) if t2(a, b) >= obs]
    best = Fraction(0)
    for k in range(1, 200):   # grid over the nuisance parameter; includes 1/2, where the maximum is
        pi = Fraction(k, 200)
        pr = sum(comb(n1, a) * comb(n2, b) * pi ** (a + b) * (1 - pi) ** (n1 + n2 - a - b) for a, b in region)
        best = max(best, pr)
    got = float(stats.barnard_exact(table).pvalue)
    right = float(best)
    return dict(present=got < right - 1e-3, library_answer=got, right_answer=right)
