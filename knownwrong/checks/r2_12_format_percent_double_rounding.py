"""Audit check (one file per check). Run by knownwrong.audit in its own capped child process."""
CHECK = {'id': 'r2_12_format_percent_double_rounding', 'library': 'python', 'function': "format(float, '.Np%')", 'seen_on': ['Python 3.13.15'], 'description': "x*100 is rounded in binary first, so format(42.445, '.0%') gives '4244%'; exact rounding gives '4245%'.", 'requires': [], 'timeout_s': 30, 'memory_mb': 700, 'hang_means_present': False, 'source': 'new_findings.json #12'}


def run(emit):
    from decimal import Decimal, ROUND_HALF_EVEN
    cases = [(42.445, 0), (20.935, 0), (6.37355, 2)]
    got = [format(x, f'.{d}%') for x, d in cases]
    right = [str((Decimal(x) * 100).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_EVEN)) + '%' for x, d in cases]
    return dict(present=got != right, library_answer=got, right_answer=right)
