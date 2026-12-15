"""The counts the README states are computed here from the package, so a count that went stale fails a test."""
import collections
import os
import re
import unittest

import _path  # noqa: F401
from knownwrong import audit, core, scan_rules

README = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")
WORDS = {"Eighteen": 18}
CLOSED = "closed, fix not in the installed version"


class ReadmeCounts(unittest.TestCase):
    def test_the_counts_in_the_readme(self):
        with open(README, encoding="utf-8") as fh:
            text = fh.read()
        checks = audit.load_checks()
        ids = {c["id"] for c in checks}
        with_rule = {scan_rules.fault_of(r) for r in scan_rules.RULES} & ids
        n_patches = len(core.patches())

        m = re.search(r"The scanner: (\d+) rules for (\d+) of those faults", text)
        self.assertEqual((int(m.group(1)), int(m.group(2))), (len(scan_rules.RULES), len(with_rule)))
        m = re.search(r"(\d+) audited faults? ha(?:s|ve) no rule on purpose", text)
        self.assertEqual(int(m.group(1)), len(ids) - len(with_rule))
        m = re.search(r"The audit: (\d+) checks", text)
        self.assertEqual(int(m.group(1)), len(checks))
        m = re.search(r"^(\w+) replacements\. The exact claim", text, re.M)
        self.assertEqual(WORDS[m.group(1)], n_patches)

        # the Linux runs: in each container the checks that ran and the checks that could not are all the checks
        # (the two numbers themselves are what those runs printed; no test can recompute them here)
        runs = re.findall(r"(\d+)\s+on\s+Python\s+[\d.]+\s+with\s+numpy\s+[\d.]+\s+and\s+scipy\s+[\d.]+\s+"
                          r"\(the\s+other\s+(\d+)\s+need", text)
        self.assertIn(len(runs), (2, 4))         # two containers; the published README states them twice
        for ran, could_not in runs:
            self.assertEqual(int(ran) + int(could_not), len(checks))

        # the opening of the published README (the working copy has no such sentences)
        m = re.search(r"(\d+) of them link to a report already filed with the library \((\d+) open, (\d+) closed with "
                      r"the fix not yet in the installed release, (\d+) marked unclear\)\. The other (\d+) carry no link",
                      text)
        if m is not None:
            linked = [c for c in checks if c.get("upstream")]
            state = collections.Counter(c.get("upstream_state") for c in linked)
            self.assertEqual(set(state), {"open", CLOSED, "unclear"})
            self.assertEqual([int(x) for x in m.groups()],
                             [len(linked), state["open"], state[CLOSED], state["unclear"], len(checks) - len(linked)])
            m = re.search(r"\*\*(\d+) checks\.", text)
            self.assertEqual(int(m.group(1)), len(checks))
            m = re.search(r"carries (\d+) replacements", text)
            self.assertEqual(int(m.group(1)), n_patches)
            for n in re.findall(r"which of the (\d+) faults", text):
                self.assertEqual(int(n), len(checks))


if __name__ == "__main__":
    unittest.main()
