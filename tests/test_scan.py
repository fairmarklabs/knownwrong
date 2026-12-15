"""The scanner: what it reports, what it leaves alone, that its rules match the audit checks and the installed
libraries, and that it stays fast and never raises. tests/scan_cases/ is the corpus of the first hostile check."""
import importlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

import _path  # noqa: F401
from knownwrong import audit, core, scan, scan_rules

CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases")

SAMPLE = '''\
import numpy as np
import scipy.cluster.hierarchy as H
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_array
from scipy import stats
import statistics, html
from sympy import Triangle


def f(a, b, Z, crit, y, kw):
    ok = H.is_isomorphic(a, b)
    c1 = fcluster(Z, 3, criterion="maxclust_monocrit", monocrit=y)
    c2 = fcluster(Z, 3, "distance")
    c3 = fcluster(Z, 3, criterion=crit)
    c4 = fcluster(Z, 3)
    c5 = fcluster(Z, 3, **kw)
    Z2 = linkage(y, "average", optimal_ordering=True)
    Z3 = linkage(y, "average")
    A = coo_array((3, 3))
    A[[0, 0], [1, 1]] = [3, 4]
    B = np.zeros((3, 3))
    B[0, 0] = 1
    p = np.strings.partition(np.array(["b"]), "bc")
    q = np.strings.rpartition(np.array(["b"]), "bc")
    s = stats.boltzmann.sf(49, 0.93, 100)
    r = statistics.correlation([1e200, 2e200], [1, 2])
    t = Triangle((0, 0), (0, 3), (4, 0)).inradius
    u = f"{0.42445:.0%}"
    w = "{:.1%} done".format(0.5)
    x = format(0.5, ".0%")
    z = format(0.5, ".2f")
    return html.unescape("&#1;")
'''

EXPECT = [   # (line, rule, level)
    (11, "r1_cluster_is_isomorphic", "call"),
    (12, "r1_cluster_fcluster_maxclust_monocrit", "call"),
    (12, "r3_01_fcluster_monocrit_length", "call"),
    (14, "r1_cluster_fcluster_maxclust_monocrit", "maybe"),
    (14, "r3_01_fcluster_monocrit_length", "maybe"),
    (16, "r1_cluster_fcluster_maxclust_monocrit", "maybe"),
    (16, "r3_01_fcluster_monocrit_length", "maybe"),
    (17, "patch:scipy-olo:linkage", "call"),
    (20, "r2_23_coo_setitem_duplicates", "maybe"),
    (23, "r2_07_np_strings_partition", "call"),
    (24, "r2_07_np_strings_partition", "call"),
    (25, "r2_16_boltzmann_sf", "call"),
    (26, "k_05_correlation_tiny_inputs", "call"),
    (26, "r2_10_statistics_correlation_overflow", "call"),
    (27, "r2_05_sympy_inradius_sign", "call"),
    (28, "r2_12_format_percent_double_rounding", "call"),
    (29, "r2_12_format_percent_double_rounding", "call"),
    (30, "r2_12_format_percent_double_rounding", "call"),
    (32, "r2_11_html_unescape_controls", "call"),
]

# rules whose own audit check reaches the function in a way the scanner declares out of scope
SILENT_ON_OWN_CHECK = {
    "k_36_lil_dok_true_division": "the check takes the class from a tuple in a loop",
    "k_48_buffer_single_sided_exception": "the check builds its geometry with shapely.from_wkt",
    "k_49_r2_score_constant_float": "the check picks the function with an if-expression",
}


def rules_of(src):
    return [(f["line"], f["rule"].split(":")[0] if not f["rule"].startswith("patch:") else f["rule"], f["level"])
            for f in scan.scan_source(src)]


def found(src, rule):
    return [f for f in scan.scan_source(src) if scan_rules.fault_of(f["rule"]) == scan_rules.fault_of(rule)]


# Corpus cases whose r2_23 finding was a coo_array item assignment through a key of numbers and slices only
# (A[0, 0] = 1, A[0] = 5.0). Such a key names each position once, so repeated positions cannot occur; run on
# 12 Dec 2026 on 2-D and 3-D arrays, stock right. No r2_23 finding since then.
COO_KEY_ONCE = {"coo_from", "n07_nonlocal_rebind", "o06_class_body_obj", "o07_global_assign_then_module_use",
"p22_two_classes_coo_first", "p23_two_classes_dia_first",
                "p54_loop_two_classes_tuple", "y07_coo_copy_setitem", "q111_two_classes_two_arms_setitem",
                "c163_coo_setitem", "c243_coo_setitem", "Dk02_1_entry"}


def coo_key_once(name, rule):
    return name in COO_KEY_ONCE and scan_rules.fault_of(rule) == "r2_23_coo_setitem_duplicates"


_NOW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_now_a_fault.json")
NOW_A_FAULT = json.load(io.open(_NOW, encoding="utf-8")) if os.path.exists(_NOW) else {}


def clean_or_superseded(test, name, src):
    """A corpus case that expects no finding. Twelve older cases were written when shapely.simplify had the
    condition preserve_topology=True and the Piecewise limit rule a condition on the direction; the eleventh check
    showed both conditions wrong (the faults show without them), so those cases must now give exactly that fault."""
    got = scan.scan_source(src)
    if name in NOW_A_FAULT:
        test.assertEqual({scan_rules.fault_of(f["rule"]) for f in got}, {NOW_A_FAULT[name]}, name)
    else:
        test.assertEqual(got, [], name)


# The thirteenth check wrote its cases against the v14 scanner; the repairs it asked for, and "two public paths to
# one object are one name", change these levels (the reason beside each).
THIRTEENTH_LEVELS = {
    "E40_poly_fallback": "call",             # an import with a fallback between two paths to one class
    "C01_ridge_reg_auto_icpt": "maybe",      # sample_weight is passed as a variable, which may hold None
}


class TestScan(unittest.TestCase):
    def test_sample_source(self):
        got = [(f["line"], f["rule"], f["level"]) for f in scan.scan_source(SAMPLE)]
        self.assertEqual(got, EXPECT)

    # ---- the first hostile check's corpus
    def test_corpus_sources_that_must_stay_clean(self):
        man = json.load(io.open(os.path.join(CASES, "manifest.json"), encoding="utf-8"))
        self.assertEqual(len(man["no"]), 32)
        for name in man["no"]:
            with open(os.path.join(CASES, f"no_{name}.py"), encoding="utf-8") as fh:
                got = [[f["line"], f["rule"]] for f in scan.scan_source(fh.read())]
            self.assertEqual(got, man["no_expected"].get(name, []), name)

    def test_corpus_realistic_calls_are_found(self):
        man = json.load(io.open(os.path.join(CASES, "manifest.json"), encoding="utf-8"))
        self.assertEqual(len(man["yes"]), 171)
        missed = []
        for name, rule in man["yes"]:
            with open(os.path.join(CASES, f"yes_{name}.py"), encoding="utf-8") as fh:
                if not found(fh.read(), rule):
                    missed.append(name)
        self.assertEqual(sorted(missed), sorted(list(man["missing_ok"]) + ["coo_from"]))   # reasons: the manifest, COO_KEY_ONCE

    # ---- scopes
    def test_scopes(self):
        clean = [
            "import html\ndef f(html):\n    return html.unescape('x')\n",                       # parameter
            "from html import unescape\ndef unescape(s):\n    return s\nunescape('x')\n",       # later def
            "from html import unescape\nunescape = str.lower\nunescape('x')\n",                 # re-bound
            "import html\nfor html in (1, 2):\n    html.unescape('x')\n",                       # loop variable
            "import html\ny = [html.unescape('x') for html in things]\n",                       # comprehension
            "import html\ng = lambda html: html.unescape('x')\n",                               # lambda
            "def a():\n    import html\ndef b():\n    return html.unescape('x')\n",              # import local to a
            "import html\ndef f():\n    html = make()\n    return html.unescape('x')\n",         # local assignment
            "import html\ndef f():\n    y = html.unescape('x')\n    html = 3\n    return y\n",   # local for the WHOLE body
            "class C:\n    import html\n    def m(self):\n        return html.unescape('x')\n",  # class names are not seen
            "from scipy.sparse import coo_array\nA = coo_array((2, 2))\ndef g(A):\n    A[0, 0] = 1\n",
            "from scipy.sparse import coo_array\nA = coo_array((2, 2))\nA, b = A.tocsr(), 1\nA[0, 0] = 1\n",
            "from scipy.sparse import coo_array\nA = coo_array((2, 2))\n(A := A.tocsr())\nA[0, 0] = 1\n",
            "from scipy.sparse import coo_array\nA = coo_array((2, 2))\nfrom mymod import A\nA[0, 0] = 1\n",
            "from scipy.sparse import coo_array\nA = coo_array((2, 2))\nA += 1\nA[0, 0] = 1\n",
            "def format(x, spec):\n    return spec\nformat(0.125, '.1%')\n",
            "import datetime\nd = datetime.date.today()\ns = f'{d:%Y-%m-%d %%}'\n",
            "from .sub import unescape\nunescape('x')\n",
        ]
        for src in clean:
            self.assertEqual(scan.scan_source(src), [], src)
        hits = [
            ("import html\ndef f():\n    return html.unescape('x')\n", "r2_11_html_unescape_controls"),      # closure
            ("def f():\n    import html\n    return html.unescape('x')\n", "r2_11_html_unescape_controls"),
            ("import html\nu = html.unescape\nu('x')\n", "r2_11_html_unescape_controls"),                  # plain alias
            ("import html\ndef f():\n    global html\n    return html.unescape('x')\n", "r2_11_html_unescape_controls"),
            # the coo keys hold an index list: a key of numbers only cannot repeat a position (12 Dec 2026)
            ("from scipy.sparse import coo_array\ndef f():\n    A = coo_array((2, 2))\n    A[[0, 0], 0] = 1\n",
             "r2_23_coo_setitem_duplicates"),
            ("from scipy.sparse import coo_array\nA = coo_array((2, 2))\ndef f():\n    A[[0, 0], 0] = 1\n",
             "r2_23_coo_setitem_duplicates"),                                                              # closure
            ("from scipy.sparse import coo_array\nC = coo_array\nA = C((2, 2))\nA[[0, 0], 0] = 1\n", "r2_23_coo_setitem_duplicates"),
            ("from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L\n"
             "p = L().fit(X, y).predict_log_proba(Z)\n", "k_52_lda_log_proba_binary"),
        ]
        for src, rule in hits:
            self.assertTrue(found(src, rule), src)

    # ---- what the first hostile check found missing or over-reported in the rules
    def test_rule_conditions(self):
        yes = [
            ("import numpy as np\nnp.polyder([5])\n", "r2_40_polyder_high_order"),
            ("from sklearn.cluster import AgglomerativeClustering as A\nA(2, linkage='average', connectivity=c)\n",
             "r2_32_agglomerative_connectivity_complete"),
            ("import codecs\ncodecs.getreader('UTF16')\n", "r2_33_utf16_incremental_no_bom"),
            ("import codecs\ncodecs.iterdecode(chunks, 'utf-16')\n", "r2_33_utf16_incremental_no_bom"),
            ("open(path, encoding='utf-16').read()\n", "r2_33_utf16_incremental_no_bom"),
            ("import io\nio.TextIOWrapper(raw, 'utf_16')\n", "r2_33_utf16_incremental_no_bom"),
            ("from scipy.sparse.csgraph import laplacian\nlaplacian(A, form='lo')\n", "r1_csgraph_laplacian_function_form"),
            ("from scipy.spatial import KDTree\nKDTree(X).query_pairs(0.5, p=1, eps=0.5)\n", "r1_spatial_query_pairs_eps"),
            ("from scipy.special import roots_genlaguerre\nroots_genlaguerre(400, 0.0)\n", "r2_03_roots_laguerre_nan"),
            ("from numpy.polynomial import Chebyshev\nChebyshev.fromroots([])\n", "r2_38_polynomial_fromroots_empty"),
            ("from sklearn.neighbors import NearestCentroid\nNearestCentroid()\n", "r2_44_pca_arpack_constant"),
            ("import numpy as np\nnp.testing.assert_allclose(a, b)\n", "r2_25_isclose_int64"),
            ("import scipy.sparse as sp\nA = sp.dia_matrix(M)\nB = A * A\n", "r2_06_dia_matmul_zero"),
            ("from scipy.sparse import dia_array\nA = dia_array(M)\ny = A.dot(x)\n", "r2_06_dia_matmul_zero"),
            ("from sklearn.cluster import k_means\nk_means(X, 3, sample_weight=w)\n", "r2_31_kmeans_weighted_more_clusters"),
            ("s = '{:>{w}.1%}'.format(x, w=8)\n", "r2_12_format_percent_double_rounding"),
            ("s = f'{x:>{w}.{d}%}'\n", "r2_12_format_percent_double_rounding"),
            ("from scipy.signal import zoom_fft\nzoom_fft(x, fn, 1, endpoint=True)\n", "r2_41_zoom_fft_m1_endpoint"),
            ("from pdfminer.high_level import extract_text_to_fp\nextract_text_to_fp(a, b, laparams=LA())\n",
             "patch:pdfminer-textboxes"),
            ("from sklearn.linear_model import Ridge\nm = Ridge(solver='sag')\n", "k_50_sag_saga_sample_weight"),
            ("import sympy\nM = sympy.Matrix([[1, 0], [0, 0]])\nN = M ** -1\n", "k_10_matrix_pow_singular"),
        ]
        for src, rule in yes:
            self.assertTrue(found(src, rule), src)
        no = [
            ("from scipy.spatial import KDTree\nKDTree(X).query_pairs(0.5, p=1, eps=0)\n", "r1_spatial_query_pairs_eps"),
            ("from scipy.spatial import KDTree\nKDTree(X).query_pairs(0.5, eps=0.5)\n", "r1_spatial_query_pairs_eps"),
            ("from scipy.spatial import KDTree\nKDTree(X).query_pairs(0.5, 2.0, 0.5)\n", "r1_spatial_query_pairs_eps"),
            ("from sympy.utilities.iterables import partitions\npartitions(6, None, 2)\n", "r2_13_sympy_partitions_empty"),
            ("from scipy.signal import zoom_fft\nzoom_fft(x, fn, 2, endpoint=True)\n", "r2_41_zoom_fft_m1_endpoint"),
            ("from pdfminer.high_level import extract_text_to_fp\nextract_text_to_fp(a, b)\n", "patch:pdfminer-textboxes"),
            ("import codecs\ncodecs.iterdecode(chunks, 'latin-1')\n", "r2_33_utf16_incremental_no_bom"),
            ("open(path, 'w', encoding='utf-16')\n", "r2_33_utf16_incremental_no_bom"),
            ("from shapely.validation import make_valid\nmake_valid(g)\n", "r1_shapely_make_valid_structure"),
            ("from scipy.special import roots_laguerre\nroots_laguerre(363)\n", "r2_03_roots_laguerre_nan"),
            ("from sklearn.linear_model import Ridge\nm = Ridge()\n", "k_50_sag_saga_sample_weight"),
            ("import sympy\nfrom sympy import limit\nlimit(-x**2, x, sympy.oo)\ny = sympy.besselj(0, x)\n",
             "r2_04_sympy_limit_besselj"),
        ]
        for src, rule in no:
            self.assertEqual(found(src, rule), [], src)
        maybe = found("import sympy\nfrom sympy import limit\ne = sympy.besselj(0, x) - 1\nlimit(e, x, 0)\n",
                      "r2_04_sympy_limit_besselj")
        self.assertEqual([f["level"] for f in maybe], ["maybe"])

    # ---- the second hostile check's corpus and demands (build record VERIFY_SCAN2.md)
    def test_second_corpus(self):
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases2")
        man = json.load(io.open(os.path.join(base, "manifest.json"), encoding="utf-8"))
        self.assertEqual((len(man["no"]), len(man["yes"])), (50, 134))
        for name in man["no"]:
            with open(os.path.join(base, f"no_{name}.py"), encoding="utf-8") as fh:
                got = [[f["line"], f["rule"], f["level"]] for f in scan.scan_source(fh.read())]
            want = [w for w in man["no_expected"].get(name, {}).get("findings", []) if not coo_key_once(name, w[1])]
            self.assertEqual(got, want, name)
        missed = []
        for name, rule in man["yes"]:
            with open(os.path.join(base, f"yes_{name}.py"), encoding="utf-8") as fh:
                if not found(fh.read(), rule):
                    missed.append(name)
        self.assertEqual(sorted(missed), sorted(list(man["missing_ok"]) + sorted(COO_KEY_ONCE & {n for n, _ in man["yes"]})))

    def test_type_parameters_and_conversions_hide_or_change_the_call(self):
        clean = [
            "import numpy as np\ndef f[np](x):\n    return np.polydiv(x, x)\n",          # PEP 695 type parameter
            "import html\nclass Box[html]:\n    v = html.unescape(s)\n    def m(self):\n        return html.unescape(s)\n",
            "import html\ntype html = MyHtml\nhtml.unescape(s)\n",                       # type statement
            "s = f'{rate!s:.1%}'\nt = '{0!r:.1%}'.format(rate)\n",                        # a string conversion: not a number format
        ]
        for src in clean:
            self.assertEqual(scan.scan_source(src), [], src)

    def test_two_possible_bindings_give_maybe(self):
        cases = [
            ("try:\n    import numpy as np\nexcept ImportError:\n    np = None\ndef div(a, b):\n    return np.polydiv(a, b)\n",
             "r2_08_polydiv_remainder"),
            ("try:\n    from html import unescape\nexcept ImportError:\n    unescape = None\nunescape(s)\n",
             "r2_11_html_unescape_controls"),
            ("from scipy.sparse import coo_array\nimport numpy as np\nif sparse:\n    A = coo_array((n, n))\nelse:\n"
             "    A = np.zeros((n, n))\nA[i, j] = v\n", "r2_23_coo_setitem_duplicates"),
            ("from html import unescape\nfrom myhtml import *\nunescape(s)\n", "r2_11_html_unescape_controls"),
            ("from html import unescape\nif fast:\n    unescape = quick\nunescape(s)\n", "r2_11_html_unescape_controls"),
            ("import html\nwhile more():\n    html = other()\nhtml.unescape(s)\n", "r2_11_html_unescape_controls"),
            ("import html\nmatch kind:\n    case 1:\n        html = other()\nhtml.unescape(s)\n", "r2_11_html_unescape_controls"),
        ]
        for src, rule in cases:
            got = found(src, rule)
            self.assertEqual([f["level"] for f in got], ["maybe"], src)
            if "coo_array" not in src:
                self.assertIn("another path", got[0]["why"], src)
        # both paths bind the same library thing: an ordinary finding
        both = "try:\n    import html\nexcept ImportError:\n    import html\nhtml.unescape(s)\n"
        self.assertEqual([f["level"] for f in found(both, "r2_11_html_unescape_controls")], ["call"])
        # inside the arm that binds it, the binding is certain
        arm = "if x:\n    import html\n    html.unescape(s)\n"
        self.assertEqual([f["level"] for f in found(arm, "r2_11_html_unescape_controls")], ["call"])

    def test_function_handed_on_as_a_value(self):
        cases = [
            ("import html\nys = list(map(html.unescape, xs))\n", "r2_11_html_unescape_controls"),
            ("from html import unescape\ndf['t'] = df['t'].apply(unescape)\n", "r2_11_html_unescape_controls"),
            ("out = df.to_string(float_format='{:.1%}'.format)\n", "r2_12_format_percent_double_rounding"),
            ("s = '{rate:.1%}'.format_map(d)\n", "r2_12_format_percent_double_rounding"),
            ("import functools, html\nfast = functools.lru_cache(maxsize=None)(html.unescape)\n", "r2_11_html_unescape_controls"),
            ("import html\nnames = sorted(xs, key=html.unescape)\n", "r2_11_html_unescape_controls"),
        ]
        for src, rule in cases:
            self.assertTrue(found(src, rule), src)
        # handed to something that does not call it, or in a form that cannot run: no finding
        for src in ("import html\nprint(html.unescape)\n", "import html\nok = callable(html.unescape)\n",
                    "import html\n@register(html.unescape)\ndef f():\n    pass\n",
                    "import html\nd = {'u': html.unescape}\n", "import html\nassert f is html.unescape\n",
                    "s = '{:.1%}'.format_map(d)\n"):                  # a positional field: format_map raises
            self.assertEqual(scan.scan_source(src), [], src)
        handed = found("import html\nys = list(map(html.unescape, xs))\n", "r2_11_html_unescape_controls")
        self.assertEqual((handed[0]["level"], "handed on" in handed[0]["why"]), ("maybe", True))
        # a rule that needs certain arguments cannot be judged when the function is only handed on
        self.assertEqual(found("from scipy.cluster.hierarchy import fcluster\nr = list(map(fcluster, zs))\n",
                               "r1_cluster_fcluster_maxclust_monocrit"), [])

    def test_rule_conditions_after_the_second_check(self):
        yes = [
            ("import sympy\nM = sympy.Matrix([[1, 0], [0, 0]])\nN = M ** -1\n", "k_10_matrix_pow_singular"),
            ("import sympy\nM = sympy.Matrix([[1, 0], [0, 0]])\nN = M ** k\n", "k_10_matrix_pow_singular"),
            ("import sympy\nM = sympy.Matrix([[1, 0], [0, 0]])\nN = M.pow(-2)\n", "k_10_matrix_pow_singular"),
            ("from scipy.signal import savgol_filter\ny = savgol_filter(x, 10, 3)\n", "k_44_savgol_even_window"),
            ("from scipy.signal import savgol_filter\ny = savgol_filter(x, w, 3)\n", "k_44_savgol_even_window"),
            ("from sklearn.linear_model import ridge_regression\nc = ridge_regression(X, y, 1.0, solver='sag', sample_weight=w)\n",
             "k_50_sag_saga_sample_weight"),
            ("from scipy.ndimage import binary_erosion\nb = binary_erosion(a, s, 2, origin=(0, 1))\n",
             "k_59_binary_erosion_iterations_origin"),
            ("from scipy.sparse import diags_array\nA = diags_array(d)\nB = A @ A\n", "r2_06_dia_matmul_zero"),
            ("import sympy\nN = sympy.diag(1, 0) ** -1\n", "k_10_matrix_pow_singular"),
            ("from sklearn.linear_model import RidgeClassifier\nm = RidgeClassifier(solver='sag')\n", "k_50_sag_saga_sample_weight"),
            ("from scipy.cluster.hierarchy import cut_tree\nt = cut_tree(Z)\n", "k_53_cut_tree_centroid_inversion"),
            ("from sympy import limit, Max\nv = limit(Max(x, 1), x, 1, '+-')\n", "k_25_limit_max_left"),
            ("from sympy.series import limit\nfrom sympy import Piecewise\nv = limit(Piecewise((1, x < 2), (5, True)), x, 2, '-')\n",
             "k_22_limit_piecewise_jump"),
            ("from sympy import satisfiable\nm = satisfiable(e, algorithm='z3')\n", "k_31_satisfiable_ite_dpll2"),
            ("from shapely.geometry import LineString\nring = LineString(pts)\nb = ring.buffer(1, single_sided=True)\n",
             "k_46_buffer_single_sided_closed"),
            ("import codecs\nd = codecs.getincrementaldecoder('Punycode')()\n", "k_06_punycode_incremental"),
            ("import codecs\nfor t in codecs.iterdecode(chunks, 'punycode'):\n    pass\n", "k_06_punycode_incremental"),
            ("from sklearn.preprocessing import minmax_scale\ny = minmax_scale(X32)\n", "k_63_minmax_maxabs_float32_tiny"),
            ("import codecs\nd = codecs.getincrementaldecoder('utf-32')()\n", "r2_33_utf16_incremental_no_bom"),
            ("import numpy as np\np = np.poly1d([1e-9, 1e-9, 5e-9])\nq = np.poly1d([1, 0, 0])\nr = p / q\n", "r2_08_polydiv_remainder"),
            ("from scipy.sparse import coo_array\nA = coo_array(M)\ny = A.T @ v\n", "k_37_coo_vector_matmul_shape"),
            ("from scipy.linalg import eig_banded\nw, v = eig_banded(ab, lower=0)\n", "k_27_eig_banded_1x1"),
        ]
        for src, rule in yes:
            self.assertTrue(found(src, rule), src)
        no = [
            ("import sympy\nM = sympy.Matrix([[1, 0], [0, 0]])\nN = M ** 2\nP = M.pow(3)\n", "k_10_matrix_pow_singular"),
            ("from sklearn.linear_model import ridge_regression\nc = ridge_regression(X, y, 1.0, solver='sag')\n",
             "k_50_sag_saga_sample_weight"),
            ("from scipy.ndimage import binary_erosion\nb = binary_erosion(a, s, 0)\nc = binary_erosion(a, s, 3, origin=0)\n",
             "k_59_binary_erosion_iterations_origin"),
            ("import numpy as np\np = np.poly1d([1, 2, 3])\nq = p / 2\nr = 1.0 / p\n", "r2_08_polydiv_remainder"),
            ("import scipy.sparse as sp\nA = sp.dia_matrix(M)\nB = A * 2\n", "r2_06_dia_matmul_zero"),
            ("from scipy.signal import savgol_filter\ny = savgol_filter(x, 11, 3)\n", "k_44_savgol_even_window"),
            ("from sklearn.linear_model import LogisticRegression\nm = LogisticRegression(solver='saga')\n",
             "k_50_sag_saga_sample_weight"),
            ("from scipy.ndimage import binary_erosion\nb = binary_erosion(a, s)\nc = binary_erosion(a, s, 1)\n",
             "k_59_binary_erosion_iterations_origin"),
            ("from scipy.interpolate import RegularGridInterpolator as R\nf = R(pts, vals, method='quintic')\n",
             "k_41_rgi_cubic_node_values"),
        ]
        for src, rule in no:
            self.assertEqual(found(src, rule), [], src)
        effects = {r: scan_rules.RULES[r].get("effect") for r in
                   ("k_04_fmean_overflow", "k_21_nroots_multiple_root", "k_24_minmax_frac", "k_25_limit_max_left",
                    "k_48_buffer_single_sided_exception", "k_62_kbins_tiny_range_zero_bins")}
        self.assertEqual(set(effects.values()), {"raises"}, effects)

    def test_third_corpus(self):
        """The third hostile check's 233 cases: clean sources, calls that must be found, and the
        level each must have. 'wish' cases are beyond the stated scope; 'missing_ok' cases carry their reason."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases3")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        missing_ok = {"y82_dilation_positional_iter": "no origin is passed: the same check measured that the fault "
                                                      "never shows with origin 0 (300 random cases)"}
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (68, 165, 65))
        for name, src in c["no"].items():
            clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        missing_ok.update(dict.fromkeys(COO_KEY_ONCE & set(c["yes"]), "see COO_KEY_ONCE"))
        self.assertEqual(sorted(set(missed) - set(c["wish"])), sorted(missing_ok))     # a wish may be found or not
        for name, want in c["levels"].items():
            if name in c["wish"]:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if coo_key_once(name, rule):
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_fourth_corpus(self):
        """The fourth hostile check's 129 cases: loops read twice, except arms, finally on the
        way out of a break, with blocks that swallow a raise, factories with a format."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases4")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        missing_ok = {
            "q132_while_true_raise_only_exit_then_code": "the source of this case holds no call at all",
            "h20_filter_queryset_kw": "key= of a queryset filter names a field; nothing calls the function (the "
                                      "check's own item 6 asks for no finding here)",
        }
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (17, 112, 112))
        for name, src in c["no"].items():
            if name not in c["wish"]:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        missing_ok.update(dict.fromkeys(COO_KEY_ONCE & set(c["yes"]), "see COO_KEY_ONCE"))
        self.assertEqual(sorted(set(missed) - set(c["wish"])), sorted(missing_ok))
        for name, want in c["levels"].items():
            if name in c["wish"] or name in missing_ok:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_loops_are_read_twice_and_handlers_start_where_the_body_can_fail(self):
        maybe = [
            "import html\nf = html.unescape\nfor x in xs:\n    f(x)\n    f = len\n",                     # a later pass sees len
            "import html\nf = len\nfor x in xs:\n    f(x)\n    f = html.unescape\n",                     # a later pass sees it
            "import html\nf = html.unescape\nwhile True:\n    if c():\n        break\n    f = len\nf(s)\n",
            "import html\nf = html.unescape\nfor x in xs:\n    if x:\n        f = len\n        continue\n    f(x)\n",
            "import html\nf = html.unescape\nfor x in xs:\n    try:\n        break\n    finally:\n        f = len\nf(s)\n",
            "from html import unescape\ntry:\n    from fastlib import unescape\n    unescape('x')\nexcept Exception:\n    unescape(s)\n",
            "import html\nfrom contextlib import suppress\nf = html.unescape\nif c:\n    f = len\n"
            "    with suppress(ValueError):\n        raise ValueError\nf(s)\n",
            "import html\nimport pytest\nf = len\nfor x in xs:\n    f = html.unescape\n"
            "    with pytest.raises(ValueError):\n        raise ValueError\nf(s)\n",
        ]
        for src in maybe:
            got = found(src, "r2_11_html_unescape_controls")
            self.assertTrue(got and all(f["level"] == "maybe" for f in got), src)
        # the handler runs after f = len (an assignment of a name cannot fail): no call of the library function
        clean = "import html\nf = html.unescape\ntry:\n    f = len\n    risky()\nexcept E:\n    f(s)\n"
        self.assertEqual(scan.scan_source(clean), [])
        # a loop that binds and uses the name in the same pass is still certain
        sure = "for x in xs:\n    import html\n    html.unescape(x)\n"
        self.assertEqual([f["level"] for f in found(sure, "r2_11_html_unescape_controls")], ["call"])
        # a factory with a format
        self.assertTrue(found("from scipy.sparse import diags_array\nA = diags_array(d)\nB = A @ A\n", "r2_06_dia_matmul_zero"))
        self.assertEqual(found("from scipy.sparse import diags_array\nA = diags_array(d, format='csr')\nB = A @ A\n",
                               "r2_06_dia_matmul_zero"), [])
        # deep nesting: read once, names bound in the body uncertain; it must stay fast
        deep = "import html\nf = html.unescape\n" + "".join("    " * i + f"for x{i} in xs:\n" for i in range(40)) \
            + "    " * 40 + "f(s)\n" + "    " * 40 + "f = len\n"
        t = time.perf_counter()
        got = found(deep, "r2_11_html_unescape_controls")
        self.assertLess(time.perf_counter() - t, 20)
        self.assertEqual([f["level"] for f in got], ["maybe"])

    def test_fifth_corpus(self):
        """The fifth hostile check's cases: errors that leave a try from inside an if or a
        loop, finally parts reached by break, continue, return and raise, chains of re-bindings in a loop,
        handed-on functions."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases5")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        # These five cases take "f = html.unescape" as unable to raise. The same check's cases t06 and t36 take
        # it as able to (reading an attribute can raise), and that is the rule the scanner states: the state
        # before that statement counts too, so the finding is "maybe", not "call".
        attribute_can_raise = {"t07_nested_try_finally_restores", "t22_finally_reads_break_state_b",
                               "t32_finally_after_return", "t33_finally_after_break", "w08_with_raise_swallowed"}
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (32, 121, 121))
        wish = c.get("wish", {})
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), [])
        for name, want in c["levels"].items():
            if name in wish:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if name in attribute_can_raise:
                    self.assertEqual((name, level, sorted(g[1] for g in got)), (name, "call", ["maybe"]))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_sixth_corpus(self):
        """The sixth hostile check's cases: with blocks that end in return, match guards, tuple
        targets, star-imports, annotations, class bodies, except*, while tests, errors past a finally part."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases6")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        # Both were written when an except arm of a body that cannot raise was still read (with uncertain names).
        # The rule now: such an arm is not reached. Then only the return reaches the finally part: "call".
        arm_not_reached = {"t81_tryelse_return_finally", "t99_return_in_try_no_finally_outer_finally"}
        # These two pass a VARIABLE for an argument the fault needs to be given and not None (sample_weight=w). The
        # seventh check showed that the text cannot tell whether w is None: "maybe", as the MAYBE paragraph says.
        variable_may_be_none = {"d_kmeans_fit_weight", "d_kmeans_chain_pos"}
        # The ninth check showed these two to be no fault: saga without an l1 part, and m*k not below n.
        no_fault = {"d_logreg_saga", "d_partitions_m"}
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (71, 184, 184))
        wish = c.get("wish", {})
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), sorted(no_fault))
        for name, want in c["levels"].items():
            if name in wish:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if name in arm_not_reached:
                    self.assertEqual((name, level, sorted(g[1] for g in got)), (name, "maybe", ["call"]))
                    continue
                if name in variable_may_be_none:
                    self.assertEqual((name, level, sorted(g[1] for g in got)), (name, "call", ["maybe"]))
                    continue
                if name in no_fault:
                    self.assertEqual((name, sorted(got)), (name, []))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_seventh_corpus(self):
        """The seventh hostile check's cases: 227 programs written the ordinary way over 90
        rules, 86 on code that nothing reaches, 30 of the re-bound-in-mid-flow kind (those are under 'wish')."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases7")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (133, 210, 210))
        wish = c.get("wish", {})
        # c216 expects nothing for np.char.title(arr); the tenth check showed that title cuts a lengthened result
        # as upper does (the numpy-strings-case replacement proves the same), so it is a finding now.
        for name, src in c["no"].items():
            if name == "c216_np_char_title":
                self.assertEqual([f["rule"] for f in scan.scan_source(src)], ["r2_24_np_strings_upper_width:other_case"])
            elif name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        # c116: m*k is not below n, no fault (ninth check). c162: a lil array divided by 2.0 is right (fourteenth).
        # c163: see COO_KEY_ONCE
        self.assertEqual(sorted(set(missed) - set(wish)), ["c116_partitions_m_k", "c162_lil_div", "c163_coo_setitem"])
        for name, want in c["levels"].items():
            # c033 passes preserve_topology as a variable and expects "maybe"; that condition is gone: "call".
            # c213 passes force_finite as a variable: that condition is gone too (thirteenth check): "call".
            if name in wish or name in ("c116_partitions_m_k", "c061_lr_saga", "c063_lr_var", "c033_simplify_var",
                                        "c034_simplify_star", "c166_lim_pw_var", "c213_r2_ff_var",
                                        "c162_lil_div", "c174_milp",        # see above; integrality as a variable
                                        "c163_coo_setitem"):
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_seventh_check_s_four_ordinary_faults(self):
        level = lambda src: sorted(f["level"] for f in scan.scan_source(src))                    # noqa: E731
        # M1: an argument that must be given and not None, passed as a variable
        self.assertEqual(level("from sympy.utilities.iterables import partitions\ndef parts(n, m=None, k=None):\n"
                               "    return list(partitions(n, m=m, k=k))\n"), ["maybe"])
        self.assertEqual(level("from sympy.utilities.iterables import partitions\nx = list(partitions(6, m=2, k=2))\n"),
                         ["call"])
        self.assertEqual(level("from sympy.utilities.iterables import partitions\nx = list(partitions(6, m=None, k=2))\n"), [])
        # M2: the truth test of an if can raise (bool() of an array), so the except arm is reached
        self.assertEqual(level("import numpy as np\ndef is_set(flag):\n    try:\n        if flag:\n            return True\n"
                               "        return False\n    except ValueError:\n        return bool(np.isclose(flag, 1).all())\n"),
                         ["call"])
        # M3: a finally part that returns (or continues) cancels the break that entered it
        self.assertEqual(level("import html\ndef f(s):\n    while True:\n        try:\n            break\n        finally:\n"
                               "            return 0\n    html.unescape(s)\n"), [])
        self.assertEqual(level("import html\ndef f(s):\n    while True:\n        try:\n            break\n        finally:\n"
                               "            continue\n    html.unescape(s)\n"), [])
        self.assertEqual(level("import html\ndef f(s):\n    while True:\n        try:\n            break\n        finally:\n"
                               "            pass\n    html.unescape(s)\n"), ["call"])
        # M4: the name of "except E as name" is unbound again at the end of the arm
        self.assertEqual(level("import html\nerr = None\ntry:\n    connect()\nexcept OSError as err:\n    pass\n"
                               "try:\n    last = err\nexcept NameError:\n    html.unescape(s)\n"), ["call"])

    def test_eighth_corpus(self):
        """The eighth hostile check's cases: 260 on rule conditions over 51 rules, 104 on names
        and reach, 68 on unreachable code and statements that cannot raise, 20 of the re-bound kind (wish)."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases8")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (129, 323, 323))
        wish = c.get("wish", {})
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), ["c061_lr_saga", "c063_lr_var"])     # saga without an l1 part: no fault (ninth check)
        for name, want in c["levels"].items():
            # c033 passes preserve_topology as a variable and expects "maybe"; that condition is gone: "call".
            # c213 passes force_finite as a variable: that condition is gone too (thirteenth check): "call".
            if name in wish or name in ("c116_partitions_m_k", "c061_lr_saga", "c063_lr_var", "c033_simplify_var",
                                        "c034_simplify_star", "c166_lim_pw_var", "c213_r2_ff_var",
                                        "c162_lil_div", "c174_milp"):       # see above; integrality as a variable
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_eighth_check_s_ordinary_faults(self):
        level = lambda src: sorted(f["level"] for f in scan.scan_source(src))                    # noqa: E731
        P = "from sympy.utilities.iterables import partitions\n"
        # N1: the name of an except arm is unbound also when a break leaves the arm
        self.assertEqual(level("import html\nwhile True:\n    try:\n        go()\n    except OSError as err:\n        break\n"
                               "try:\n    last = err\nexcept NameError:\n    html.unescape(s)\n"), ["call"])
        # N2: partitions with only one of m, k: the fault shows below 1; one finding per place
        self.assertEqual(level(P + "r = list(partitions(3, k=0))\n"), ["call"])
        self.assertEqual(level(P + "r = list(partitions(3, m=0))\n"), ["call"])
        self.assertEqual(level(P + "r = list(partitions(n, k=kmax))\n"), ["maybe"])
        self.assertEqual(level(P + "r = list(partitions(6, k=2))\n"), [])
        self.assertEqual(level(P + "r = list(partitions(n, m=m, k=k))\n"), ["maybe"])
        self.assertEqual(level(P + "r = list(partitions(n, *rest))\n"), ["maybe"])
        # N3: zoom_fft with m left out takes len(x)
        Z = "from scipy.signal import zoom_fft\n"
        self.assertEqual(level(Z + "r = zoom_fft(x, fn, endpoint=True)\n"), ["maybe"])
        self.assertEqual(level(Z + "r = zoom_fft(x, fn, 1, endpoint=True)\n"), ["call"])
        self.assertEqual(level(Z + "r = zoom_fft(x, fn, 8, endpoint=True)\n"), [])
        self.assertEqual(level(Z + "r = zoom_fft(x, fn)\n"), [])
        # N4, N5: every sympy matrix class; bool_map through sympy.logic
        self.assertEqual(level("from sympy import SparseMatrix, symbols\nx = symbols('x')\n"
                               "v = SparseMatrix([[1, 0], [0, 2]]).charpoly(x)\n"), ["call"])
        self.assertEqual(level("import sympy\nv = sympy.ImmutableDenseMatrix(rows).charpoly()\n"), ["call"])
        self.assertEqual(level("import sympy\nw = sympy.SparseMatrix([[1, 0], [0, 0]]) ** -1\n"), ["maybe"])
        self.assertEqual(level("from sympy.logic import bool_map\nv = bool_map(a, b)\n"), ["call"])
        # N6: a handed-on function whose fault needs certain arguments; ruled out where the form shows them
        self.assertEqual(level("import functools\nimport numpy as np\nmed = functools.partial(np.quantile, q=0.5)\n"), ["maybe"])
        self.assertEqual(level("from scipy import signal\nout = list(map(signal.correlate2d, a, b))\n"), [])
        self.assertEqual(level("import functools\nfrom scipy import signal\nc = functools.partial(signal.correlate2d, mode='full')\n"), [])
        self.assertEqual(level("import functools\nfrom scipy import signal\nc = functools.partial(signal.correlate2d, mode='same')\n"), ["maybe"])
        # N7: a literal before *args is read
        F = "from scipy.cluster.hierarchy import fcluster\n"
        self.assertEqual(level(F + "r = fcluster(Z, 3, 'distance', *rest)\n"), [])
        self.assertEqual(level(F + "r = fcluster(Z, 3, 'maxclust_monocrit', *rest)\n"), ["call", "call"])   # r1, r3_01
        self.assertEqual(level(F + "r = fcluster(Z, 3, *rest)\n"), ["maybe", "maybe"])                     # r1, r3_01
        # N8: a complex number or a boolean is a plain number too
        self.assertEqual(level("import scipy.sparse as sp\nU = -1j * sp.diags(v)\n"), [])
        self.assertEqual(level("import scipy.sparse as sp\nU = sp.diags(v) * True\n"), [])
        self.assertEqual(len(level("import scipy.sparse as sp\nU = sp.diags(v) @ sp.diags(w)\n")), 1)
        # N9: annotations run when the statement runs, unless the file makes them lazy
        self.assertEqual(level("import numpy as np\ndef f(x: np.polyder([1, 2, 3])):\n    return x\n"), ["call"])
        self.assertEqual(level("import numpy as np\ny: np.polyder([1, 2]) = 1\n"), ["call"])
        self.assertEqual(level("from __future__ import annotations\nimport numpy as np\ndef f(x: np.polyder([1, 2, 3])):\n"
                               "    return x\n"), [])
        self.assertEqual(level("import numpy as np\ndef f():\n    y: np.polyder([1, 2]) = 1\n"), [])
        # N10: in a class body a plain assignment can raise (enum.Enum)
        self.assertEqual(level("import enum\nimport html\nclass Color(enum.Enum):\n    RED = 1\n    try:\n        RED = 2\n"
                               "    except TypeError:\n        html.unescape('&amp;')\n"), ["call"])
        # N11: a flag by its truth, an integer option also against True, never 1.0 against 1
        self.assertEqual(level("from scipy.linalg import eig_banded\nw, v = eig_banded(a, lower=0.0)\n"), ["call"])
        self.assertEqual(level("from scipy.ndimage import binary_erosion\nb = binary_erosion(a, s, iterations=True, origin=1)\n"), [])
        self.assertEqual(level(Z + "r = zoom_fft(x, fn, 1.0, endpoint=True)\n"), [])

    def test_other_public_paths_to_the_same_object(self):
        level = lambda src: sorted(f["level"] for f in scan.scan_source(src))                    # noqa: E731
        self.assertEqual(level("from scipy.stats.distributions import geom\nv = geom.isf(q, p)\n"), ["call"])
        self.assertEqual(level("from scipy.linalg.decomp import eig_banded\nw, v = eig_banded(a)\n"), ["call"])
        self.assertEqual(level("from scipy.signal.signaltools import correlate2d\nc = correlate2d(a, b, 'same')\n"), ["call"])
        self.assertEqual(level("from scipy.signal.signaltools import correlate2d\nc = correlate2d(a, b)\n"), [])
        self.assertEqual(len(level("from sympy.polys import Poly\nr = Poly(f).resultant(Poly(g))\n")), 1)
        self.assertEqual(level("from sympy import MutableMatrix\nv = MutableMatrix(rows).charpoly()\n"), ["call"])
        self.assertEqual(level("from scipy.signal._signaltools import correlate2d\nc = correlate2d(a, b, 'same')\n"), [])
        # every alias points at a name some rule lists, and (where the library is installed) at the same object
        listed = {n for r in scan_rules.RULES.values() for n in r.get("calls", ())} | set(scan_rules.FACTORIES)
        classes = {c for r in scan_rules.RULES.values() for k in ("methods", "attributes", "ops") for c, _ in r.get(k, ())}
        self.assertGreater(len(scan_rules.ALIAS_OF), 40)
        for alias, name in scan_rules.ALIAS_OF.items():
            self.assertIn(name, listed, alias)
            self.assertIn(alias, listed, alias)
        for alias, name in scan_rules.CLASS_ALIAS_OF.items():
            self.assertIn(name, classes, alias)
            self.assertIn(alias, classes, alias)
        import importlib

        def obj(dotted):
            parts = dotted.split(".")
            for i in range(len(parts) - 1, 0, -1):
                try:
                    o = importlib.import_module(".".join(parts[:i]))
                except Exception:
                    continue
                for a in parts[i:]:
                    o = getattr(o, a)
                return o
            raise ImportError(dotted)
        import warnings
        checked = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for alias, name in list(scan_rules.ALIAS_OF.items()) + list(scan_rules.CLASS_ALIAS_OF.items()):
                try:
                    a, b = obj(alias), obj(name)
                except Exception:
                    continue                               # another library version: the alias simply never matches
                checked += 1
                self.assertTrue(a is b or a == b, (alias, name))      # bound methods of one instance are equal, not identical
        self.assertGreater(checked, 40)

    def test_ninth_corpus(self):
        """The ninth hostile check's cases: rules without conditions against their audit
        checks, the repairs after the eighth check, operators, objects and format rules."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases9")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        # These four expect "call" where an argument that must be given is passed as a VARIABLE (sample_weight=w,
        # connectivity=A): "maybe", by the rule for such arguments. The check's own report says so for two of them.
        variable = {"l46_ridge_func", "d16_sklearn_cluster_kmeans_mod", "o48_feature_agglo", "o49_linkage_tree"}
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (89, 192, 192))
        wish = c.get("wish", {})
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), [])
        for name, want in c["levels"].items():
            if name in wish:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if name in variable:
                    self.assertEqual((name, level, sorted(g[1] for g in got)), (name, "call", ["maybe"]))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_ninth_check_s_ordinary_faults(self):
        level = lambda src: sorted(f["level"] for f in scan.scan_source(src))                    # noqa: E731
        # O2: the same tree code behind FeatureAgglomeration and linkage_tree
        C = "from sklearn.cluster import FeatureAgglomeration, linkage_tree\n"
        self.assertEqual(level(C + "m = FeatureAgglomeration(2, linkage='complete', connectivity=A)\n"), ["maybe"])
        self.assertEqual(level(C + "m = FeatureAgglomeration(2, linkage='complete', connectivity=[[0, 1], [1, 0]])\n"), ["call"])
        self.assertEqual(level(C + "ch = linkage_tree(X, connectivity=A, linkage='complete')\n"), ["maybe"])
        self.assertEqual(level(C + "ch = linkage_tree(X, A)\n"), ["maybe"])                  # its default linkage is complete
        self.assertEqual(level(C + "ch = linkage_tree(X, connectivity=A, linkage='ward')\n"), [])
        self.assertEqual(level(C + "ch = linkage_tree(X)\n"), [])
        self.assertEqual(level(C + "m = FeatureAgglomeration(2, connectivity=A)\n"), [])     # its default linkage is ward
        # O3: saga needs an l1 part; LogisticRegressionCV has the fault too
        R = "from sklearn.linear_model import LogisticRegression, LogisticRegressionCV\n"
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga')\n"), [])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', l1_ratio=0)\n"), [])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', l1_ratio=0.5)\n"), ["call"])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', penalty='l1')\n"), ["call"])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', penalty='elasticnet', l1_ratio=0.5)\n"), ["call"])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', l1_ratio=r)\n"), ["maybe"])
        self.assertEqual(level(R + "m = LogisticRegression(solver='liblinear', penalty='l1')\n"), [])
        self.assertEqual(level(R + "cv = LogisticRegressionCV(solver='saga', l1_ratios=[1])\n"), ["call"])
        self.assertEqual(level(R + "cv = LogisticRegressionCV(solver='saga')\n"), [])
        # O4: other public paths of the functions that build a followed object
        self.assertEqual(level("from sympy.matrices import eye\nc = eye(3).charpoly()\n"), ["call"])
        self.assertEqual(len(level("from scipy.sparse.construct import diags\ny = diags(v) @ x\n")), 1)
        # O5: m and k both written out with n: the fault needs m*k below n
        P = "from sympy.utilities.iterables import partitions\n"
        self.assertEqual(level(P + "r = list(partitions(10, m=5, k=5))\n"), [])
        self.assertEqual(level(P + "r = list(partitions(6, m=2, k=2))\n"), ["call"])
        self.assertEqual(level(P + "r = list(partitions(n, m=2, k=2))\n"), ["call"])
        self.assertEqual(level(P + "r = list(partitions(6, 2, 3))\n"), [])
        # a flag compares by truth, None included
        self.assertEqual(level("from scipy.linalg import eig_banded\nw, v = eig_banded(a, lower=None)\n"), ["call"])
        self.assertEqual(level("from scipy.linalg import eig_banded\nw, v = eig_banded(a, lower=True)\n"), [])

    def test_tenth_corpus(self):
        """The tenth hostile check's cases: every rule against its audit check, sibling
        functions, the repairs after the ninth check."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases10")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        # The check's own report corrects four of its answers (an operator finding is always "maybe"; .pow(-1) as
        # a method is "call"); c045 passes the ratio of concave_hull as a variable, which is "maybe" under the
        # condition the same check asked for.
        level_is = {"c253_lil_mul": "maybe", "m29_lil_rmul": "maybe", "m30_lil_imul": "maybe", "h14": "call",
                    "c045_plain_r2_28_concave_hull_n": "maybe"}
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (187, 240, 232))
        wish = c.get("wish", {})
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        # c033 calls milp without integrality: no integer variables, no fault (fourteenth check)
        # c243: see COO_KEY_ONCE
        self.assertEqual(sorted(set(missed) - set(wish)), ["c033_plain_r1_optimize_milp_sta", "c243_coo_setitem"])
        for name, want in c["levels"].items():
            if name in wish or name in ("c033_plain_r1_optimize_milp_sta", "c243_coo_setitem"):
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if name in level_is:
                    self.assertEqual((name, sorted(g[1] for g in got)), (name, [level_is[name]]))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_tenth_check_s_rule_faults(self):
        def level(src):
            return sorted(f["level"] for f in scan.scan_source(src))

        def rules(src):
            return sorted(f["rule"] for f in scan.scan_source(src))
        # O1: the ranked method takes another path
        self.assertEqual(level("import statistics\nr = statistics.correlation(x, y, method='ranked')\n"), [])
        self.assertEqual(rules("import statistics\nr = statistics.correlation(x, y)\n"),         # two faults, two findings
                         ["k_05_correlation_tiny_inputs", "r2_10_statistics_correlation_overflow"])
        # O2 to O7, O10 to O13: functions that show the same fault as the audited one, each with its own rule
        for src, rule in (
                ("import numpy as np\nr = np.strings.swapcase(a)\n", "r2_24_np_strings_upper_width:other_case"),
                ("import numpy as np\nr = np.char.title(a)\n", "r2_24_np_strings_upper_width:other_case"),
                ("from scipy.special import hankel2\nr = hankel2(10, 0.1)\n", "r2_34_hankel1_real_part:hankel2"),
                ("from scipy.stats import boltzmann\nr = boltzmann.logsf(49, 0.93658, 100)\n", "r2_16_boltzmann_sf:logsf"),
                ("from scipy.stats import triang\nr = triang.logsf(x, c)\n", "r2_17_triang_sf:logsf"),
                ("from scipy.stats import zipf\nr = zipf.isf(0.5, 1.01)\n", "r2_18_zipf_ppf_hang:isf"),
                ("from scipy.special import eval_gegenbauer\nr = eval_gegenbauer(v, a, x)\n", "k_13_hyp2f1_eval_chebyt:siblings"),
                ("from scipy.special import beta\nr = beta(a, b)\n", "k_14_betaln_small_a_large_b:beta"),
                ("from scipy.sparse import lil_array\nA = lil_array(a)\nB = A.multiply(100)\n", "r2_37_lil_int8_scalar_mul:multiply"),
                ("from sklearn.decomposition import KernelPCA\nm = KernelPCA(1, eigen_solver='arpack')\n", "r2_44_pca_arpack_constant:kernel"),
                ("from sklearn.decomposition import KernelPCA\nm = KernelPCA(2)\n", "r2_44_pca_arpack_constant:kernel_auto"),
                ("from scipy.signal import ZoomFFT\nz = ZoomFFT(n, fn, 1, endpoint=True)\n", "r2_41_zoom_fft_m1_endpoint:class"),
                ("import sympy\nc = sympy.Matrix(a).berkowitz_charpoly()\n", "r2_14_sympy_charpoly_typeerror:berkowitz"),
                ("from shapely import LineString\nr = LineString(c).segmentize(1)\n", "r2_42_segmentize_zero_length:method"),
                ("from shapely import Polygon\nr = Polygon(c).normalize()\n", "r2_43_normalize_drops_vertex:method"),
                ("from shapely.geometry import Polygon\nr = Polygon(c).simplify(1)\n", "r1_shapely_simplify_displacement:method"),
                ("from sympy import Limit, besselj\nr = Limit(besselj(0, x) - 1, x, 0).doit()\n", "r2_04_sympy_limit_besselj:Limit"),
                ("from sympy import Limit, Piecewise\nr = Limit(Piecewise((1, x < 0), (2, True)), x, 0, '-').doit()\n",
                 "k_22_limit_piecewise_jump:Limit")):
            self.assertEqual(rules(src), [rule], src)
            self.assertTrue(scan_rules.RULES[rule].get("related"), rule)        # the report says it is a sibling
        self.assertEqual(level("from sklearn.decomposition import KernelPCA\nm = KernelPCA(1, eigen_solver='dense')\n"), [])
        self.assertEqual(level("from scipy.signal import ZoomFFT\nz = ZoomFFT(n, fn, 8, endpoint=True)\n"), [])
        self.assertEqual(level("from shapely import Polygon\nr = Polygon(c).simplify(1, preserve_topology=False)\n"), ["call"])
        self.assertEqual(level("from sympy import Limit\nr = Limit(sin(x) / x, x, 0).doit()\n"), [])
        # O14, O15: penalty by position; elasticnet needs an l1 share above 0
        R = "from sklearn.linear_model import LogisticRegression\n"
        self.assertEqual(level(R + "m = LogisticRegression('l1', solver='saga')\n"), ["call"])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', penalty='elasticnet', l1_ratio=0)\n"), [])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', penalty='elasticnet')\n"), [])
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', penalty='elasticnet', l1_ratio=0.5)\n"), ["call"])
        # O16: ratio 1 is the convex hull
        self.assertEqual(level("import shapely\nh = shapely.concave_hull(g, ratio=1)\n"), [])
        self.assertEqual(level("import shapely\nh = shapely.concave_hull(g, ratio=0.3)\n"), ["call"])
        self.assertEqual(level("import shapely\nh = shapely.concave_hull(g)\n"), ["call"])
        # +0.5 is a number written out
        self.assertEqual(level(R + "m = LogisticRegression(solver='saga', l1_ratio=+0.5)\n"), ["call"])

    def test_the_report_says_when_a_function_is_a_sibling_of_the_audited_one(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "s.py"), "w", encoding="utf-8") as fh:
            fh.write("from scipy.special import hankel1, hankel2\na = hankel1(10, 0.1)\nb = hankel2(10, 0.1)\n")
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            r = scan.scan([d])
        finally:
            sys.stdout = old
        text = buf.getvalue()
        self.assertEqual([f["related"] != "" for f in r["findings"]], [False, True])
        self.assertEqual(text.count("this is not the audited function itself"), 1)
        self.assertIn("2 findings on 2 lines in 1 file", text)
        self.assertIn("functions with 1 known fault ", text)

    def test_eleventh_corpus(self):
        """The eleventh hostile check's cases: the sibling rules, the rules the tenth check did
        not finish, programs written the ordinary way around them."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases11")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        # E13 passes preserve_topology as a variable and expects "maybe": the same check showed that the condition
        # is wrong, so it is "call". R07 passes dontcare as a variable: "maybe", by the rule for such arguments.
        # The twelfth check showed two more conditions wrong. E81 passes the direction of a limit with Max as a
        # variable: the direction is no condition any more, "call". E89 is KernelPCA(*a): the number of components
        # may be in *a, "maybe". E35 is KernelPCA() with nothing passed: all components, the dense solver, no fault.
        level_is = {"E13_obj_flag_var": "call", "R07_k33_simplify_logic": "maybe", "E18_lil_var_factor": "maybe",
                    "E81_Limit_dir_var": "call", "E89_kpca_args_star": "maybe",
                    "E05_try_fallback_both_rule": "call"}    # two public paths to one function are one name
        now_clean = {"E35_kpca_default"}
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (37, 114, 114))
        wish = c.get("wish", {})
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), sorted(now_clean))
        for name, want in c["levels"].items():
            if name in wish or name in now_clean:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if name in level_is:
                    self.assertEqual((name, sorted(g[1] for g in got)), (name, [level_is[name]]))
                    continue
                if name in NOW_A_FAULT:
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_eleventh_check_s_faults(self):
        def level(src):
            return sorted(f["level"] for f in scan.scan_source(src))

        def rules(src):
            return sorted(f["rule"] for f in scan.scan_source(src))
        # 16: a keyword-only parameter cannot hide in *args
        self.assertEqual(level("from scipy.signal import zoom_fft\ny = zoom_fft(*a)\n"), [])
        self.assertEqual(level("from scipy.signal import zoom_fft\ny = zoom_fft(*a, **k)\n"), ["maybe"])
        self.assertEqual(level("from sklearn.linear_model import LogisticRegression\nm = LogisticRegression(*a)\n"), [])
        self.assertEqual(rules("from sklearn.decomposition import KernelPCA\nm = KernelPCA(*a)\n"),
                         ["r2_44_pca_arpack_constant:kernel_auto"])
        self.assertEqual(level("from sklearn.decomposition import KernelPCA\nm = KernelPCA(*a)\n"), ["maybe"])
        # 4, 9: two conditions that were wrong
        L = "from sympy import limit, Piecewise\n"
        self.assertEqual(rules(L + "r = limit(Piecewise((1, x <= 0), (2, True)), x, 0)\n"), ["k_22_limit_piecewise_jump"])
        self.assertEqual(level("import shapely\nr = shapely.simplify(poly, 1, preserve_topology=False)\n"), ["call"])
        # 2, 5, 6, 7, 10, 11, 12, 13: relatives, each with its own rule and a "related" text
        for src, rule, lev in (
                ("from scipy.special import eval_sh_chebyu\ny = eval_sh_chebyu(16.86, 0.138)\n", "k_13_hyp2f1_eval_chebyt:siblings", "call"),
                ("from sympy.logic.inference import valid\nr = valid(f)\n", "k_31_satisfiable_ite_dpll2:inference", "call"),
                ("from sympy import simplify_logic\nr = simplify_logic(e, 'dnf', dontcare=d)\n", "k_33_sopform_not_minimal:simplify_logic", "maybe"),
                ("from sympy import ITE\nr = ITE(a, b, c).to_anf()\n", "k_34_to_anf_keeps_ite:method", "call"),
                ("from shapely import Polygon\nr = Polygon(pts).segmentize(1)\n", "r2_42_segmentize_zero_length:method", "call"),
                ("from shapely import LinearRing\nr = LinearRing(pts).simplify(1)\n", "r1_shapely_simplify_displacement:method", "call"),
                ("import scipy.sparse as sp\nB = sp.lil_array(d).dot(100)\n", "r2_37_lil_int8_scalar_mul:multiply", "call"),
                ("import scipy.sparse as sp\nB = sp.lil_array(d).multiply(k)\n", "r2_37_lil_int8_scalar_mul:multiply", "maybe"),
                ("from sklearn.manifold import Isomap\nm = Isomap(n_components=1, eigen_solver='arpack')\n", "r2_44_pca_arpack_constant:isomap", "call"),
                ("from sklearn.manifold import Isomap\nm = Isomap()\n", "r2_44_pca_arpack_constant:isomap_auto", "call"),
                ("import numpy as np\nu = np.char.array(words).upper()\n", "r2_24_np_strings_upper_width:chararray", "call")):
            self.assertEqual((rules(src), level(src)), ([rule], [lev]), src)
            self.assertTrue(scan_rules.RULES[rule].get("related"), rule)
        self.assertEqual(level("import scipy.sparse as sp\nB = sp.lil_array(d).multiply('x')\n"), [])
        self.assertEqual(level("from sklearn.manifold import Isomap\nm = Isomap(eigen_solver='dense')\n"), [])
        self.assertEqual(level("from sympy import simplify_logic\nr = simplify_logic(e, 'cnf', dontcare=d)\n"), [])
        # 8: sympy.Polygon with three points is a Triangle
        P = "from sympy import Polygon, Point\n"
        self.assertEqual(len(level(P + "t = Polygon(Point(0, 0), Point(4, 0), Point(0, 3))\ne = t.excenters\n")), 1)
        self.assertEqual(level(P + "t = Polygon(Point(0, 0), Point(4, 0), Point(4, 3), Point(0, 3))\ne = t.excenters\n"), [])
        # 15: a relative listed in an older rule is named as one in the report data
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "r.py"), "w", encoding="utf-8") as fh:
            fh.write("import numpy as np\na = np.isclose(x, y)\nb = np.allclose(x, y)\n"
                     "import statistics\nm = statistics.fmean(v, w)\n")
        r = scan.scan([d], print_report=False)
        by = {f["name"]: f for f in r["findings"]}
        self.assertEqual(by["numpy.isclose"]["related"], "")
        self.assertEqual(by["numpy.allclose"]["related"], scan_rules.RELATIVE)
        self.assertIn("with weights", by["statistics.fmean"]["label"])
        # the keyword-only lists match the installed signatures
        for rid, m in ((k, v.get("kwonly", {})) for k, v in scan_rules.RULES.items()):
            for kw, names in m.items():
                for name in names:
                    parts, obj = name.split("."), None
                    for i in range(len(parts) - 1, 0, -1):
                        try:
                            obj = importlib.import_module(".".join(parts[:i]))
                        except ImportError:
                            continue
                        for a in parts[i:]:
                            obj = getattr(obj, a)
                        break
                    kind = inspect.signature(obj).parameters[kw].kind
                    self.assertIs(kind, inspect.Parameter.KEYWORD_ONLY, (rid, kw, name))

    def test_twelfth_corpus(self):
        """The twelfth hostile check's cases: the rule entries that changed, keyword-only
        parameters, number literals, the Polygon factory, programs written the ordinary way around them."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases12")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        # The same check showed three of its own expectations wrong. E017 passes Isomap's number of components as a
        # variable: the fault needs fewer than 10, "maybe". E029 passes the direction of a limit with Max as a
        # variable: the direction is no condition any more, "call". D055 multiplies by 1e2, a float: no fault.
        level_is = {"E017_iso_param": "maybe", "E029_Limit_max_var_dir": "call",
                    "E012_if_shapely_paths": "call", "E055_poly_try_fallback": "call", "D007_r2_kw": "call"}
        now_clean = {"D055_pn_float_e"}
        self.assertEqual((len(c["no"]), len(c["yes"]), len(c["levels"])), (35, 139, 138))
        wish = c.get("wish", {})
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), sorted(now_clean))
        for name, want in c["levels"].items():
            if name in wish or name in now_clean:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if name in level_is:
                    self.assertEqual((name, sorted(g[1] for g in got)), (name, [level_is[name]]))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_twelfth_check_s_faults(self):
        def level(src):
            return sorted(f["level"] for f in scan.scan_source(src))

        def rules(src):
            return sorted(f["rule"] for f in scan.scan_source(src))
        # 1: only a whole number written out can overflow a small integer lil array
        A = "import scipy.sparse as sp\nA = sp.lil_array(d)\n"
        for factor in ("0.5", "True", "1j", "-1j", "1e2", "'x'", "[2]"):
            self.assertEqual(level(A + f"B = A.multiply({factor})\n"), [], factor)
        for call in ("multiply(100)", "dot(-100)", "multiply(other=3)"):
            self.assertEqual((rules(A + f"B = A.{call}\n"), level(A + f"B = A.{call}\n")),
                             (["r2_37_lil_int8_scalar_mul:multiply"], ["call"]), call)
        self.assertEqual(level(A + "B = A.multiply(k)\n"), ["maybe"])
        # 2: a limit with Max or Min fails in the default direction too
        S = "from sympy import limit, Limit, Max, Min, Symbol\nx = Symbol('x')\n"
        for call, rule in (("limit(Max(x, 2), x, 1)", "k_25_limit_max_left"),
                           ("limit(Max(x, 2), x, 1, '-')", "k_25_limit_max_left"),
                           ("limit(Min(x, 2), x, 1, dir=d)", "k_25_limit_max_left"),
                           ("Limit(Min(x, 2), x, 1).doit()", "k_25_limit_max_left:Limit")):
            self.assertEqual((rules(S + f"r = {call}\n"), level(S + f"r = {call}\n")), ([rule], ["call"]), call)
            self.assertIn("whether it fails", scan_rules.RULES[rule]["needs"])
        self.assertEqual(level(S + "r = limit(x**2, x, 1)\n"), [])
        # 3: the default solver is arpack only below 10 components
        I = "from sklearn.manifold import Isomap\nfrom sklearn.decomposition import KernelPCA\n"
        for call, want in (("Isomap()", ["call"]), ("Isomap(n_components=9)", ["call"]), ("Isomap(n_components=10)", []),
                           ("Isomap(n_components=k)", ["maybe"]), ("Isomap(**kw)", ["maybe"]),
                           ("KernelPCA()", []), ("KernelPCA(None)", []), ("KernelPCA(5)", ["call"]),
                           ("KernelPCA(n_components=12)", []), ("KernelPCA(k)", ["maybe"]),
                           ("KernelPCA(5, eigen_solver='dense')", []), ("KernelPCA(40, eigen_solver='arpack')", ["call"])):
            self.assertEqual(level(I + f"m = {call}\n"), want, call)
        for rid in ("r2_44_pca_arpack_constant:isomap_auto", "r2_44_pca_arpack_constant:kernel_auto"):
            self.assertIn("fewer than 10 components", scan_rules.RULES[rid]["needs"])
        # 4: the class's own module is a path to it, with or without an __all__
        P = "from sympy import Point\n"
        T = "t = Polygon(Point(0, 0), Point(4, 0), Point(0, 3))\ne = t.excenters\n"
        for imp in ("from sympy import Polygon\n", "from sympy.geometry import Polygon\n",
                    "from sympy.geometry.polygon import Polygon\n"):
            self.assertEqual((rules(P + imp + T), level(P + imp + T)), (["k_30_triangle_excenters"], ["call"]), imp)
        self.assertEqual(scan_rules.ALIAS_OF["sympy.geometry.polygon.Polygon"], "sympy.Polygon")
        # 5: Polygon(..., n=3) builds a RegularPolygon, whose inradius is right
        Q = "from sympy import Polygon, Point\np, q, r = Point(0, 0), Point(4, 0), Point(0, 3)\n"
        for call, want in (("Polygon(p, 1, 0, n=3)", []), ("Polygon(p, q, r, n=0)", ["call"]), ("Polygon(p, q, r)", ["call"]),
                           ("Polygon(p, q, r, n=k)", ["maybe"]), ("Polygon(p, q, r, **kw)", ["maybe"]),
                           ("Polygon(*pts)", ["maybe"]), ("Polygon(p, q, r, p)", [])):
            self.assertEqual(level(Q + f"t = {call}\nx = t.inradius\n"), want, call)
        # the relatives the check named: each is found, with a text that says how it relates
        for src, rule in (
                ("from shapely import GeometryCollection\ns = GeometryCollection(gs).normalize()\n", "r2_43_normalize_drops_vertex:method"),
                ("from shapely.geometry import MultiPolygon\ns = MultiPolygon(ps).segmentize(1)\n", "r2_42_segmentize_zero_length:method"),
                ("from sympy import ITE, And\ne = And(ITE(a, b, c), d).to_anf()\n", "k_34_to_anf_keeps_ite:method"),
                ("from sympy.logic import Or\ne = Or(p, q).to_anf()\n", "k_34_to_anf_keeps_ite:method"),
                ("from sympy.logic.boolalg import Implies\ne = Implies(p, q)\nf = e.to_anf()\n", "k_34_to_anf_keeps_ite:method")):
            self.assertEqual((rules(src), level(src)), ([rule], ["call"]), src)
            self.assertTrue(scan_rules.RULES[rule].get("related"), rule)
        self.assertEqual(level("from shapely import LineString\ns = LineString(c).normalize()\n"), [])
        self.assertEqual(level("from shapely import MultiPoint\ns = MultiPoint(c).segmentize(1)\n"), [])
        # the keyword-only lists of the factories match the installed signatures
        self.assertEqual(scan_rules.FACTORIES["sympy.Polygon"].get("kwonly"), {"n": ["sympy.Polygon"]})
        import sympy
        self.assertIs(inspect.signature(sympy.Polygon).parameters["n"].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_thirteenth_corpus(self):
        """The thirteenth hostile check's cases: its sweep of every rule with a condition, the
        changed entries, the new machinery, programs written the ordinary way around them."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases13")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        wish = c.get("wish", {})
        level_is = THIRTEENTH_LEVELS
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), [])
        for name, want in c["levels"].items():
            if name in wish:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if name in level_is:
                    self.assertEqual((name, sorted(g[1] for g in got)), (name, [level_is[name]]))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_thirteenth_check_s_faults(self):
        def level(src):
            return sorted(f["level"] for f in scan.scan_source(src))

        def rules(src):
            return sorted(f["rule"] for f in scan.scan_source(src))
        # 1: the bound 364 is roots_laguerre's; with alpha the weights are lost earlier
        G = "from scipy.special import roots_laguerre, roots_genlaguerre, la_roots\n"
        self.assertEqual(level(G + "x, w = roots_laguerre(363)\n"), [])
        self.assertEqual(rules(G + "x, w = roots_laguerre(364)\n"), ["r2_03_roots_laguerre_nan"])
        for call in ("roots_genlaguerre(350, 100.0)", "la_roots(n, a)", "roots_genlaguerre(5, 0.5)"):
            self.assertEqual((rules(G + f"x, w = {call}\n"), level(G + f"x, w = {call}\n")),
                             (["r2_03_roots_laguerre_nan:gen"], ["call"]), call)
        self.assertIn("as alpha grows", scan_rules.RULES["r2_03_roots_laguerre_nan:gen"]["needs"])
        # 2: 'a+' can read; 'a', 'w+' and 'x+' cannot show it
        for mode, want in (("a+", ["call"]), ("r+", ["call"]), ("a", []), ("at", []), ("w+", []), ("x+", []), ("w", [])):
            self.assertEqual(level(f"f = open(fn, {mode!r}, encoding='utf-16')\n"), want, mode)
        self.assertEqual(level("import codecs\nf = codecs.open('a.txt', 'a+', 'utf-16')\n"), ["call"])
        # 3: KernelPCA with arpack needs n_components given
        K = "from sklearn.decomposition import KernelPCA, PCA\n"
        for call, want in (("KernelPCA(eigen_solver='arpack')", []), ("KernelPCA(None, eigen_solver='arpack')", []),
                           ("KernelPCA(2, eigen_solver='arpack')", ["call"]), ("KernelPCA(n_components=k, eigen_solver='arpack')", ["maybe"]),
                           ("PCA(svd_solver='arpack')", ["call"])):
            self.assertEqual(level(K + f"m = {call}\n"), want, call)
        # 4: force_finite is no condition
        R = "from sklearn.metrics import r2_score\n"
        for call in ("r2_score(y, p)", "r2_score(y, p, force_finite=False)", "r2_score(y, p, force_finite=ff)", "r2_score(y, p, **kw)"):
            self.assertEqual(level(R + f"s = {call}\n"), ["call"], call)
        # 5: ridge_regression picks sag by itself when return_intercept is True
        D = "from sklearn.linear_model import ridge_regression\n"
        for call, want in (("ridge_regression(X, y, 1.0, sample_weight=w, return_intercept=True)", ["k_50_sag_saga_sample_weight:function_auto"]),
                           ("ridge_regression(X, y, 1.0, sample_weight=w)", []),
                           ("ridge_regression(X, y, 1.0, return_intercept=True)", []),
                           ("ridge_regression(X, y, 1.0, sample_weight=w, solver='sag')", ["k_50_sag_saga_sample_weight:function"]),
                           ("ridge_regression(X, y, 1.0, sample_weight=w, solver='cholesky')", [])):
            self.assertEqual(rules(D + f"c = {call}\n"), want, call)
        # 6: brute_force=True runs single passes, which are right
        E = "from scipy import ndimage\n"
        for call, want in (("ndimage.binary_erosion(a, s, iterations=2, origin=1)", ["call"]),
                           ("ndimage.binary_erosion(a, s, iterations=2, origin=1, brute_force=True)", []),
                           ("ndimage.binary_erosion(a, s, 2, None, None, 0, 1, True)", []),
                           ("ndimage.binary_erosion(a, s, 2, None, None, 0, 1, False)", ["call"]),
                           ("ndimage.binary_dilation(a, s, iterations=3, origin=1, brute_force=flag)", ["maybe"])):
            self.assertEqual(level(E + f"r = {call}\n"), want, call)
        self.assertIn("brute_force", scan_rules.RULES["k_59_binary_erosion_iterations_origin"]["needs"])
        # 7: the docstring says where the alias file's names come from
        self.assertIn("in the module that defines it when that module is public", scan_rules.__doc__)
        # exotic: sympy tests "if n:"
        P = "from sympy import Polygon, Point\n"
        for n, want in (("None", ["call"]), ("False", ["call"]), ("0", ["call"]), ("3", []), ("True", [])):
            self.assertEqual(level(P + f"t = Polygon(a, b, c, n={n})\nr = t.inradius\n"), want, n)

    def test_the_coo_rules_and_what_a_key_shows(self):
        """Audit checks r2_45 to r2_48 (scipy's n-D coo_array, 7 Dec): item assignment, item read, count_nonzero."""
        def rules(src):
            return sorted(f["rule"] for f in scan.scan_source(src))
        H = "import numpy as np\nfrom scipy.sparse import coo_array\nA = coo_array(np.zeros((2, 3, 2, 2)))\n"
        dup, out, new, get = ("r2_23_coo_setitem_duplicates", "r2_45_coo_setitem_coords_outside",
                              "r2_47_coo_setitem_newaxis", "r2_46_coo_getitem_layout")
        for tail, want in (("A[:, [0, 1, 2], :, 1] = 5.0\n", [dup, out]),          # four entries, no None
                           ("A[0, [1, 1]] = 5.0\n", [dup]),                        # two entries
                           # numbers and slices only: each position once, r2_23 cannot show (12 Dec 2026)
                           ("A[0] = 5.0\n", []), ("A[1:2] = 5.0\n", []), ("A[[0, 1]] = 5.0\n", [dup]), ("A[-1] = x\n", []),
                           ("A[None, [0, 1]] = 7.0\n", [dup, new]),                # a None, two entries
                           ("A[:, None, :, [1, 2], :] = 7.0\n", [dup, out, new]),
                           ("A[key] = 5.0\n", [dup, out, new]),                    # the text does not show the key
                           ("A[(0, *rest)] = x\n", [dup, out, new]),
                           ("B = A[:, [0, 1, 2], :, 1]\n", [get]),
                           ("B = A[:, [0, 1], 0]\n", []), ("B = A[0]\n", []), ("B = A[k]\n", [get, "r2_47_coo_setitem_newaxis:read"]),
                           ("del A[0]\n", [])):
            self.assertEqual(rules(H + tail), want, tail)
        self.assertEqual({f["level"] for f in scan.scan_source(H + "A[key] = 5.0\nB = A[k]\n")}, {"maybe"})
        C = "import scipy.sparse as sp\nA = sp.coo_array(d)\n"
        for call, want in (("A.count_nonzero(axis=1)", ["call"]), ("A.count_nonzero(1)", ["call"]), ("A.count_nonzero()", []),
                           ("A.count_nonzero(axis=None)", []), ("A.count_nonzero(axis=ax)", ["maybe"])):
            self.assertEqual(sorted(f["level"] for f in scan.scan_source(C + f"n = {call}\n")), want, call)
        self.assertEqual(rules("import scipy.sparse as sp\nM = sp.coo_matrix(d)\nn = M.count_nonzero(axis=1)\n"), [])
        for rid in (out, new, get, "r2_48_coo_count_nonzero_axis"):
            self.assertEqual(scan_rules.check_of(rid), rid)

    def test_two_public_paths_to_one_object_are_one_name(self):
        def level(src):
            return sorted(f["level"] for f in scan.scan_source(src))
        T = "try:\n    from {a}\nexcept ImportError:\n    from {b}\n"
        # the same object by two paths: one binding, "call"
        self.assertEqual(level(T.format(a="shapely import Polygon", b="shapely.geometry import Polygon")
                               + "p = Polygon(c)\ns = p.simplify(1)\n"), ["call"])
        self.assertEqual(level(T.format(a="scipy.ndimage import median_filter", b="scipy.ndimage.filters import median_filter")
                               + "y = median_filter(x, 3)\n"), ["call", "call"])
        self.assertEqual(level(T.format(a="scipy import ndimage as ndi", b="scipy.ndimage import filters as ndi")
                               + "y = ndi.median_filter(x, 3)\n"), ["call", "call"])
        self.assertEqual(level(T.format(a="sympy import Polygon, Point", b="sympy.geometry import Polygon, Point")
                               + "t = Polygon(Point(0, 0), Point(4, 0), Point(0, 3))\ne = t.excenters\n"), ["call"])
        # two different functions, or a library path and something else: "maybe" as before
        self.assertEqual(level(T.format(a="html import unescape", b="xml.sax.saxutils import unescape") + "y = unescape(s)\n"), ["maybe"])
        self.assertEqual(level(T.format(a="statistics import fmean", b="numpy import mean as fmean") + "m = fmean(v, w)\n"), ["maybe"])
        self.assertEqual(level("try:\n    from shapely import Polygon\nexcept ImportError:\n    Polygon = None\n"
                               "p = Polygon(c)\ns = p.simplify(1)\n"), ["maybe"])
        # every pair in the generated table is one object in the installed libraries
        self.assertGreater(len(scan_rules.SAME_OBJECT), 30)

        def obj(dotted):
            parts = dotted.split(".")
            for i in range(len(parts) - 1, 0, -1):
                try:
                    o = importlib.import_module(".".join(parts[:i]))
                except ImportError:
                    continue
                for a in parts[i:]:
                    o = getattr(o, a)
                return o
            raise ImportError(dotted)
        def same(a, b):          # a bound method is a new object at every look-up: compare function and owner
            return a is b or (getattr(a, "__func__", None) is not None
                              and getattr(a, "__func__", None) is getattr(b, "__func__", None)
                              and getattr(a, "__self__", None) is getattr(b, "__self__", None))
        for name, first in scan_rules.SAME_OBJECT.items():
            self.assertTrue(same(obj(name), obj(first)), name)
            self.assertEqual(scan_rules.one_name(name), first)
        # every pair of names the rules hold that is one object is known as one name (the fourteenth check found
        # 17 groups missing: classmethods under two paths, io.open, classes that came in as extras)
        self.assertGreater(len(scan_rules.SAME_OBJECT), 150)
        P = "try:\n    from {a}\nexcept ImportError:\n    from {b}\n"
        for a, b, tail in (("numpy.polynomial import Polynomial", "numpy.polynomial.polynomial import Polynomial", "P = Polynomial.fromroots([])\n"),
                           ("io import open", "builtins import open", "f = open(fn, encoding='utf-16')\n"),
                           ("sympy import PurePoly", "sympy.polys.polytools import PurePoly", "p = PurePoly(f, x)\nr = p.resultant(q)\n")):
            self.assertEqual(level(P.format(a=a, b=b) + tail), ["call"], a)

    def test_fourteenth_corpus(self):
        """The fourteenth hostile check's cases: two paths to one object, keys, the rules
        without a condition that it swept, programs written the ordinary way around them. In this corpus a wanted
        level "none" means: no finding of that fault."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases14")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        wish = c.get("wish", {})
        none_only = {n for n, want in c["levels"].items() if all(lv == "none" for _, lv in want)}
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items() if n not in none_only and not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), ["Dk02_1_entry"])      # see COO_KEY_ONCE
        for name, want in c["levels"].items():
            if name in wish:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if coo_key_once(name, rule):
                    level = "none"
                if level == "none":
                    self.assertFalse(any(g[0] == scan_rules.fault_of(rule) for g in got), (name, rule, sorted(got)))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))

    def test_the_fourteenth_check_s_faults(self):
        def level(src):
            return sorted(f["level"] for f in scan.scan_source(src))

        def rules(src):
            return sorted(f["rule"] for f in scan.scan_source(src))
        H = "import numpy as np\nimport scipy.sparse as sp\nA = sp.coo_array(np.zeros((2, 3, 2, 2)))\n"
        dup, out, new, get, rd = ("r2_23_coo_setitem_duplicates", "r2_45_coo_setitem_coords_outside", "r2_47_coo_setitem_newaxis",
                                  "r2_46_coo_getitem_layout", "r2_47_coo_setitem_newaxis:read")
        # 1: the coo patch is offered for the faults it covers: repeated positions and, since it was extended on
        # 7 Dec, the layout fault; a key with None still goes to stock, so that fault has no replacement
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "a.py"), "w", encoding="utf-8") as fh:
            fh.write(H + "A[:, [0, 1, 2], :, 1] = 5.0\nA[None, [0, 1]] = 7.0\n")
        r = scan.scan([d], print_report=False)
        fixes = {}
        for f in r["findings"]:
            fixes.setdefault(f["rule"], set()).add(f.get("fix"))
        self.assertEqual(sorted(fixes), [dup, out, new])
        self.assertEqual(fixes[dup], {"scipy-coo-setitem-duplicates"})
        self.assertEqual((fixes[out], fixes[new]), ({"scipy-coo-setitem-duplicates"}, {None}))
        claim = core.get("scipy-coo-setitem-duplicates").claim + core.get("scipy-coo-setitem-duplicates").limits
        self.assertIn("layout", claim)
        self.assertIsInstance(scan_rules.FIXES["scipy.sparse.coo_array[]="], dict)
        # 3: an entry that is not written out may be None
        for tail, want in (("A[np.newaxis, [0, 1]] = 7.0\n", [dup, new]), ("A[k, [0, 1]] = 7.0\n", [dup, new]),
                           ("A[idx[0], idx[1]] = 7.0\n", [dup, new]), ("A[0, [0, 1]] = 7.0\n", [dup]),
                           ("A[..., [0, 1]] = 7.0\n", [dup]), ("A[-1, 1:2] = 7.0\n", []),     # see COO_KEY_ONCE
                           ("B = A[None, [0, 2]]\n", [rd]), ("B = A[np.newaxis, i]\n", [rd]), ("B = A[0, [0, 2]]\n", [])):
            self.assertEqual(rules(H + tail), want, tail)
        # 4: an augmented assignment reads the item first (one finding per place and fault)
        self.assertEqual(rules(H + "A[:, [0, 1, 2], :, 1] += 1\n"), [dup, out, get])
        self.assertEqual(rules(H + "A[0, 1] += 1\n"), [])        # numbers only: see COO_KEY_ONCE
        self.assertEqual(rules(H + "A[0, [1, 1]] += 1\n"), [dup])
        self.assertEqual(rules(H + "A[k] *= 2\n"), [dup, out, get, new])
        # 5: milp needs integrality given
        M = "from scipy.optimize import milp\n"
        for call, want in (("milp(c, constraints=cons, bounds=b)", []), ("milp(c, integrality=[1, 1], constraints=cons)", ["call"]),
                           ("milp(c, integrality=None)", []), ("milp(c, integrality=kinds)", ["maybe"]), ("milp(c, **kw)", ["maybe"]),
                           ("milp(*a)", [])):
            self.assertEqual(level(M + f"r = {call}\n"), want, call)
        # 6: true division of a lil or dok array goes wrong only for a whole number
        Lil = "import scipy.sparse as sp\nA = sp.lil_array(d)\n"
        for expr, want in (("A / 2", ["maybe"]), ("A / 2.0", []), ("A / 1j", []), ("A / True", []), ("A / k", ["maybe"]), ("2 / A", [])):
            self.assertEqual(level(Lil + f"B = {expr}\n"), want, expr)
        self.assertEqual(level(Lil + "A /= 2\n"), ["maybe"])
        self.assertEqual(level(Lil + "A /= 2.5\n"), [])
        # 7, 8, 9: needs texts
        self.assertIn("assigned the value 0", scan_rules.RULES["r2_22_dok_setitem_repeat"]["needs"])
        self.assertEqual(scan_rules.RULES["r2_44_pca_arpack_constant:nearest_centroid"]["needs"], "every feature constant")
        for rid in (out, get):
            self.assertIn("for example", scan_rules.RULES[rid]["needs"])
            self.assertNotIn("four or more axes", scan_rules.RULES[rid]["needs"])
        self.assertIn("wrong order", scan_rules.RULES[get]["label"])
        self.assertTrue(scan_rules.RULES[rd]["related"])

    def test_fifteenth_corpus(self):
        """The fifteenth hostile check's cases: the repaired machinery, the sweep of 40 more
        rules without a condition, programs written the ordinary way. A wanted level "none" means: no finding of
        that fault."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases15")
        c = json.load(io.open(os.path.join(base, "cases.json"), encoding="utf-8"))
        wish = c.get("wish", {})
        # Two cases want no finding where the contract was changed to SAY that there is one:
        # E48 imports r2_score from sklearn.metrics._regression (the NAMES sentence now names these two paths);
        # W02 assigns the scalar 7 through a repeated position of a coo_array (the MAYBE paragraph now says that
        # the value assigned is not looked at; the needs text says the fault needs different values there).
        kept = {"E48_underscore_path", "W02_coo_dup_scalar_literal"}
        wants_none = {(n, scan_rules.fault_of(rule)) for n, want in c["levels"].items() for rule, lv in want if lv == "none"}
        for name, src in c["no"].items():
            if name not in wish:
                clean_or_superseded(self, name, src)
        missed = [n for n, (src, rule) in c["yes"].items()
                  if (n, scan_rules.fault_of(rule)) not in wants_none and not found(src, rule)]
        self.assertEqual(sorted(set(missed) - set(wish)), [])
        for name, want in c["levels"].items():
            if name in wish or name in kept:
                continue
            src = c["yes"][name][0] if name in c["yes"] else c["no"][name]
            got = {(scan_rules.fault_of(f["rule"]), f["level"]) for f in scan.scan_source(src)}
            for rule, level in want:
                if level == "none":
                    self.assertFalse(any(g[0] == scan_rules.fault_of(rule) for g in got), (name, rule, sorted(got)))
                    continue
                self.assertTrue(any(g[0] == scan_rules.fault_of(rule) and level in ("any", g[1]) for g in got),
                                (name, rule, level, sorted(got)))
        for name in kept:
            src, rule = c["yes"][name]
            self.assertTrue(found(src, rule), name)

    def test_the_fifteenth_check_s_faults(self):
        def level(src):
            return sorted(f["level"] for f in scan.scan_source(src))
        # 1: the replacement is named for the other path of the same function too
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "p.py"), "w", encoding="utf-8") as fh:
            fh.write("from numpy.core.defchararray import partition\nr = partition(a, 'bc')\n"
                     "import numpy as np\ns = np.char.partition(a, 'bc')\n")
        r = scan.scan([d], print_report=False)
        self.assertEqual([f.get("fix") for f in r["findings"]], ["numpy-strings-partition"] * 2)
        # 4: the lil "*" rule needs a whole number, on either side
        Lil = "import scipy.sparse as sp\nA = sp.lil_array(d)\n"
        for expr, want in (("A * 100", ["maybe"]), ("100 * A", ["maybe"]), ("A * 2.5", []), ("2.5 * A", []), ("A * 1j", []),
                           ("A * True", []), ("A * k", ["maybe"]), ("k * A", ["maybe"]), ("A * -3", ["maybe"])):
            self.assertEqual(level(Lil + f"B = {expr}\n"), want, expr)
        self.assertEqual(level(Lil + "A *= 100\n"), ["maybe"])
        self.assertEqual(level(Lil + "A *= 0.5\n"), [])
        self.assertIn("Python int", scan_rules.RULES["r2_37_lil_int8_scalar_mul"]["needs"])
        # 5: the value assigned is not looked at, and the contract says so
        self.assertEqual(level("import scipy.sparse as sp\nA = sp.coo_array(D)\nA[[0, 0], [1, 1]] = 7\n"), ["maybe"])
        self.assertIn("different values", scan_rules.RULES["r2_23_coo_setitem_duplicates"]["needs"])
        self.assertIn("the value assigned is not looked at", scan.__doc__)
        # 2, 3, 6: needs texts
        self.assertNotIn("negative lower bound", scan_rules.RULES["k_16_truncnorm_isf_small_q"]["needs"])
        self.assertIn("for example", scan_rules.RULES["k_35_dia_add_mixed_dtype"]["needs"])
        self.assertIn("two dia", scan_rules.RULES["r2_06_dia_matmul_zero"]["needs"])
        # 7: the docstring names the two underscore paths that are followed
        self.assertIn("unless a rule\nlists that very path", scan.__doc__)
        under = {n for r_ in scan_rules.RULES.values() for n in r_.get("calls", ()) if any(p.startswith("_") for p in n.split("."))}
        self.assertEqual(under, {"sklearn.metrics._regression.r2_score", "sklearn.metrics._regression.explained_variance_score"})
        self.assertEqual(level("from sklearn.metrics._regression import r2_score\ns = r2_score(y, p)\n"), ["call"])
        self.assertEqual(level("from scipy.signal._signaltools import lfilter\ny = lfilter(b, a, x)\n"), [])
        # the audit checks' own words about the data, as needs texts; ASCII only (the report is printed)
        for rid in ("r2_05_sympy_inradius_sign", "r2_20_solveh_banded_n1", "r2_21_sympy_range_disjoint",
                    "r2_24_np_strings_upper_width", "r2_42_segmentize_zero_length"):
            self.assertTrue(scan_rules.RULES[rid].get("needs"), rid)
        for rid, rule in scan_rules.RULES.items():
            for key in ("needs", "related", "label", "text"):
                self.assertTrue(str(rule.get(key, "")).isascii(), (rid, key))

    def test_the_sixteenth_check_s_texts(self):
        """The sixteenth check found the code sound and three "needs" texts false; they now say what a probe
        against exact references shows."""
        r = scan_rules.RULES
        self.assertIn("from about 1e-10 down", r["k_15_burr_fisk_sf_underflow"]["needs"])
        self.assertIn("from about 1e-10", r["k_16_truncnorm_isf_small_q"]["needs"])
        self.assertIn("positive shape", r["k_18_skewnorm_ppf_lower_tail"]["needs"])
        for rid in ("k_15_burr_fisk_sf_underflow", "k_16_truncnorm_isf_small_q", "k_18_skewnorm_ppf_lower_tail"):
            self.assertNotIn("below 1e-16\"", json.dumps(r[rid]["needs"]) + '"')

    def test_errors_leave_a_try_where_a_statement_can_raise(self):
        """Hand-worked cases: the six items of the fifth check, what I found on my own while repairing them
        (contextlib.suppress around an import, a walrus or a second import that binds before the statement
        raises, a return through two finally parts, a bare except that ends the error), the eleven faults of
        the sixth check, and code that nothing reaches."""
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_cases5")
        cases = json.load(io.open(os.path.join(base, "try_cases.json"), encoding="utf-8"))
        self.assertEqual(len(cases), 63)
        for case in cases:
            levels = [f["level"] for f in scan.scan_source(case["source"])]
            got = "none" if not levels else levels[0] if len(set(levels)) == 1 else "+".join(levels)
            self.assertEqual(got, case["want"], case["name"])

    def test_a_long_try_body_and_many_exits_stay_fast(self):
        body = "".join(f"    v{i} = g{i}()\n" for i in range(8000))
        src = "import html\nf = html.unescape\ntry:\n" + body + "except E:\n    f(s)\nfinally:\n    f(s)\n"
        t = time.perf_counter()
        self.assertEqual([f["level"] for f in scan.scan_source(src)], ["call", "call"])
        self.assertLess(time.perf_counter() - t, 20)       # the earlier version copied every name at every statement
        loop = "import html\nf = html.unescape\nfor x in xs:\n    try:\n" \
            + "".join(f"        if c{i}:\n            continue\n" for i in range(1500)) + "    finally:\n        f(x)\n"
        t = time.perf_counter()
        self.assertEqual([f["level"] for f in scan.scan_source(loop)], ["call"])
        self.assertLess(time.perf_counter() - t, 60)

    def test_paths_that_end_and_loops(self):
        call = [
            "try:\n    import html\nexcept ImportError:\n    raise\nhtml.unescape(s)\n",
            "def f(s):\n    try:\n        import html\n    except ImportError:\n        return None\n    return html.unescape(s)\n",
            "while True:\n    import html\n    break\nhtml.unescape(s)\n",
            "for name in ('a', 'b'):\n    try:\n        import html\n        break\n    except ImportError:\n        continue\n"
            "else:\n    raise ImportError('none')\nhtml.unescape(s)\n",
            "match k:\n    case 1:\n        import html\n    case _:\n        import html\nhtml.unescape(s)\n",
            "def f(s):\n    import html\n    if bad:\n        html = None\n        return None\n    return html.unescape(s)\n",
        ]
        for src in call:
            self.assertEqual([f["level"] for f in found(src, "r2_11_html_unescape_controls")], ["call"], src)
        clean = [
            "import html\nwhile True:\n    html = mine\n    break\nhtml.unescape(s)\n",
            "import html\nmatch k:\n    case 1:\n        html = a\n    case _:\n        html = b\nhtml.unescape(s)\n",
            "import html\nfor x in xs:\n    html = mine\n    break\nelse:\n    raise ValueError\nhtml.unescape(s)\n",
        ]
        for src in clean:
            self.assertEqual(scan.scan_source(src), [], src)
        two = found("try:\n    from fastunescape import unescape\nexcept ImportError:\n    from html import unescape\nunescape(s)\n",
                    "r2_11_html_unescape_controls")
        self.assertEqual([f["level"] for f in two], ["maybe"])                 # one of two library bindings
        both = scan.scan_source("if m:\n    from numpy import polydiv as op\nelse:\n    from numpy import polyder as op\nop(p, q)\n")
        self.assertEqual({scan_rules.fault_of(f["rule"]) for f in both},
                         {"r2_08_polydiv_remainder", "k_40_polydiv_leading_zero", "r2_40_polyder_high_order"})
        self.assertEqual({f["level"] for f in both}, {"maybe"})
        glob = found("import html\ndef init():\n    global html\n    html = Mine()\ninit()\nhtml.unescape(s)\n",
                     "r2_11_html_unescape_controls")
        self.assertEqual([f["level"] for f in glob], ["maybe"])                # whether init() ran is not known

    def test_many_branches_stay_fast_and_the_recursion_limit_is_put_back(self):
        import threading
        src = "import html\n" + "".join(f"v{i} = {i}\n" for i in range(3000)) \
            + "".join(f"if c{i}:\n    w{i} = {i}\n" for i in range(3000)) + "html.unescape(s)\n"
        t = time.perf_counter()
        self.assertEqual([f["level"] for f in scan.scan_source(src)], ["call"])
        self.assertLess(time.perf_counter() - t, 20)       # the earlier version copied every name at every if
        before = sys.getrecursionlimit()
        errors = []

        def work():
            try:
                for _ in range(20):
                    scan.scan_source("import html\nhtml.unescape(s)\n")
                    try:
                        scan.scan_source("x = " + "(" * 60 + "1" + ")" * 60 + "\n")
                    except Exception:
                        pass
            except Exception as e:                         # noqa: BLE001
                errors.append(e)
        ts = [threading.Thread(target=work) for _ in range(6)]
        for th in ts:
            th.start()
        for th in ts:
            th.join()
        self.assertEqual(errors, [])
        self.assertEqual(sys.getrecursionlimit(), before)

    def test_long_chains_are_walked_and_too_deep_files_are_named_as_such(self):
        chain = "import html\nx = " + " + ".join(["a"] * 500) + "\ny = html.unescape(s)\n"
        self.assertEqual([f["line"] for f in scan.scan_source(chain)], [3])
        long_chain = "import html\nx = " + " + ".join(["html.unescape(s)"] * 500) + "\n"
        self.assertEqual(len(scan.scan_source(long_chain)), 500)
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "chain.py"), "w", encoding="utf-8") as fh:       # 500 terms: Python compiles it
            fh.write(chain)
        with open(os.path.join(d, "huge.py"), "w", encoding="utf-8") as fh:        # 50,000 terms: Python's own parser gives up
            fh.write("x = " + " + ".join(["a"] * 50000) + "\n")
        r = scan.scan(d, print_report=False)
        # Where Python's own parser gives up on huge.py the file is named as unreadable; where it copes (seen with
        # Python 3.14 on Linux) the file is simply read. Either way the scan finishes and both files are accounted for.
        self.assertIn((r["files_read"], [os.path.basename(u["file"]) for u in r["unreadable"]]),
                      [(1, ["huge.py"]), (2, [])])
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "deep.py"), "w", encoding="utf-8") as fh:
            fh.write("x = " + "[" * 90 + "]" * 90 + "\n")
        r = scan.scan(d, print_report=False)
        self.assertEqual((r["files_read"], r["unreadable"]), (1, []))

    # ---- the rules against the audit checks and the installed libraries
    def test_every_audit_check_has_a_rule_or_a_stated_reason(self):
        ids = {m["id"] for m in audit.load_checks()}
        covered = {scan_rules.check_of(r) for r in scan_rules.RULES} - {None}
        self.assertEqual(covered - ids, set(), "rules for checks that do not exist")
        self.assertEqual(ids - covered - set(scan_rules.SKIP), set(), "audit checks without a rule or a reason")
        self.assertEqual(set(scan_rules.SKIP) & covered, set())
        for rid, r in scan_rules.RULES.items():
            self.assertTrue(any(k in r for k in ("calls", "methods", "attributes", "ops", "syntax")), rid)
            self.assertIn(r.get("effect", "wrong answer"), ("wrong answer", "raises", "hangs", "faster"), rid)
            if rid.startswith("patch:"):
                self.assertTrue(r.get("text"), rid)
                self.assertIn(rid.split(":")[1], core.patches(), rid)

    def test_every_rule_fires_on_the_check_that_calls_its_function(self):
        """The audit checks are real code that calls each faulty function: the rule for a check must find it there."""
        silent = []
        for m in audit.load_checks():
            if m["id"] in scan_rules.SKIP:
                continue
            with open(m["path"], encoding="utf-8") as fh:
                got = scan.scan_source(fh.read(), m["path"])
            if not any(scan_rules.check_of(f["rule"]) == m["id"] for f in got):
                silent.append(m["id"])
        self.assertEqual(sorted(silent), sorted(SILENT_ON_OWN_CHECK))

    def test_positions_and_defaults_match_the_installed_signatures(self):
        """Every "pos" and "default" of a rule, against inspect.signature of the installed function or class."""
        wrong, checked = [], 0
        for rid, r in scan_rules.RULES.items():
            # per-name settings are looked up under the name the rule lists, also for another path to the same object
            targets = [(scan_rules.ALIAS_OF.get(c, c), c) for c in r.get("calls", ())] \
                + [(scan_rules.CLASS_ALIAS_OF.get(c, c) + "." + m, c + "." + m) for c, m in r.get("methods", ())]
            for name, dotted in targets:
                if dotted.startswith("builtins."):
                    obj = getattr(__import__("builtins"), dotted.split(".", 1)[1])
                else:
                    parts, obj = dotted.split("."), None
                    for i in range(len(parts), 0, -1):
                        try:
                            obj = importlib.import_module(".".join(parts[:i]))
                        except ImportError:
                            continue
                        try:
                            for a in parts[i:]:
                                obj = getattr(obj, a)
                        except AttributeError:
                            obj = None
                        break
                    if obj is None:
                        if dotted.split(".")[0] in ("numpy", "scipy", "sklearn", "sympy", "shapely", "statistics",
                                                    "html", "codecs", "io", "urllib"):
                            wrong.append((rid, name, "the name does not exist in the installed library"))
                        continue
                try:
                    params = list(inspect.signature(obj).parameters.values())
                except (TypeError, ValueError):
                    continue
                if params and params[0].name in ("self", "cls"):
                    params = params[1:]                    # a method looked up on its class
                names = [p.name for p in params]
                for kw, pos in r.get("pos", {}).items():
                    p = pos.get(name, pos.get("*")) if isinstance(pos, dict) else pos
                    if p is None:
                        continue
                    checked += 1
                    if not (p < len(names) and names[p] == kw
                            and params[p].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)):
                        wrong.append((rid, name, f"{kw} is not positional argument {p}: {names[:p + 2]}"))
                for kw, dv in r.get("default", {}).items():
                    d = dv.get(name, dv.get("*", None)) if isinstance(dv, dict) else dv
                    if kw not in names:
                        continue
                    checked += 1
                    real = params[names.index(kw)].default
                    if real is inspect.Parameter.empty or not (real == d and type(real) is type(d)):
                        if not (isinstance(real, float) and isinstance(d, (int, float)) and real == d):
                            wrong.append((rid, name, f"default of {kw} is {real!r}, the rule says {d!r}"))
        self.assertEqual(wrong, [])
        self.assertGreater(checked, 40)

    def test_fixes_name_registered_patches_and_their_own_function(self):
        patches = core.patches()
        names = set()
        for r in scan_rules.RULES.values():
            names.update(r.get("calls", ()))
            names.update(c + op for c, op in r.get("ops", ()))
            names.update(c + "." + a for kind in ("methods", "attributes") for c, a in r.get(kind, ()))   # a finding's name there
        flat = [(name, pid) for name, v in scan_rules.FIXES.items()        # one name, several faults: {fault: patch}
                for pid in (v.values() if isinstance(v, dict) else (v,))]
        for name, pid in flat:
            self.assertIn(pid, patches, name)
            self.assertIn(name, names, f"{name} is not reachable by any rule")
            last = name.replace("[]=", "").split(".")[-1]
            p = patches[pid]
            if not pid.startswith("pdfminer"):            # the pdfminer patch replaces an inner step, not the entry point
                self.assertIn(last, p.claim + p.qualname + p.limits, f"{pid} does not name {last}")

    # ---- the report
    def test_report_on_files_and_unreadable_files(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "good.py"), "w", encoding="utf-8") as fh:
            fh.write(SAMPLE)
        with open(os.path.join(d, "broken.py"), "w", encoding="utf-8") as fh:
            fh.write("def f(:\n")
        with open(os.path.join(d, "latin.py"), "wb") as fh:
            fh.write("# -*- coding: latin-1 -*-\nimport html\nname = 'b\xe6r'\nhtml.unescape(name)\n".encode("latin-1"))
        os.mkdir(os.path.join(d, "build"))
        with open(os.path.join(d, "build", "skip.py"), "w", encoding="utf-8") as fh:
            fh.write(SAMPLE)
        r = scan.scan([d, d], print_report=False)                              # the same folder twice: read once
        self.assertEqual(r["files_read"], 2)
        self.assertEqual([os.path.basename(u["file"]) for u in r["unreadable"]], ["broken.py"])
        self.assertEqual([os.path.basename(s["folder"]) for s in r["skipped_folders"]], ["build"])
        self.assertEqual(len(r["findings"]), len(EXPECT) + 1)
        by = {(os.path.basename(f["file"]), f["line"], f["rule"]): f for f in r["findings"]}
        self.assertIn(("latin.py", 4, "r2_11_html_unescape_controls"), by)     # decoded by its coding line
        f11 = by[("good.py", 11, "r1_cluster_is_isomorphic")]
        self.assertEqual((f11["fix"], f11["bound_early"], f11["where"]), ("scipy-is-isomorphic", False, "f"))
        f12 = by[("good.py", 12, "r1_cluster_fcluster_maxclust_monocrit")]
        self.assertEqual((f12["fix"], f12["bound_early"]), ("scipy-fcluster-monocrit", True))   # from ... import fcluster
        self.assertEqual(by[("good.py", 23, "r2_07_np_strings_partition")]["fix"], "numpy-strings-partition")
        self.assertEqual(by[("good.py", 24, "r2_07_np_strings_partition")]["fix"], "numpy-strings-rpartition")   # in since 7 Dec
        self.assertEqual(by[("good.py", 17, "patch:scipy-olo:linkage")]["fix"], "scipy-olo")
        self.assertTrue(all(f["fault"] for f in r["findings"]))
        self.assertEqual(r["faults"]["r2_12_format_percent_double_rounding"]["findings"], 3)
        out = io.StringIO()
        old, sys.stdout = sys.stdout, out
        try:
            scan.print_scan(r)
        finally:
            sys.stdout = old
        text = out.getvalue()
        self.assertIn("2 files read, 1 more could not be scanned.", text)
        self.assertIn(f"{len(EXPECT) + 1} findings on {len({e[0] for e in EXPECT}) + 1} lines in 2 files", text)
        self.assertIn("Folders not scanned: 1", text)
        self.assertIn("switch it on before this file is imported", text)
        self.assertIn('"findings"', scan.to_json(r))

    def test_report_labels_and_fault_count(self):
        src = ("from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering\n"
               "from scipy.stats import zipf\nfrom scipy.linalg import solveh_banded\n"
               "Z = linkage(y, 'average', optimal_ordering=True)\nZ = optimal_leaf_ordering(Z, y)\n"
               "m = zipf.ppf(0.5, 1.01)\nx = solveh_banded(ab, b)\n")
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "a.py"), "w", encoding="utf-8") as fh:
            fh.write(src)
        r = scan.scan(d, print_report=False)
        self.assertEqual(sorted(r["faults"]), ["patch:scipy-olo", "r2_18_zipf_ppf_hang", "r2_20_solveh_banded_n1"])
        self.assertEqual(r["faults"]["patch:scipy-olo"]["findings"], 2)        # two rules, one fault
        out = io.StringIO()
        old, sys.stdout = sys.stdout, out
        try:
            scan.print_scan(r)
        finally:
            sys.stdout = old
        text = out.getvalue()
        self.assertIn("known fault (the call does not return) [r2_18_zipf_ppf_hang]", text)
        self.assertIn("known fault (an error on valid input) [r2_20_solveh_banded_n1]", text)
        self.assertIn("functions with 3 known faults", text)

    def test_report_survives_a_console_that_cannot_show_a_file_name(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "\u4e2d\u6587.py"), "w", encoding="utf-8") as fh:
            fh.write("import html\nhtml.unescape('x')\n")
        r = scan.scan(d, print_report=False)
        buf = io.BytesIO()
        narrow = io.TextIOWrapper(buf, encoding="cp1252")
        old, sys.stdout = sys.stdout, narrow
        try:
            scan.print_scan(r)                                                 # must not raise
            narrow.flush()
        finally:
            sys.stdout = old
        data = buf.getvalue()
        narrow.detach()
        self.assertIn(b"r2_11_html_unescape_controls", data)

    def test_audit_option_reports_status_of_the_faults_found(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "one.py"), "w", encoding="utf-8") as fh:
            fh.write("import html\nimport statistics\nprint(html.unescape('&#1;'), statistics.correlation([1, 2], [1, 2]))\n")
        r = scan.scan(d, audit=True, print_report=False)
        self.assertIn("r2_11_html_unescape_controls", r["audit"])
        self.assertIn("r2_10_statistics_correlation_overflow", r["audit"])
        self.assertTrue(all(s in ("PRESENT", "ABSENT") for s in r["audit"].values()), r["audit"])

    # ---- robustness
    def test_many_findings_in_one_file_stay_fast(self):
        src = "import numpy as np\n" + "np.isclose(a, b)\n" * 20000
        t = time.perf_counter()
        n = len(scan.scan_source(src))
        self.assertEqual(n, 20000)
        self.assertLess(time.perf_counter() - t, 20)       # was quadratic: 4,000 findings took 10 s

    def test_odd_files_are_listed_never_raised(self):
        d = tempfile.mkdtemp()
        odd = {"null.py": b"import html\x00\n", "utf16.py": "import html\n".encode("utf-16"),
               "binary.py": bytes(range(256)), "empty.py": b"", "deep.py": ("x = " + "-" * 3000 + "1\n").encode(),
               "badcookie.py": b"# -*- coding: no-such-codec -*-\nimport html\n", "ok.py": b"import html\nhtml.unescape('x')\n"}
        for name, data in odd.items():
            with open(os.path.join(d, name), "wb") as fh:
                fh.write(data)
        r = scan.scan(d, print_report=False)
        self.assertEqual(r["files_read"] + len(r["unreadable"]), len(odd))
        self.assertEqual([os.path.basename(f["file"]) for f in r["findings"]], ["ok.py"])

    def test_the_seventeenth_check_s_items(self):
        from knownwrong import scan_rules as sr

        # every name a finding can carry for a fault that has a fix names that fix, unless its rule is a form of the
        # fault that the patch does not repair ("unfixed")
        def names_of(rule):
            out = list(rule.get("calls", ()))
            for kind in ("methods", "attributes", "ops"):
                out += [c + a if kind == "ops" else c + "." + a for c, a in rule.get(kind, ())]
            return out

        def fix_for(name, rid):
            fix = sr.FIXES.get(name)
            if isinstance(fix, dict):
                fix = fix.get(sr.fault_of(rid))
            return None if sr.RULES[rid].get("unfixed") else fix
        per = {}
        for rid, rule in sr.RULES.items():
            for n in names_of(rule):
                per.setdefault(sr.fault_of(rid), []).append((rid, n, fix_for(n, rid)))
        # names of a fixed fault that the patch does not reach (each run with the patch on, 11 Dec 2026):
        # numpy.matlib copies numpy's names when it is imported, so a copy made before enable() keeps stock;
        # the polydiv patch sends poly1d arguments to stock
        not_reached = {"numpy.matlib.isclose", "numpy.matlib.polydiv", "numpy.poly1d/", "numpy.matlib.poly1d/"}
        gaps = [(rid, n) for rows in per.values() if any(fx for _, _, fx in rows)
                for rid, n, fx in rows
                if not fx and not sr.RULES[rid].get("unfixed") and n not in not_reached]
        self.assertEqual(gaps, [])
        self.assertEqual(sorted(n for n in not_reached if sr.FIXES.get(n)), [])
        # a name that carries several faults names its fix per fault, never one fix for all of them
        faults_of = {}
        for rid, rule in sr.RULES.items():
            for n in names_of(rule):
                faults_of.setdefault(n, set()).add(sr.fault_of(rid))
        self.assertEqual(sorted(n for n, v in sr.FIXES.items()
                                if not isinstance(v, dict) and len(faults_of.get(n, ())) > 1), [])
        named = set()
        for v in sr.FIXES.values():
            named |= set(v.values()) if isinstance(v, dict) else {v}
        self.assertEqual(named, set(scan._registered_patches()))       # every patch is named, and only patches
        # the cases of the check itself
        cases = [
            ("from scipy.sparse.csgraph import laplacian\nL = laplacian(A, form='function')\n",
             "scipy-laplacian-function-form"),
            ("from sympy import Triangle\nt = Triangle(a, b, c)\nr = t.inradius\n", "sympy-triangle-inradius"),
            ("import sympy as sp\nt = sp.Triangle(a, b, c)\nr = t.exradii\n", "sympy-triangle-exradii"),
            ("from sympy import Polygon\np = Polygon(a, b, c)\nr = p.incircle\n", "sympy-triangle-inradius"),
            ("import numpy as np\nc = np.char.array(['x'])\nr = c.upper()\n", "numpy-strings-case"),
            ("from numpy.core.defchararray import chararray\nc = chararray((2,))\nr = c.title()\n", "numpy-strings-case"),
            ("from scipy.interpolate.polyint import BarycentricInterpolator\nb = BarycentricInterpolator(x, y)\n"
             "b.add_xi(x2, y2)\n", "scipy-barycentric-add-xi"),
            ("from sympy.utilities.iterables import partitions\nlist(partitions(7, m=2, k=2))\n", "sympy-partitions-bound"),
            ("from sympy.utilities.iterables import partitions as parts\nlist(parts(5, k=0))\n", None),
            ("from sympy.utilities.iterables import partitions\nlist(partitions(5, m=0))\n", None),
            ("import numpy as np\nr = np.isclose(a, b)\n", "numpy-isclose-int64"),
            ("import numpy as np\nnp.testing.assert_allclose(a, b)\n", "numpy-isclose-int64"),
            ("import numpy as np\nq, r = np.polydiv(u, v)\n", "numpy-polydiv-remainder"),
            ("from sklearn.decomposition import PCA\nm = PCA(n_components=2)\n", "sklearn-pca-offset"),
            # the eighteenth check: m and k both given and one of them below 1 is not repaired either
            ("from sympy.utilities.iterables import partitions\nlist(partitions(5, k=0, m=3))\n", None),
            ("from sympy.utilities.iterables import partitions\nlist(partitions(5, 0, 3))\n", None),
            ("from sympy.utilities.iterables import partitions\nlist(partitions(5, 2, -1))\n", None),
            ("from sympy.utilities.iterables import partitions\nlist(partitions(5, m=mm, k=0))\n", None),
            ("from sympy.utilities.iterables import partitions\nlist(partitions(n, m=a, k=b))\n",
             "sympy-partitions-bound"),
            ("from sympy.utilities.iterables import partitions\nlist(partitions(5, m=2, k=kk))\n",
             "sympy-partitions-bound"),
        ]
        d = tempfile.mkdtemp()
        for i, (src, _) in enumerate(cases):
            with open(os.path.join(d, "c%02d.py" % i), "w", encoding="utf-8") as fh:
                fh.write(src)
        with open(os.path.join(d, "named.txt"), "w", encoding="utf-8") as fh:
            fh.write("import html\nhtml.unescape(s)\n")
        r = scan.scan(d, print_report=False)
        self.assertEqual({os.path.basename(f["file"]): f.get("fix") for f in r["findings"]},
                         {"c%02d.py" % i: fix for i, (_, fix) in enumerate(cases)})
        # a file named by the user is read whatever its name; in a folder only .py files are
        r = scan.scan(os.path.join(d, "named.txt"), print_report=False)
        self.assertEqual((r["files_read"], len(r["findings"])), (1, 1))
        self.assertIn("a file you name yourself", scan.__doc__)

    def test_fix_rebinds_lists_the_names_enable_rebinds(self):
        """FIX_REBINDS is entered by hand. Here every name in FIXES is bound first (as 'from m import f' binds it),
        its patch is switched on and the name is looked up again: the names whose module then holds another object
        must be exactly FIX_REBINDS. A name that is not rebound is the same object early and late."""
        import importlib
        import warnings
        import knownwrong
        rebound = set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, fix in sorted(scan_rules.FIXES.items()):
                if name.endswith("[]="):
                    continue
                mod_name, attr = name.rsplit(".", 1)
                try:
                    early = getattr(importlib.import_module(mod_name), attr)
                except (ImportError, AttributeError):
                    continue                                # a method of a class, or a name this version lacks
                for pid in (sorted(set(fix.values())) if isinstance(fix, dict) else [fix]):
                    with knownwrong.enabled(pid, certify=False):
                        if getattr(importlib.import_module(mod_name), attr) is not early:
                            rebound.add(name)
        self.assertEqual(rebound, set(scan_rules.FIX_REBINDS))

    def test_the_notes_of_12_dec(self):
        # each case: source -> [(line, rule, fix, bound_early, unfixed_by)] of its findings; the runtime truth behind
        # each one was run on 12 Dec 2026, not here: this test reads text only
        part = "from sympy.utilities.iterables import partitions\n"
        coo = "from scipy.sparse import coo_array\nA = coo_array(z)\n"
        P23 = "r2_23_coo_setitem_duplicates"
        CH = "r2_07_np_strings_partition:chararray"
        cases = {
            # 1. a coo key of numbers and slices only names each position once: no duplicate, no finding
            "coo_plain": (coo + "A[0, 1] = v\nA[0, :] = v\nA[-1, 1:2, ...] = v\nA[0] = v\n", []),
            "coo_list": (coo + "A[0, [1, 1]] = w\n", [(3, P23, "scipy-coo-setitem-duplicates", False, "")]),
            "coo_hidden": (coo + "A[0, j] = w\n", [(3, P23, "scipy-coo-setitem-duplicates", False, ""),
                                                   (3, "r2_47_coo_setitem_newaxis", None, False, "")]),
            # 2. PCA: no fix where the file mentions float32; the fix is named for float64 data only
            "pca32": ("import numpy as np\nfrom sklearn.decomposition import PCA\n"
                      "PCA(n_components=2).fit(X.astype(np.float32))\n",
                      [(3, "r2_01_pca_covariance_eigh", None, False, "float32")]),
            "pca_f4": ("import sklearn.decomposition as d\nm = d.PCA()\nm.fit(np.asarray(X, dtype='f4'))\n",
                       [(2, "r2_01_pca_covariance_eigh", None, False, "f4")]),
            "pca64": ("from sklearn.decomposition import PCA\nPCA().fit(X)\n",
                      [(2, "r2_01_pca_covariance_eigh", "sklearn-pca-offset", False, "")]),
            # 3. switch it on first only where the patch rebinds the name the file bound
            "early": ("from numpy import isclose, allclose\nfrom numpy.testing import assert_allclose\n" + part
                      + "from scipy.cluster.hierarchy import linkage, fcluster\n"
                      "isclose(a, b)\nallclose(a, b)\nassert_allclose(a, b)\nlist(partitions(7, 2, 2))\n"
                      "linkage(y, 'average', optimal_ordering=True)\nfcluster(Z, 3, criterion='maxclust_monocrit')\n",
                      [(5, "r2_25_isclose_int64", "numpy-isclose-int64", True, ""),
                       (6, "r2_25_isclose_int64", "numpy-isclose-int64", False, ""),
                       (7, "r2_25_isclose_int64", "numpy-isclose-int64", False, ""),
                       (8, "r2_13_sympy_partitions_empty", "sympy-partitions-bound", True, ""),
                       (9, "patch:scipy-olo:linkage", "scipy-olo", False, ""),
                       (10, "r1_cluster_fcluster_maxclust_monocrit", "scipy-fcluster-monocrit", True, ""),
                       (10, "r3_01_fcluster_monocrit_length", None, False, "")]),
            "late": ("import numpy as np\nnp.isclose(a, b)\n",
                     [(2, "r2_25_isclose_int64", "numpy-isclose-int64", False, "")]),
            # 4. chararray.partition and rpartition: wrong on stock, not repaired by either partition patch
            "char": ("import numpy as np\nc = np.char.array(['b'])\nc.partition('bc')\nc.rpartition(s)\n"
                     "from numpy.core.defchararray import chararray\ne = chararray((2,))\ne.partition(s)\n",
                     [(3, CH, None, False, ""), (4, CH, None, False, ""), (7, CH, None, False, "")]),
            # 5. n = 0: {} is the one partition of 0 for every k and every m >= 0; only m below 0 is wrong
            "n0_right": (part + "partitions(0, 2, 0)\npartitions(0, m=0, k=0)\npartitions(0, 0, 2)\n"
                         "partitions(0, k=0)\npartitions(0, m=0)\npartitions(0, 3, -1)\npartitions(0, k=-1)\n"
                         "partitions(0, m=2, k=2)\npartitions(n=0, k=0)\n", []),
            "n0_wrong": (part + "partitions(0, -1, 2)\npartitions(0, m=-1)\npartitions(0, m=-1, k=0)\n"
                         "partitions(n, 2, 0)\npartitions(5, 2, 0)\npartitions(5, k=0)\n",
                         [(2, "r2_13_sympy_partitions_empty:m_low", None, False, ""),
                          (3, "r2_13_sympy_partitions_empty:m_alone", None, False, ""),
                          (4, "r2_13_sympy_partitions_empty:m_low", None, False, ""),
                          (5, "r2_13_sympy_partitions_empty:k_low", None, False, ""),
                          (6, "r2_13_sympy_partitions_empty:k_low", None, False, ""),
                          (7, "r2_13_sympy_partitions_empty:k_alone", None, False, "")]),
        }
        d = tempfile.mkdtemp()
        for name, (src, _) in cases.items():
            with open(os.path.join(d, name + ".py"), "w", encoding="utf-8") as fh:
                fh.write(src)
        r = scan.scan(d, print_report=False)
        got = {name: [] for name in cases}
        for f in r["findings"]:
            got[os.path.basename(f["file"])[:-3]].append(
                (f["line"], f["rule"], f["fix"], f["bound_early"], f["unfixed_by"]))
        self.assertEqual({k: sorted(v) for k, v in got.items()}, {k: sorted(v) for k, (_, v) in cases.items()})
        out = io.StringIO()
        old, sys.stdout = sys.stdout, out
        try:
            scan.print_scan(r)
        finally:
            sys.stdout = old
        text = out.getvalue()
        blocks = {os.path.basename(b.split("\n", 1)[0])[:-3]: b for b in text.split("\n\n") if b.strip()}
        self.assertIn("no replacement in this package for this file: it mentions float32, and the replacement "
                      "for this call works for float64 data only", blocks["pca32"])
        self.assertNotIn("sklearn-pca-offset", blocks["pca32"])
        self.assertIn("proven replacement in this package: sklearn-pca-offset (opt-in) for float64 data only "
                      "(float32 data stays wrong with it on)", blocks["pca64"])
        self.assertNotIn("switch it on before", blocks["pca64"] + blocks["late"])
        # the isclose group (isclose is bound early), partitions and fcluster; not linkage
        self.assertEqual(blocks["early"].count("switch it on before this file is imported"), 3)
        # a busy group gives the advice when any of its lines needs it, not only when its first one does
        with open(os.path.join(d, "group.py"), "w", encoding="utf-8") as fh:
            fh.write("from numpy import allclose, isclose\nallclose(a, b)\nisclose(a, b)\n")
        r = scan.scan(os.path.join(d, "group.py"), print_report=False)
        self.assertEqual([f["bound_early"] for f in r["findings"]], [False, True])
        out = io.StringIO()
        old, sys.stdout = sys.stdout, out
        try:
            scan.print_scan(r)
        finally:
            sys.stdout = old
        self.assertIn("switch it on before this file is imported", out.getvalue())

    def test_fcluster_monocrit_length_rule_fires_where_criterion_reads_monocrit(self):
        """r3_01: fcluster does not check the length of monocrit with criterion 'monocrit' or 'maxclust_monocrit'.
        The call is found where the criterion is one of those two; a variable criterion gives "maybe". Text only."""
        R1, R3 = "r1_cluster_fcluster_maxclust_monocrit", "r3_01_fcluster_monocrit_length"
        F = "from scipy.cluster.hierarchy import fcluster\n"
        H = "import scipy.cluster.hierarchy as H\n"

        def got(src):
            return sorted((f["rule"], f["level"]) for f in scan.scan_source(src))
        cases = [
            (F + "r = fcluster(Z, 0.5, 'monocrit', monocrit=mc)\n", [(R3, "call")]),               # by position
            (F + "r = fcluster(Z, 0.5, criterion='monocrit', monocrit=mc)\n", [(R3, "call")]),     # by keyword
            (H + "r = H.fcluster(Z, t=0.5, monocrit=mc, criterion='monocrit')\n", [(R3, "call")]),
            (F + "r = fcluster(Z, 3, 'maxclust_monocrit', monocrit=mc)\n", [(R1, "call"), (R3, "call")]),
            (H + "r = H.fcluster(Z, 3, criterion='maxclust_monocrit', monocrit=mc)\n", [(R1, "call"), (R3, "call")]),
            (F + "r = fcluster(Z, 3, 'distance')\n", []),
            (F + "r = fcluster(Z, 3, criterion='maxclust')\n", []),
            (F + "r = fcluster(Z, 1.0, 'inconsistent', depth=2)\n", []),
            (F + "r = fcluster(Z, 1.0)\n", []),                                                    # default: inconsistent
            (F + "r = fcluster(Z, 1.0, criterion='MONOCRIT', monocrit=mc)\n", []),                 # scipy 1.18.1 raises ValueError
            (F + "r = fcluster(Z, t, crit, monocrit=mc)\n", [(R1, "maybe"), (R3, "maybe")]),        # held in a variable
            (F + "r = fcluster(Z, t, criterion=crit)\n", [(R1, "maybe"), (R3, "maybe")]),
            (F + "crit = 'monocrit'\nr = fcluster(Z, t, criterion=crit)\n", [(R1, "maybe"), (R3, "maybe")]),
            (F + "r = fcluster(Z, t, **opts)\n", [(R1, "maybe"), (R3, "maybe")]),
        ]
        for src, want in cases:
            self.assertEqual(got(src), want, src)
        # the rule covers the same names as the r1 rule on this function, no more
        self.assertEqual(scan_rules.RULES[R3]["calls"], scan_rules.RULES[R1]["calls"])
        self.assertTrue(scan_rules.RULES[R3].get("unfixed"))
        self.assertNotIn(R3, scan_rules.FIXES["scipy.cluster.hierarchy.fcluster"])
        self.assertEqual(scan_rules.FIXES["scipy.cluster.hierarchy.fcluster"], {R1: "scipy-fcluster-monocrit"})

    def test_fcluster_monocrit_length_finding_names_no_replacement(self):
        """The patch scipy-fcluster-monocrit hands a monocrit of the wrong length to stock unchanged: the r3_01
        finding names no fix and gives no advice to switch one on, while the r1 finding on the same call keeps its."""
        R1, R3 = "r1_cluster_fcluster_maxclust_monocrit", "r3_01_fcluster_monocrit_length"
        d = tempfile.mkdtemp()
        srcs = {"mono": "from scipy.cluster.hierarchy import fcluster\nr = fcluster(Z, 0.5, 'monocrit', monocrit=mc)\n",
                "both": "from scipy.cluster.hierarchy import fcluster\n"
                        "r = fcluster(Z, 3, criterion='maxclust_monocrit', monocrit=mc)\n"}
        for name, src in srcs.items():
            with open(os.path.join(d, name + ".py"), "w", encoding="utf-8") as fh:
                fh.write(src)
        r = scan.scan(d, print_report=False)
        by = {(os.path.basename(f["file"])[:-3], f["rule"]): f for f in r["findings"]}
        self.assertEqual(sorted(by), [("both", R1), ("both", R3), ("mono", R3)])
        for key in (("both", R3), ("mono", R3)):
            self.assertEqual((by[key]["fix"], by[key]["bound_early"], by[key]["level"]), (None, False, "call"), key)
        self.assertEqual((by[("both", R1)]["fix"], by[("both", R1)]["bound_early"]), ("scipy-fcluster-monocrit", True))
        self.assertEqual(r["faults"][R3]["fixes"], [])
        self.assertEqual(r["faults"][R1]["fixes"], ["scipy-fcluster-monocrit"])
        out = io.StringIO()
        old, sys.stdout = sys.stdout, out
        try:
            scan.print_scan(r)
        finally:
            sys.stdout = old
        # one entry per finding: "  line N: code" and its detail lines
        entries = {}
        for block in out.getvalue().split("\n\n"):
            head, _, body = block.partition("\n")
            for entry in body.split("\n  line "):
                rid = next((x for x in (R1, R3) if "[" + x + "]" in entry), None)
                if rid:
                    entries[(os.path.basename(head.strip())[:-3], rid)] = entry
        self.assertEqual(sorted(entries), [("both", R1), ("both", R3), ("mono", R3)])
        for key in (("both", R3), ("mono", R3)):
            e = entries[key]
            self.assertIn("no replacement in this package yet", e)
            self.assertIn("the fault needs: a monocrit that does not hold one value for each row of Z", e)
            self.assertNotIn("scipy-fcluster-monocrit", e)
            self.assertNotIn("proven replacement", e)
            self.assertNotIn("switch it on before", e)
        e = entries[("both", R1)]
        self.assertIn("proven replacement in this package: scipy-fcluster-monocrit", e)
        self.assertIn("switch it on before this file is imported", e)

    def test_scanner_imports_no_library_and_runs_nothing(self):
        code = ("import sys; sys.path.insert(0, %r); import builtins; real = builtins.__import__\n"
                "def imp(n, *a, **k):\n"
                "    if n.split('.')[0] in ('numpy', 'scipy', 'pdfminer', 'sklearn', 'sympy', 'shapely'):\n"
                "        raise ImportError('blocked ' + n)\n"
                "    return real(n, *a, **k)\n"
                "builtins.__import__ = imp\n"
                "from knownwrong import scan\n"
                "src = 'import os\\nfrom scipy.cluster.hierarchy import is_isomorphic\\n'\n"
                "src += 'os.system(\"echo SHOULD-NOT-RUN\")\\nis_isomorphic([0], [0])\\n'\n"
                "print(len(scan.scan_source(src)))" % _path.LAYER)
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "1")


if __name__ == "__main__":
    unittest.main()
