"""Where a program can meet each known fault: the rules the scanner (scan.py) reads. Standard library only.

A rule id is an audit check id (knownwrong/checks/), or "patch:<patch id>" for a replacement that has no audit
check of its own; either may carry ":<suffix>" when one fault needs two rules. A rule says which names in source
text lead to the function, and which arguments the fault needs as far as source text can show them.

Where the function is (at least one):
  calls       dotted public names of the function, as a user would import them
  methods     (dotted class name, method name): a method called on an object the same file builds from that class
  attributes  (dotted class name, attribute name): a property read on such an object
  ops         (dotted class name, operator): "[]=" item assignment, "[]" item read, or one of "@", "*", "**", "/",
              "//", "+", "-";
              with "op_right": "negative" the fault needs a negative right operand (a literal 0 or more: no finding);
              with "op_right": "whole number" a whole number on the right (a literal 2.0, 1j or True: no finding);
              with "op_other": "not a number" a plain number as the other operand means no finding;
              with "op_other": "whole number" the fault needs a whole number as the other operand, on either side
              (a literal 2.0, 1j or True: no finding);
              for "[]=" and "[]": with "key_min": N the fault needs a key of at least N entries, and with
              "key_none": True a key that holds None, and with "key_list": True a key that holds an index list or
              array (only those can name a position twice); a key WRITTEN OUT that cannot meet this (A[0, [1, 1]]
              has two entries and no None; A[0, 1] and A[0, :] hold only numbers and slices) gives no finding, a key
              held in a variable still gives "maybe"
  syntax      "percent-format": the % presentation type of numbers in format(), str.format() and f-strings

What the fault needs, as far as the call shows it (all optional):
  when          {keyword: (values...)}: one of these values; a literal other value means no finding. A wanted True
                or False is a flag and is compared by truth (lower=0, lower=0.0, lower=None are False); True and
                False also match a wanted integer 1 and 0; otherwise the type must match: 1.0 is not 1 and "1" is
                not 1 (an integer option usually refuses a float)
  when_not      {keyword: (values...)}: any value except these
  greater       {keyword: number}: a value above the number
  less          {keyword: number}: a value below the number
  even          keywords whose value must be an even whole number
  at_least      {keyword: number}: a value at or above the number
  present       keywords that must be passed (a literal None counts as not passed; a variable may be None: "maybe";
                a list, tuple, set or dict written out counts as passed)
  literal_test  ((keywords...), function): when ALL of these are written out as numbers, the function says whether
                the fault can show (partitions: m * k < n); otherwise it is not asked
  absent        keywords that must NOT be passed (a literal None counts as not passed; a variable: "maybe")
  unknown_if_absent  keywords whose value, when left out or None, comes from the data (m = len(x)): "maybe"
  not_containing {keyword: (characters...)}: a string value that holds none of these characters
  whole_number  keywords whose value must be a whole number written out (100, -3; not True, 2.5 or 1j); a
                variable gives "maybe"
  nargs         the call must pass exactly this many positional arguments (with *args: "maybe")
  norm          {keyword: "codec"}: compare codec names without case, "-" and "_"
  pos           {keyword: index}: where the keyword sits when passed by position; the index may be a mapping
                {call name: index, "*": index} when it differs between the names of one rule
  default       {keyword: value}: the library's default, used when the call leaves the keyword out (may also be a
                mapping per call name)
  literal_only  True: when a needed value is not written out as a literal, report nothing (instead of "maybe");
                for very common calls such as open()
  needs_name    a finding is reported only when the call's own text holds one of these names, or when its first
                argument is a plain variable and the file holds the name

How it is reported (all optional):
  effect      "wrong answer" (default), "raises" (an error on valid input), "hangs", or "faster"
  needs       plain words for the data the fault needs
  label       the words the report prints for the kind of fault, where the usual ones for "effect" do not fit
  related     for a rule on a function the audit check does NOT run itself (a sibling that shows the same fault):
              plain words for how it relates to the audited one; the report prints them
  relatives   names in "calls" that the audit check does not run itself, in a rule whose other names it does run;
              the report prints RELATIVE beside a finding on one of them
  busy        True for a very common function whose fault needs unusual data: listed once per file
  max_level   "maybe": never report this rule as "call" (with maybe_why: the reason shown)
  text        plain words for a rule that has no audit check
  fix_scope   plain words for what the patch named in FIXES repairs, printed with it (PCA: float64 data only)
  unfixed_if_names  when the file holds one of these names as a word anywhere (float32), the finding names no fix:
              the text may show a form the patch does not repair (the whole file is read, so this errs on the side
              of naming none)

SKIP lists audit checks that deliberately have no rule, with the reason.
FACTORIES maps a function to the class of the object it returns, with the same kind of conditions as a rule
(diags_array(...) gives a dia_array when format is left out or is "dia"; a format that is not written out as a
literal makes the object uncertain).
FIXES maps a public name (or "Class[]=" for an operator) to the patch that covers it, or, where one name carries
several faults, to {fault: patch} for the faults a patch covers. It is filled only for patches
whose last hostile check found no wrong answer; the scanner shows a fix only when that patch is registered in this package. A rule marked
"unfixed": True is a form of the fault that the patch for that name does not repair: its findings name no fix.
FIX_REBINDS lists the names for which the patch must be on before the scanned file binds the name.
The rules for the checks named k_... (faults already reported to the library; k_13 carries no link) live in scan_rules_reported.json.

HOW FAR THE RULES GO. A rule names the audited function, its other public names, and the relatives found so far
that show the same fault (another form of the same function, a method that calls it, a few wrappers). It does NOT
name every library function that calls a faulty one somewhere inside; scan the library's own folder to see those.

KEYWORD-ONLY PARAMETERS. scan_rules_aliases.json also lists, per rule, the parameters that the installed function
takes by keyword only ("kwonly"): such a parameter cannot hide in *args, only in **kwargs.

OTHER PATHS TO THE SAME OBJECT. scan_rules_aliases.json lists further public names of the functions and classes
the rules name: older module paths (scipy.ndimage.filters.median_filter, scipy.stats.distributions.geom), second
homes (sympy.polys.Poly), and, for four sympy rules whose fault lies in a method that many classes share, those
classes. It was made by importing the libraries once on the versions named in its "made_with" and looking each
object up in the __all__ of every public module, and in the module that defines it when that module is public
(sympy.geometry.polygon.Polygon); it is generated, not hand-written, and it is merged into RULES when this module
loads. Its "same" table gives, for every name the rules hold, the shortest name of the same object
(shapely.geometry.Polygon and shapely.Polygon, io.open and builtins.open): the scanner takes two such paths for
one name. A name that a later library version no longer has does no harm: it never matches.
ALIAS_OF and CLASS_ALIAS_OF map such a name to the one a rule lists (per-name settings are looked up there).
"""
import json
import os

_NP_POLY = (("Polynomial", "polynomial"), ("Chebyshev", "chebyshev"), ("Legendre", "legendre"),
            ("Hermite", "hermite"), ("HermiteE", "hermite_e"), ("Laguerre", "laguerre"))
_UTF16 = ("codecs.getincrementaldecoder", "codecs.iterdecode", "codecs.getreader")
_SYMPY_MATRICES = ('Matrix', 'MutableDenseMatrix', 'ImmutableMatrix', 'ImmutableDenseMatrix', 'SparseMatrix', 'MutableSparseMatrix', 'ImmutableSparseMatrix')

RULES = {
    "r1_cluster_fcluster_maxclust_monocrit": {
        "calls": ("scipy.cluster.hierarchy.fcluster",),
        "when": {"criterion": ("maxclust_monocrit",)}, "pos": {"criterion": 2}, "default": {"criterion": "inconsistent"}},
    "r1_cluster_is_isomorphic": {"calls": ("scipy.cluster.hierarchy.is_isomorphic",)},
    "r1_cluster_kmeans2_crash": {
        "calls": ("scipy.cluster.vq.kmeans2",), "effect": "raises",
        "when": {"minit": ("random",)}, "pos": {"minit": 4}, "default": {"minit": "random"}},
    "r1_csgraph_laplacian_function_form": {
        "calls": ("scipy.sparse.csgraph.laplacian",),
        "when": {"form": ("function", "lo")}, "default": {"form": "array"}},
    "r1_optimize_milp_status": {
        "calls": ("scipy.optimize.milp",), "present": ("integrality",), "needs": "integer variables (integrality given)"},
    "r1_shapely_make_valid_structure": {
        "calls": ("shapely.make_valid",), "when": {"method": ("structure",)}, "default": {"method": "linework"}},
    "r1_shapely_simplify_displacement": {
        "calls": ("shapely.simplify",)},
    "r1_shapely_simplify_displacement:method": {
        "methods": tuple((p + c, 'simplify') for p in ("shapely.", "shapely.geometry.") for c in ('Polygon', 'MultiPolygon', 'LinearRing', 'GeometryCollection')),
        "related": "the check calls shapely.simplify; the method of a geometry does the same"},
    "r1_signal_correlate2d_same": {
        "needs": "a kernel with an even number of rows or columns",
        "calls": ("scipy.signal.correlate2d",),
        "when": {"mode": ("same",)}, "pos": {"mode": 2}, "default": {"mode": "full"}},
    "r1_spatial_convexhull_incremental": {
        "calls": ("scipy.spatial.ConvexHull",),
        "when": {"incremental": (True,)}, "pos": {"incremental": 1}, "default": {"incremental": False}},
    "r1_spatial_query_pairs_eps": {
        "methods": (("scipy.spatial.cKDTree", "query_pairs"), ("scipy.spatial.KDTree", "query_pairs")),
        "greater": {"eps": 0}, "when_not": {"p": (2, 2.0)},
        "pos": {"p": 1, "eps": 2}, "default": {"p": 2.0, "eps": 0}},
    "r2_00_barycentric_add_xi": {"methods": (("scipy.interpolate.BarycentricInterpolator", "add_xi"),)},
    "r2_01_pca_covariance_eigh": {
        "calls": ("sklearn.decomposition.PCA",),
        "when": {"svd_solver": ("auto", "covariance_eigh")}, "default": {"svd_solver": "auto"},
        "needs": "data whose mean is far from zero compared with its spread",
        # sklearn-pca-offset repairs float64 data only (its limits: data that stays float32 runs stock, still wrong)
        "fix_scope": "for float64 data only (float32 data stays wrong with it on)",
        "unfixed_if_names": ("float32", "f4")},
    "r2_02_logreg_saga_intercept": {             # saga with an l1 part: given as l1_ratio above 0 ...
        "calls": ("sklearn.linear_model.LogisticRegression",),
        "when": {"solver": ("saga",)}, "default": {"solver": "lbfgs"}, "greater": {"l1_ratio": 0}},
    "r2_02_logreg_saga_intercept:penalty": {     # ... or as penalty="l1" (elasticnet needs l1_ratio above 0: the rule above)
        "calls": ("sklearn.linear_model.LogisticRegression",),
        "when": {"solver": ("saga",), "penalty": ("l1",)}, "default": {"solver": "lbfgs"}, "pos": {"penalty": 0}},
    "r2_02_logreg_saga_intercept:cv": {
        "calls": ("sklearn.linear_model.LogisticRegressionCV",),
        "when": {"solver": ("saga",)}, "default": {"solver": "lbfgs"}, "present": ("l1_ratios",),
        "related": "the check runs LogisticRegression; LogisticRegressionCV fits the same model for each candidate"},
    "r2_02_logreg_saga_intercept:cv_penalty": {
        "calls": ("sklearn.linear_model.LogisticRegressionCV",),
        "when": {"solver": ("saga",), "penalty": ("l1",)}, "default": {"solver": "lbfgs"},
        "related": "the check runs LogisticRegression; LogisticRegressionCV fits the same model for each candidate"},
    "r2_03_roots_laguerre_nan": {
        "calls": ("scipy.special.roots_laguerre",), "at_least": {"n": 364}, "pos": {"n": 0}},
    "r2_03_roots_laguerre_nan:gen": {        # no bound on n: it falls as alpha grows
        "calls": ("scipy.special.roots_genlaguerre", "scipy.special.la_roots"),
        "needs": "n of several hundred; the weights are lost from a smaller n as alpha grows (364 at alpha 0, 350 at "
                 "alpha 100, 300 or fewer at alpha 1000)",
        "related": "the check runs roots_laguerre(n), which calls roots_genlaguerre(n, 0.0)"},
    "r2_04_sympy_limit_besselj": {
        "calls": ("sympy.limit", "sympy.series.limit", "sympy.series.limits.limit"), "needs_name": ("besselj",)},
    "r2_04_sympy_limit_besselj:Limit": {
        "calls": ("sympy.Limit", "sympy.series.Limit", "sympy.series.limits.Limit"), "needs_name": ("besselj",),
        "related": "limit(...) builds this object and calls its doit(): the fault shows when doit() runs on it"},
    "r2_05_sympy_inradius_sign": {
        "attributes": tuple((c, a) for c in ("sympy.Triangle", "sympy.geometry.Triangle", "sympy.geometry.polygon.Triangle")
                            for a in ("inradius", "incircle", "exradii")),
        "needs": "a triangle whose vertices are given clockwise"},
    "r2_06_dia_matmul_zero": {
        "ops": (("scipy.sparse.dia_array", "@"), ("scipy.sparse.dia_matrix", "@"), ("scipy.sparse.dia_matrix", "*")),
        "methods": (("scipy.sparse.dia_array", "dot"), ("scipy.sparse.dia_matrix", "dot")),
        "effect": "raises", "op_other": "not a number",
        "needs": "two dia arrays or matrices, one of them storing only zeros"},
    "r2_07_np_strings_partition": {
        "calls": ("numpy.strings.partition", "numpy.strings.rpartition", "numpy.char.partition", "numpy.char.rpartition")},
    "r2_07_np_strings_partition:chararray": {    # run 12 Dec 2026: wrong on stock, and still wrong with either patch on
        "methods": (("numpy.char.chararray", "partition"), ("numpy.char.chararray", "rpartition")), "unfixed": True,
        "needs": "a separator longer than the array's item width",
        "related": "the check calls numpy.strings.partition; the methods of a chararray cut the separator the same way"},
    "r2_08_polydiv_remainder": {
        "calls": ("numpy.polydiv",), "ops": (("numpy.poly1d", "/"),), "op_other": "not a number"},
    "r2_10_statistics_correlation_overflow": {
        "calls": ("statistics.correlation", "statistics.linear_regression"), "when_not": {"method": ("ranked",)},
        "relatives": ("statistics.linear_regression",)},
    "r2_11_html_unescape_controls": {"calls": ("html.unescape",)},
    "r2_12_format_percent_double_rounding": {
        "syntax": "percent-format", "busy": True,
        "needs": "a value whose hundredfold lands just beside a rounding boundary; only the last printed digit changes"},
    "r2_13_sympy_partitions_empty": {            # m and k both given: no partition exists when m*k < n
        "calls": ("sympy.utilities.iterables.partitions",), "present": ("m", "k"), "pos": {"n": 0, "m": 1, "k": 2},
        "at_least": {"m": 1, "k": 1},     # the form the patch repairs; m or k below 1: :k_low and :m_low below
        "literal_test": (("n", "m", "k"), lambda n, m, k: m * k < n), "needs": "m*k below n"},
    # n = 0 (run 12 Dec 2026, sympy 1.14.0): stock yields {}, the empty partition, which is right for every k and
    # every m >= 0; only m below 0 is wrong there. Hence the literal tests on n below.
    "r2_13_sympy_partitions_empty:k_alone": {    # only k given: the fault shows for k below 1
        "calls": ("sympy.utilities.iterables.partitions",), "present": ("k",), "less": {"k": 1}, "absent": ("m",),
        "pos": {"n": 0, "m": 1, "k": 2}, "unfixed": True, "literal_test": (("n",), lambda n: n != 0)},
    "r2_13_sympy_partitions_empty:m_alone": {    # only m given: the fault shows for m below 1
        "calls": ("sympy.utilities.iterables.partitions",), "present": ("m",), "less": {"m": 1}, "absent": ("k",),
        "pos": {"n": 0, "m": 1, "k": 2}, "unfixed": True, "literal_test": (("n", "m"), lambda n, m: n != 0 or m < 0)},
    "r2_13_sympy_partitions_empty:k_low": {      # m and k both given, k below 1: the patch does not repair it
        "calls": ("sympy.utilities.iterables.partitions",), "present": ("m", "k"), "less": {"k": 1},
        "pos": {"n": 0, "m": 1, "k": 2}, "unfixed": True,
        "literal_test": (("n",), lambda n: n != 0)},     # n = 0 with m below 0: :m_low reports it
    "r2_13_sympy_partitions_empty:m_low": {      # m and k both given, m below 1: the same
        "calls": ("sympy.utilities.iterables.partitions",), "present": ("m", "k"), "less": {"m": 1},
        "pos": {"n": 0, "m": 1, "k": 2}, "unfixed": True, "literal_test": (("n", "m"), lambda n, m: n != 0 or m < 0)},
    "r2_14_sympy_charpoly_typeerror": {
        "methods": tuple((p + c, "charpoly") for p in ("sympy.", "sympy.matrices.") for c in _SYMPY_MATRICES),
        "effect": "raises"},
    "r2_14_sympy_charpoly_typeerror:berkowitz": {
        "methods": tuple((p + c, "berkowitz_charpoly") for p in ("sympy.", "sympy.matrices.") for c in _SYMPY_MATRICES),
        "effect": "raises", "related": "the check runs charpoly; berkowitz_charpoly fails in the same step"},
    "r2_15_hurwitz_zeta_accuracy": {"calls": ("scipy.special.zeta",), "present": ("q",), "pos": {"q": 1}},
    "r2_16_boltzmann_sf": {"calls": ("scipy.stats.boltzmann.sf",)},
    "r2_16_boltzmann_sf:logsf": {
        "calls": ("scipy.stats.boltzmann.logsf",), "related": "the check runs sf; logsf is the logarithm of the same wrong value"},
    "r2_17_triang_sf": {"calls": ("scipy.stats.triang.sf",)},
    "r2_17_triang_sf:logsf": {
        "calls": ("scipy.stats.triang.logsf",), "related": "the check runs sf; logsf is the logarithm of the same wrong value"},
    "r2_18_zipf_ppf_hang": {"calls": ("scipy.stats.zipf.ppf", "scipy.stats.zipf.median"), "effect": "hangs"},
    "r2_18_zipf_ppf_hang:isf": {
        "calls": ("scipy.stats.zipf.isf",), "effect": "hangs", "related": "the check runs ppf; isf(q) runs ppf(1 - q)"},
    "r2_19_rsolve_hang": {
        "calls": ("sympy.rsolve", "sympy.solvers.rsolve", "sympy.solvers.recurr.rsolve"), "effect": "hangs"},
    "r2_20_solveh_banded_n1": {"calls": ("scipy.linalg.solveh_banded",), "effect": "raises",
                               "needs": "a 1 by 1 system given as a band array of two rows"},
    "r2_21_sympy_range_disjoint": {
        "methods": (("sympy.Range", "is_disjoint"), ("sympy.sets.Range", "is_disjoint"),
                    ("sympy.sets.fancysets.Range", "is_disjoint")),
        "needs": "for example two empty Ranges"},
    "r2_22_dok_setitem_repeat": {
        "ops": (("scipy.sparse.dok_array", "[]="), ("scipy.sparse.dok_matrix", "[]=")), "effect": "raises",
        "needs": "an index that names a position more than once, assigned the value 0"},
    "r2_23_coo_setitem_duplicates": {             # a key of numbers and slices only names each position once
        "ops": (("scipy.sparse.coo_array", "[]="),), "key_list": True,
        "needs": "an index that names a position more than once, assigned different values there"},
    "r2_45_coo_setitem_coords_outside": {    # the same assignment, another fault: positions stored outside the array
        "ops": (("scipy.sparse.coo_array", "[]="),), "key_min": 4, "needs": "a key of four or more entries, for example one that starts with a slice or ..., with an index list and a whole number separated by a slice or ..."},
    "r2_46_coo_getitem_layout": {            # reading with the same kind of key: an error, numpy returns the block
        "ops": (("scipy.sparse.coo_array", "[]"),), "key_min": 4, "effect": "raises",
        "label": "an error on valid input, or a result with its axes in the wrong order",
        "needs": "a key of four or more entries, for example one that starts with a slice or ..., with an index list and a whole number separated by a slice or ..."},
    "r2_47_coo_setitem_newaxis": {
        "ops": (("scipy.sparse.coo_array", "[]="),), "key_none": True,
        "needs": "a key that holds None (a new axis) together with an index list"},
    "r2_47_coo_setitem_newaxis:read": {
        "ops": (("scipy.sparse.coo_array", "[]"),), "key_none": True, "effect": "raises",
        "needs": "a key that holds None (a new axis) together with an index list",
        "related": "the check assigns through such a key; reading through it raises an error where numpy returns "
                   "the items"},
    "r2_48_coo_count_nonzero_axis": {
        "methods": (("scipy.sparse.coo_array", "count_nonzero"),), "present": ("axis",), "pos": {"axis": 0},
        "needs": "an array of three or more axes (on one axis the call raises)"},
    "r2_24_np_strings_upper_width": {
        "calls": ("numpy.strings.upper", "numpy.strings.lower", "numpy.char.upper", "numpy.char.lower"),
        "needs": "a case mapping that makes a string longer (upper() of the German sharp s gives SS)"},
    "r2_24_np_strings_upper_width:other_case": {
        "calls": tuple(f"numpy.{m}.{f}" for m in ("strings", "char") for f in ("swapcase", "capitalize", "title")),
        "related": "the check runs upper and lower; swapcase, capitalize and title cut a lengthened result the same way"},
    "r2_24_np_strings_upper_width:chararray": {
        "methods": tuple(("numpy.char.chararray", m) for m in ("upper", "lower", "swapcase", "capitalize", "title")),
        "related": "the check calls numpy.strings.upper; the methods of a chararray call the same functions"},
    "r2_25_isclose_int64": {
        "calls": ("numpy.isclose", "numpy.allclose", "numpy.testing.assert_allclose"), "busy": True,
        "relatives": ("numpy.allclose", "numpy.testing.assert_allclose"),
        "needs": "whole numbers above 2**53 (about 9 followed by 15 zeros) held as 64-bit integers"},
    "r2_27_lfilter_integer": {"calls": ("scipy.signal.lfilter", "scipy.signal.sosfilt"), "effect": "raises"},
    "r2_28_concave_hull_not_covering": {             # ratio 1 is the convex hull, which covers the input
        "calls": ("shapely.concave_hull",), "less": {"ratio": 1}, "default": {"ratio": 0.0}, "pos": {"ratio": 1}},
    "r2_29_spline_transformer_degree0": {
        "calls": ("sklearn.preprocessing.SplineTransformer",),
        "when": {"degree": (0,), "extrapolation": ("constant",)}, "pos": {"degree": 1},
        "default": {"degree": 3, "extrapolation": "constant"}},
    "r2_30_davies_bouldin_same_centroid": {"calls": ("sklearn.metrics.davies_bouldin_score",)},
    "r2_31_kmeans_weighted_more_clusters": {
        "methods": (("sklearn.cluster.KMeans", "fit"), ("sklearn.cluster.KMeans", "fit_predict"),
                    ("sklearn.cluster.KMeans", "fit_transform")),
        "calls": ("sklearn.cluster.k_means",), "relatives": ("sklearn.cluster.k_means",),
        "present": ("sample_weight",), "pos": {"sample_weight": {"sklearn.cluster.k_means": None, "*": 2}}},
    "r2_32_agglomerative_connectivity_complete": {
        "calls": ("sklearn.cluster.AgglomerativeClustering", "sklearn.cluster.FeatureAgglomeration",
                  "sklearn.cluster.linkage_tree"),
        "when": {"linkage": ("complete", "average")}, "present": ("connectivity",),
        "relatives": ("sklearn.cluster.FeatureAgglomeration", "sklearn.cluster.linkage_tree"),
        "default": {"linkage": {"sklearn.cluster.linkage_tree": "complete", "*": "ward"}},
        "pos": {"connectivity": {"sklearn.cluster.linkage_tree": 1}, "linkage": {"sklearn.cluster.linkage_tree": 3}}},
    "r2_33_utf16_incremental_no_bom": {
        "calls": _UTF16 + ("codecs.open", "builtins.open", "io.open", "io.TextIOWrapper"), "effect": "raises",
        "when": {"encoding": ("utf16", "u16", "utf32", "u32")}, "norm": {"encoding": "codec"},
        "not_containing": {"mode": ("w", "x")}, "when_not": {"mode": ("a", "at", "ta", "ab", "ba")},
        "pos": {"encoding": {"codecs.iterdecode": 1, "codecs.open": 2, "builtins.open": 3, "io.open": 3,
                             "io.TextIOWrapper": 1, "*": 0},
                "mode": {"codecs.open": 1, "builtins.open": 1, "io.open": 1, "*": None}},
        "default": {"mode": "r"}, "literal_only": True,
        "needs": "text that does not start with a byte-order mark"},
    "r2_34_hankel1_real_part": {"calls": ("scipy.special.hankel1",)},
    "r2_34_hankel1_real_part:hankel2": {
        "calls": ("scipy.special.hankel2",),
        "related": "the check runs hankel1; hankel2 returns the same wrong real part for a small argument"},
    "r2_35_geom_isf": {"calls": ("scipy.stats.geom.isf",)},
    "r2_36_kappa3_ppf": {"calls": ("scipy.stats.kappa3.ppf",)},
    "r2_37_lil_int8_scalar_mul": {
        "ops": (("scipy.sparse.lil_array", "*"), ("scipy.sparse.lil_matrix", "*")), "effect": "raises",
        "op_other": "whole number",
        "needs": "a whole number as the factor (a Python int), a small integer dtype and a product that does not fit it"},
    "r2_37_lil_int8_scalar_mul:multiply": {
        "methods": tuple((c, m) for c in ("scipy.sparse.lil_array", "scipy.sparse.lil_matrix") for m in ("multiply", "dot")),
        "effect": "raises", "whole_number": ("other",), "pos": {"other": 0},
        "needs": "a whole number as the factor (a Python int), a small integer dtype and a product that does not fit it",
        "related": "the check uses the * operator; multiply() and dot() with a number run the same code"},
    "r2_38_polynomial_fromroots_empty": {
        "calls": tuple(f"numpy.polynomial.{c}.fromroots" for c, _ in _NP_POLY)
        + tuple(f"numpy.polynomial.{m}.{c}.fromroots" for c, m in _NP_POLY),
        "effect": "raises", "needs": "an empty list of roots"},
    "r2_40_polyder_high_order": {"calls": ("numpy.polyder",)},
    "r2_41_zoom_fft_m1_endpoint": {
        "calls": ("scipy.signal.zoom_fft",), "effect": "raises",
        "when": {"endpoint": (True,), "m": (1,)}, "pos": {"m": 2}, "default": {"endpoint": False},
        "unknown_if_absent": ("m",)},
    "r2_41_zoom_fft_m1_endpoint:class": {
        "calls": ("scipy.signal.ZoomFFT",), "effect": "raises",
        "when": {"endpoint": (True,), "m": (1,)}, "pos": {"m": 2}, "default": {"endpoint": False},
        "unknown_if_absent": ("m",),
        "related": "the check runs zoom_fft; building a ZoomFFT does the same division"},
    "r2_42_segmentize_zero_length": {"calls": ("shapely.segmentize",), "effect": "raises",
                                     "needs": "for example a line whose two points are the same"},
    "r2_42_segmentize_zero_length:method": {
        "methods": tuple((p + c, 'segmentize') for p in ("shapely.", "shapely.geometry.") for c in ('LineString', 'LinearRing', 'MultiLineString', 'Polygon', 'MultiPolygon', 'GeometryCollection')),
        "effect": "raises",
        "related": "the check calls shapely.segmentize; the method of a geometry does the same"},
    "r2_43_normalize_drops_vertex": {"calls": ("shapely.normalize",)},
    "r2_43_normalize_drops_vertex:method": {
        "methods": tuple((p + c, 'normalize') for p in ("shapely.", "shapely.geometry.") for c in ('Polygon', 'MultiPolygon', 'GeometryCollection')),
        "related": "the check calls shapely.normalize; the method of a geometry does the same"},
    "r2_44_pca_arpack_constant": {
        "calls": ("sklearn.decomposition.PCA",), "effect": "raises",
        "when": {"svd_solver": ("arpack",)}, "default": {"svd_solver": "auto"}},
    "r2_44_pca_arpack_constant:kernel": {
        "calls": ("sklearn.decomposition.KernelPCA",), "effect": "raises",
        "when": {"eigen_solver": ("arpack",)}, "default": {"eigen_solver": "auto"},
        "present": ("n_components",), "pos": {"n_components": 0},
        "needs": "constant data and n_components given",
        "related": "the check runs PCA; KernelPCA with the arpack solver fails in the same way"},
    "r2_44_pca_arpack_constant:kernel_auto": {
        "calls": ("sklearn.decomposition.KernelPCA",), "effect": "raises", "busy": True,
        "when": {"eigen_solver": ("auto",)}, "default": {"eigen_solver": "auto"},
        "less": {"n_components": 10}, "pos": {"n_components": 0},     # left out: all components, the dense solver
        "needs": "constant data, more than 200 samples and fewer than 10 components (the default solver is then arpack)",
        "related": "the check runs PCA; KernelPCA with the arpack solver fails in the same way"},
    "r2_44_pca_arpack_constant:isomap": {
        "calls": ("sklearn.manifold.Isomap",), "effect": "raises",
        "when": {"eigen_solver": ("arpack",)}, "default": {"eigen_solver": "auto"}, "needs": "constant data",
        "related": "the check runs PCA; Isomap runs KernelPCA inside, which fails in the same way with the arpack solver"},
    "r2_44_pca_arpack_constant:isomap_auto": {
        "calls": ("sklearn.manifold.Isomap",), "effect": "raises", "busy": True,
        "when": {"eigen_solver": ("auto",)}, "default": {"eigen_solver": "auto", "n_components": 2},
        "less": {"n_components": 10},
        "needs": "constant data, more than 200 samples and fewer than 10 components (the default solver is then arpack)",
        "related": "the check runs PCA; Isomap runs KernelPCA inside, which fails in the same way with the arpack solver"},
    "r2_44_pca_arpack_constant:nearest_centroid": {
        "calls": ("sklearn.neighbors.NearestCentroid",), "effect": "raises", "needs": "every feature constant",
        "related": "the check runs PCA, not this class"},
    "r3_01_fcluster_monocrit_length": {       # the same call as r1 above, another fault; scipy-fcluster-monocrit hands
        "calls": ("scipy.cluster.hierarchy.fcluster",),   # a monocrit of the wrong length to stock unchanged
        "when": {"criterion": ("monocrit", "maxclust_monocrit")}, "pos": {"criterion": 2},
        "default": {"criterion": "inconsistent"}, "unfixed": True,
        "needs": "a monocrit that does not hold one value for each row of Z (scipy does not check its length)"},
    # ---- replacements without an audit check of their own
    "patch:scipy-olo": {
        "calls": ("scipy.cluster.hierarchy.optimal_leaf_ordering",),
        "text": "optimal_leaf_ordering returns leaf orders that are not optimal (scipy issue 11227)."},
    "patch:scipy-olo:linkage": {
        "calls": ("scipy.cluster.hierarchy.linkage",),
        "when": {"optimal_ordering": (True,)}, "pos": {"optimal_ordering": 3}, "default": {"optimal_ordering": False},
        "text": "linkage(..., optimal_ordering=True) returns leaf orders that are not optimal (scipy issue 11227)."},
    "patch:pdfminer-textboxes": {
        "calls": ("pdfminer.high_level.extract_text", "pdfminer.high_level.extract_pages"), "effect": "faster",
        "text": "On pages with 1,000 or more text boxes the layout step builds a heap of all box pairs; "
                "a replacement gives the same layout tree without it."},
    "patch:pdfminer-textboxes:to_fp": {
        "calls": ("pdfminer.high_level.extract_text_to_fp",), "effect": "faster", "present": ("laparams",),
        "pos": {"laparams": 4},
        "text": "On pages with 1,000 or more text boxes the layout step builds a heap of all box pairs; "
                "a replacement gives the same layout tree without it."},
}

_REPORTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_rules_reported.json")
if os.path.exists(_REPORTED):
    with open(_REPORTED, encoding="utf-8") as _f:
        for _rid, _rule in json.load(_f).items():
            RULES.setdefault(_rid, _rule)

# functions that build an object of a class the rules follow: f(...) counts as Class(...)
FACTORIES = {
    "scipy.sparse.diags_array": {"class": "scipy.sparse.dia_array",
                                 "when": {"format": (None, "dia")}, "default": {"format": None}},
    "scipy.sparse.diags": {"class": "scipy.sparse.dia_matrix",
                           "when": {"format": (None, "dia")}, "pos": {"format": 3}, "default": {"format": None}},
    "numpy.char.array": {"class": "numpy.char.chararray"},
    "numpy.char.asarray": {"class": "numpy.char.chararray"},
    # three points: sympy returns a Triangle. With a true n it takes the arguments as centre, radius and rotation
    # of a RegularPolygon (three Points and n=3 raise); sympy tests "if n:", so 0, None and False are "no n".
    "sympy.Polygon": {"class": "sympy.Triangle", "nargs": 3, "when": {"n": (False,)}, "default": {"n": 0}},
    "sympy.diag": {"class": "sympy.Matrix"},
    "sympy.eye": {"class": "sympy.Matrix"},
    "sympy.zeros": {"class": "sympy.Matrix"},
    "sympy.ones": {"class": "sympy.Matrix"},
}

SKIP = {
    "r2_09_tree_tiny_spread": "the scikit-learn developers treat this as intended behaviour; flagging every decision "
                              "tree would be noise",
}

# public name (or "Class[]=") -> patch id. Only patches whose hostile check ended in "holds".
FIXES = {
    "scipy.cluster.hierarchy.is_isomorphic": "scipy-is-isomorphic",
    "numpy.strings.partition": "numpy-strings-partition",
    "numpy.char.partition": "numpy-strings-partition",
    "numpy.core.defchararray.partition": "numpy-strings-partition",     # the same function as numpy.char.partition
    "scipy.sparse.coo_array[]=": {"r2_23_coo_setitem_duplicates": "scipy-coo-setitem-duplicates",
                                  "r2_45_coo_setitem_coords_outside": "scipy-coo-setitem-duplicates"},
    # not r3_01 (a monocrit of the wrong length): the patch hands that call to stock unchanged
    "scipy.cluster.hierarchy.fcluster": {"r1_cluster_fcluster_maxclust_monocrit": "scipy-fcluster-monocrit"},
    "scipy.cluster.hierarchy.optimal_leaf_ordering": "scipy-olo",
    "scipy.cluster.hierarchy.linkage": "scipy-olo",
    "pdfminer.high_level.extract_text": "pdfminer-textboxes",
    "pdfminer.high_level.extract_pages": "pdfminer-textboxes",
    "pdfminer.high_level.extract_text_to_fp": "pdfminer-textboxes",
    "numpy.strings.rpartition": "numpy-strings-rpartition",
    "numpy.char.rpartition": "numpy-strings-rpartition",
    "statistics.correlation": {"k_05_correlation_tiny_inputs": "py-statistics-correlation",
                               "r2_10_statistics_correlation_overflow": "py-statistics-correlation"},
    "statistics.linear_regression": "py-statistics-linear-regression",
    "scipy.interpolate.BarycentricInterpolator.add_xi": "scipy-barycentric-add-xi",
    "sympy.utilities.iterables.partitions": "sympy-partitions-bound",
    "numpy.strings.upper": "numpy-strings-case",
    "numpy.char.upper": "numpy-strings-case",
    "numpy.core.defchararray.upper": "numpy-strings-case",
    "numpy.strings.lower": "numpy-strings-case",
    "numpy.char.lower": "numpy-strings-case",
    "numpy.core.defchararray.lower": "numpy-strings-case",
    "numpy.strings.capitalize": "numpy-strings-case",
    "numpy.char.capitalize": "numpy-strings-case",
    "numpy.core.defchararray.capitalize": "numpy-strings-case",
    "numpy.strings.swapcase": "numpy-strings-case",
    "numpy.char.swapcase": "numpy-strings-case",
    "numpy.core.defchararray.swapcase": "numpy-strings-case",
    "numpy.strings.title": "numpy-strings-case",
    "numpy.char.title": "numpy-strings-case",
    "numpy.core.defchararray.title": "numpy-strings-case",
    "numpy.core.defchararray.rpartition": "numpy-strings-rpartition",
    "sympy.geometry.Triangle.inradius": "sympy-triangle-inradius",
    "sympy.geometry.polygon.Triangle.inradius": "sympy-triangle-inradius",
    "sympy.geometry.Triangle.incircle": "sympy-triangle-inradius",
    "sympy.geometry.polygon.Triangle.incircle": "sympy-triangle-inradius",
    "sympy.geometry.Triangle.exradii": "sympy-triangle-exradii",
    "sympy.geometry.polygon.Triangle.exradii": "sympy-triangle-exradii",
    # added after the seventeenth check (11 Dec 2026): each name below was run with its patch on and came out
    # repaired (the check's own runtime probe)
    "sympy.Triangle.inradius": "sympy-triangle-inradius",          # also what sympy.Polygon(a, b, c) builds
    "sympy.Triangle.incircle": "sympy-triangle-inradius",
    "sympy.Triangle.exradii": "sympy-triangle-exradii",
    "scipy.sparse.csgraph.laplacian": "scipy-laplacian-function-form",
    "scipy.interpolate.polyint.BarycentricInterpolator.add_xi": "scipy-barycentric-add-xi",
    "numpy.char.chararray.upper": "numpy-strings-case",
    "numpy.char.chararray.lower": "numpy-strings-case",
    "numpy.char.chararray.swapcase": "numpy-strings-case",
    "numpy.char.chararray.capitalize": "numpy-strings-case",
    "numpy.char.chararray.title": "numpy-strings-case",
    "numpy.core.defchararray.chararray.upper": "numpy-strings-case",
    "numpy.core.defchararray.chararray.lower": "numpy-strings-case",
    "numpy.core.defchararray.chararray.swapcase": "numpy-strings-case",
    "numpy.core.defchararray.chararray.capitalize": "numpy-strings-case",
    "numpy.core.defchararray.chararray.title": "numpy-strings-case",
    # the three fixes merged on 11 Dec 2026. Each name was run with its patch on, every module imported before the
    # patch was switched on. numpy.matlib.isclose and numpy.matlib.polydiv are copies of numpy's names made when
    # numpy.matlib is imported, and p / q on poly1d objects goes to stock: no fix is named for those.
    "numpy.isclose": "numpy-isclose-int64",
    "numpy.allclose": "numpy-isclose-int64",
    "numpy.testing.assert_allclose": "numpy-isclose-int64",
    "numpy.core.numeric.isclose": "numpy-isclose-int64",
    "numpy.core.numeric.allclose": "numpy-isclose-int64",
    "numpy.ma.testutils.assert_allclose": "numpy-isclose-int64",
    "numpy.matlib.allclose": "numpy-isclose-int64",
    "numpy.polydiv": {"r2_08_polydiv_remainder": "numpy-polydiv-remainder"},    # not k_40 (a leading zero)
    "sklearn.decomposition.PCA": {"r2_01_pca_covariance_eigh": "sklearn-pca-offset"},   # not r2_44 (arpack)
}

# The names in FIXES whose patch replaces the very object the name is bound to: a name bound by 'from ... import'
# before the patch is switched on keeps stock, so the report says to switch it on first. For every other name the
# patch replaces something the function looks up at call time (an inner function, a method of the class), and an
# early-bound name reaches it too. Found 12 Dec 2026 by binding each name, enabling its patch and looking the name
# up again (numpy 2.5.3, scipy 1.18.1, scikit-learn, sympy 1.14.0, Python 3.13).
FIX_REBINDS = frozenset({
    "numpy.isclose", "numpy.core.numeric.isclose", "numpy.polydiv", "numpy.strings.partition",
    "numpy.strings.rpartition", "scipy.cluster.hierarchy.fcluster", "scipy.cluster.hierarchy.is_isomorphic",
    "scipy.cluster.hierarchy.optimal_leaf_ordering", "scipy.sparse.csgraph.laplacian", "statistics.correlation",
    "statistics.linear_regression", "sympy.utilities.iterables.partitions",
})


RELATIVE = "the audit check runs a close relative of this function, not this function itself"
ALIAS_OF = {}           # another public path to a function -> the name a rule lists
CLASS_ALIAS_OF = {}     # another public path to a class -> the class name a rule lists
EXTRA_CLASSES = {}      # rule id -> further classes that share the faulty method itself
SAME_OBJECT = {}        # a listed name -> a shorter listed name that is the same object (shapely.geometry.Polygon)
_ALIASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_rules_aliases.json")
if os.path.exists(_ALIASES):
    with open(_ALIASES, encoding="utf-8") as _f:
        _a = json.load(_f)
    ALIAS_OF.update(_a.get("calls", {}))
    CLASS_ALIAS_OF.update(_a.get("classes", {}))
    EXTRA_CLASSES.update({_k: tuple(_v) for _k, _v in _a.get("extra_classes", {}).items()})
    SAME_OBJECT.update(_a.get("same", {}))
    for _rid, _rule in RULES.items():
        if "calls" in _rule:
            _have = set(_rule["calls"])
            _rule["calls"] = tuple(_rule["calls"]) + tuple(sorted(_n for _n, _o in ALIAS_OF.items()
                                                                  if _o in _have and _n not in _have))
        for _kind in ("methods", "attributes", "ops"):
            if _kind in _rule:
                _pairs = [tuple(_x) for _x in _rule[_kind]]
                _more = {(_n, _attr) for _c, _attr in _pairs for _n, _o in CLASS_ALIAS_OF.items() if _o == _c}
                _base = _rid if _rid.startswith("patch:") else _rid.split(":")[0]
                _more |= {(_c, _attr) for _c in EXTRA_CLASSES.get(_base, ()) for _, _attr in _pairs}
                _rule[_kind] = tuple(_pairs) + tuple(sorted(_more - set(_pairs)))
    for _n, _o in ALIAS_OF.items():
        if _o in FACTORIES:
            FACTORIES.setdefault(_n, FACTORIES[_o])
    for _rid, _m in _a.get("kwonly", {}).items():      # {keyword: [names of the rule that take it by keyword only]}
        if _rid.startswith("factory:"):
            if _rid[8:] in FACTORIES:
                FACTORIES[_rid[8:]]["kwonly"] = _m
        elif _rid in RULES:
            RULES[_rid]["kwonly"] = _m


def one_name(dotted: str) -> str:
    """One name for every public path to the same library object, as far as the generated tables know it."""
    if dotted in SAME_OBJECT:
        return SAME_OBJECT[dotted]
    d = ALIAS_OF.get(dotted) or CLASS_ALIAS_OF.get(dotted) or dotted
    return SAME_OBJECT.get(d, d)


def fault_of(rule_id: str) -> str:
    """The fault a rule belongs to: the audit check id, or "patch:<patch id>"; a ":<suffix>" is dropped."""
    parts = rule_id.split(":")
    return ":".join(parts[:2]) if parts[0] == "patch" else parts[0]


def check_of(rule_id: str):
    """The audit check id behind a rule, or None for a "patch:" rule."""
    return None if rule_id.startswith("patch:") else rule_id.split(":")[0]
