"""Which tests can run where. The one place that sorts the test suite into groups; .github/workflows/ci.yml calls it.

    python tests/ci_select.py check                 every test is in exactly one group, every name below exists
    python tests/ci_select.py list GROUP            the test ids of a group (as this interpreter would run them)
    python tests/ci_select.py GROUP [GROUP ...]     run those groups with plain unittest (exit 1 on a failure)

Groups (decided by reading each test; standard library only, no new dependency):
  independent      needs none of numpy, scipy, scikit-learn, sympy, shapely, pdfminer.six: pure logic, the scanner,
                   the core contract with toy modules (pinned against pip's own version), the ledger, the
                   missing-library paths, and the texts of the patches
  needs_libraries  imports the inspected libraries but asserts nothing tied to one exact version (it may still
                   fail on a version whose API or behaviour moved: that is information, not a pinned assumption)
  pinned           needs the exact proven set: patch certificates, hash checks, enable()/shadow() of a real patch
                   (refused by design anywhere else), or PRESENT for a fault. Today: CPython 3.13.15, numpy 2.5.3,
                   scipy 1.18.1, scikit-learn 1.9.1, sympy 1.14.0, pdfminer.six 20260107 (shapely 2.1.2 audited)
  all              every test file (the same as python -m unittest discover -s tests)

Two refinements, applied when a group is run (they never move a test between groups):
  * NEEDS_PYTHON: tests whose scanner corpus holds syntax newer than the running Python are not run there
    (the scanner parses with the running interpreter's ast and correctly raises SyntaxError).
  * SUSPECT_OFF_WINDOWS: tests that, by reading, assume something only true on Windows. They are left out of
    'independent' on the platforms named and form the group 'suspect', which CI runs without blocking.
TIMED lists the tests that assert on wall-clock time (informational: they stay in their groups).
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))

IND, LIB, PIN = "independent", "needs_libraries", "pinned"

# file: (group of every test not named below, {group: [test methods]})
TABLE = {
    "test_audit.py": (IND, {
        LIB: ["test_no_errors_and_counts"],                  # no check may ERROR on the installed versions
        PIN: ["test_reproduced_faults_present"],             # all PRESENT; skipUnless the five library versions match
    }),
    "test_contract.py": (PIN, {
        IND: [  # toy modules pinned under pip's version, or no library at all
            "test_imports_with_stdlib_only", "test_enable_guard_fallback_and_exact_restore",
            "test_restore_on_error_inside_context", "test_hash_refusal_on_tampered_copy",
            "test_unknown_version_and_missing_target_refused", "test_certificate_failure_refused",
            "test_functools_wraps_impostor_refused", "test_tampered_code_object_same_source_refused",
            "test_descriptor_and_c_targets", "test_nested_enabled_and_refused_enable_leave_other_patches_on",
            "test_shadow_scope_and_no_raise_into_caller", "test_guard_result_must_be_a_tuple_of_two",
            "test_raising_guard_falls_back_and_records", "test_guard_returning_garbage_falls_back",
            "test_wrong_arity_raises_stock_message", "test_failing_replacement_returns_stock_and_is_counted",
            "test_wrapper_keeps_attributes", "test_wrapper_that_outlives_its_patch_calls_stock",
            "test_failed_install_undoes_what_it_set", "test_shadow_does_not_consume_a_generator_argument",
            "test_keyword_names_of_a_str_subclass_go_straight_to_stock",
            "test_exact_type_helpers_run_no_code_of_the_caller",
            "test_bench_goes_on_after_an_error_and_leaves_the_callers_patches_on",
            "test_shadow_writes_a_line_also_when_the_guard_is_not_asked",
            "test_disable_keeps_the_record_when_the_slot_cannot_be_restored",
            "test_shadow_writes_no_line_when_stock_raises_and_threads_lose_no_line",
            "test_a_stock_warning_is_reported_against_the_wrapper", "test_the_thirteenth_check_s_items",
            "test_the_eleventh_check_s_items", "test_a_standard_library_patch_names_python_as_its_distribution",
        ],
        LIB: [  # numpy/scipy objects, pins computed live from the installed copy
            "test_c_function_identity", "test_numpy_dispatcher_keeps_implementation",
            "test_c_identity_reads_the_real_type_not_a_metaclass_property",
            "test_defaults_and_closure_values_are_pinned_by_content", "test_bound_builtins_and_odd_arrays_in_defaults",
            "test_numpy_values_are_pinned_only_when_their_bytes_are_the_whole_value",
            "test_pins_of_structured_values_numpy_gives_no_descr_for",
            "test_shadow_keeps_its_line_when_an_argument_is_a_class",
            "test_shadow_keeps_its_line_for_numpy_shapes_and_does_not_pickle_iterators",
            "test_the_ledger_and_the_events_never_hold_an_input_or_an_exception_message",
            "test_the_tenth_check_s_items", "test_every_shipped_patch_has_a_workload_that_falls_back",
        ],
        # the rest (default PIN) check or enable real patches: pdfminer-textboxes, scipy-olo,
        # numpy-strings-partition, and the two statistics patches (pinned to Python 3.13.15)
    }),
    "test_ledger.py": (IND, {}),
    "test_missing_libraries.py": (IND, {}),
    "test_readme_counts.py": (IND, {}),                      # the README's counts against the package's own data
    "test_shadow.py": (PIN, {}),
    "test_scan.py": (IND, {
        LIB: ["test_other_public_paths_to_the_same_object", "test_the_eleventh_check_s_faults",
              "test_the_twelfth_check_s_faults",             # ends with import sympy (line ~1027)
              "test_two_public_paths_to_one_object_are_one_name",
              "test_positions_and_defaults_match_the_installed_signatures"],
        PIN: ["test_fix_rebinds_lists_the_names_enable_rebinds"],   # switches every real patch on
    }),
    # patch files: certificates, check() and enable() are pinned; texts are independent; guards on library objects
    "test_patch_numpy_isclose_int64.py": (PIN, {
        IND: ["test_text_has_no_cost_figures"],
        LIB: ["test_guard_never_raises", "test_defaults_are_stocks"]}),
    "test_patch_numpy_polydiv_remainder.py": (PIN, {
        IND: ["test_text_has_no_cost_figures"],
        LIB: ["test_guard_never_raises", "test_guard_runs_no_code_of_the_caller"]}),
    "test_patch_numpy_strings_case.py": (PIN, {
        IND: ["test_text_carries_no_cost_figures_or_history", "test_limits_name_the_greek_growing_letters_exactly"],
        LIB: ["test_non_ascii_text_that_cannot_grow_is_not_rerun", "test_guard_never_raises",
              "test_guard_tests_types_by_identity"]}),
    "test_patch_numpy_strings_partition.py": (PIN, {
        LIB: ["test_guard_tests_types_by_identity"]}),
    "test_patch_pdfminer_textboxes.py": (PIN, {
        LIB: ["test_guard_domain"]}),
    "test_patch_py_statistics_correlation.py": (PIN, {
        IND: ["test_text_has_no_cost_figures_and_bench_covers_the_call_forms", "test_guard_never_raises",
              "test_docstring_has_no_false_sentences", "test_both_patches_found_by_core_patches"]}),
    "test_patch_scipy_barycentric_add_xi.py": (PIN, {
        IND: ["test_round4_text_rule", "test_round5_text"],
        LIB: ["test_guard_never_raises"]}),
    "test_patch_scipy_coo_setitem_duplicates.py": (PIN, {
        LIB: ["test_guard_never_raises", "test_fault_b_still_to_stock"]}),
    "test_patch_scipy_fcluster_monocrit.py": (PIN, {
        LIB: ["test_guard_error_returns_false", "test_replacement_calls_stock_once"]}),
    "test_patch_scipy_is_isomorphic.py": (PIN, {
        IND: ["test_text_has_no_cost_figures_or_stale_sentences"],
        LIB: ["test_guard_never_raises"]}),
    "test_patch_scipy_laplacian_function_form.py": (PIN, {
        IND: ["test_text_rule_no_cost_figures"],
        LIB: ["test_guard_never_raises", "test_guard_degree_check_matches_stock_sign",
              "test_in_guard_build_raises_no_float_flag", "test_shadow_equal_rule"]}),
    "test_patch_scipy_olo.py": (PIN, {}),
    "test_patch_sklearn_pca_offset.py": (PIN, {
        IND: ["test_text_after_hostile_check_1", "test_text_after_hostile_check_2"],
        LIB: ["test_opt_in_and_which_fits_pay_the_second_computation", "test_odd_inputs_guard_never_raises",
              "test_guard_error_returns_false"]}),
    "test_patch_sympy_partitions_bound.py": (PIN, {
        IND: ["test_fix1_guard_never_raises", "test_round4_text_rule_no_cost_figures",
              "test_round5_guard_tests_types_by_identity"]}),
    "test_patch_sympy_triangle_inradius.py": (PIN, {
        IND: ["test_both_patches_registered"],
        LIB: ["test_bench_workloads", "test_guard_shape_and_never_raises"]}),
}

# test id -> lowest Python (major, minor) whose parser reads every source the test hands the scanner
NEEDS_PYTHON = {
    "test_scan.TestScan.test_second_corpus": (3, 12),          # scan_cases2: type parameters, type statement
    "test_scan.TestScan.test_type_parameters_and_conversions_hide_or_change_the_call": (3, 12),
    "test_scan.TestScan.test_seventh_corpus": (3, 12),         # scan_cases7: 'type f = int', except*
    "test_scan.TestScan.test_eighth_corpus": (3, 12),          # scan_cases8: 'type T = ...', except*
    "test_scan.TestScan.test_ninth_corpus": (3, 12),           # scan_cases9: def f[T: ...], type X = ..., except*
    "test_scan.TestScan.test_fifth_corpus": (3, 11),           # scan_cases5/cases.json: except*
    "test_scan.TestScan.test_errors_leave_a_try_where_a_statement_can_raise": (3, 11),   # try_cases.json: except*
    "test_scan.TestScan.test_sixth_corpus": (3, 11),           # scan_cases6: except*
}

# test id -> sys.platform values on which the test is expected to fail by reading (not yet run there)
SUSPECT_OFF_WINDOWS = {
    # reads math.sqrt, which is built into the interpreter on Windows and a shared extension module in lib-dynload
    # on the usual Linux and macOS builds; the test now handles both and passes on Linux, never run on macOS
    "test_contract.TestHardenedCore.test_descriptor_and_c_targets": ("darwin",),
    # compare the written path with tempfile.mkdtemp()'s; on macOS /var is a link to /private/var and
    # os.getcwd() returns the resolved path
    "test_ledger.LedgerLocation.test_default_is_the_current_folder": ("darwin",),
    "test_ledger.LedgerLocation.test_command_writes_to_cwd_and_to_out": ("darwin",),
}

# tests that assert on wall-clock time (bound in seconds or as a ratio), informational
TIMED = {
    "test_audit.TestAudit.test_hanging_check_is_capped": "< 10 s for a check capped at 2 s",
    "test_scan.TestScan.test_loops_are_read_twice_and_handlers_start_where_the_body_can_fail": "< 20 s",
    "test_scan.TestScan.test_a_long_try_body_and_many_exits_stay_fast": "< 20 s and < 60 s",
    "test_scan.TestScan.test_many_branches_stay_fast_and_the_recursion_limit_is_put_back": "< 20 s",
    "test_scan.TestScan.test_many_findings_in_one_file_stay_fast": "< 20 s",
    "test_patch_numpy_strings_case.TestNumpyStringsCase.test_cost_on_non_ascii_text_below_1_6x": "ratio < 1.6",
    "test_patch_numpy_strings_case.TestNumpyStringsCase.test_cost_on_padded_non_ascii_below_1_4x": "ratio < 1.4",
}

GROUPS = (IND, LIB, PIN)


def _discover():
    """{test id: test case} for every test in tests/, as plain unittest discovery finds them."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    out = {}

    def walk(s):
        for t in s:
            if isinstance(t, unittest.TestSuite):
                walk(t)
            else:
                out[t.id()] = t
    suite = unittest.defaultTestLoader.discover(HERE, pattern="test*.py", top_level_dir=HERE)
    walk(suite)
    broken = [i for i in out if i.startswith("unittest.loader._FailedTest")]
    if broken:
        raise SystemExit("could not import: " + ", ".join(broken))
    return out


def group_of(test_id):
    mod, _cls, meth = test_id.split(".")
    default, named = TABLE[mod + ".py"]
    hits = [g for g, ms in named.items() if meth in ms]
    return hits[0] if len(hits) == 1 else (default if not hits else None)


def check(found):
    problems = []
    files = {i.split(".")[0] + ".py" for i in found}
    for f in sorted(files - set(TABLE)):
        problems.append(f"{f} has tests but no line in TABLE")
    for f in sorted(set(TABLE) - files):
        problems.append(f"TABLE names {f}, which has no tests")
    methods = {(i.split(".")[0] + ".py", i.split(".")[2]) for i in found}
    for f, (default, named) in TABLE.items():
        if default not in GROUPS:
            problems.append(f"{f}: unknown default group {default!r}")
        seen = set()
        for g, ms in named.items():
            if g not in GROUPS:
                problems.append(f"{f}: unknown group {g!r}")
            for m in ms:
                if (f, m) not in methods:
                    problems.append(f"{f}: {m} is named but does not exist")
                if m in seen:
                    problems.append(f"{f}: {m} is named in two groups")
                seen.add(m)
    for extra in (NEEDS_PYTHON, SUSPECT_OFF_WINDOWS, TIMED):
        for i in extra:
            if i not in found:
                problems.append(f"{i} is named but does not exist")
    counts = {g: 0 for g in GROUPS}
    for i in found:
        g = group_of(i)
        if g is None:
            problems.append(f"{i} is in no group or in two")
        else:
            counts[g] += 1
    print(f"{len(found)} tests: " + ", ".join(f"{g} {n}" for g, n in counts.items()))
    print(f"needs a newer Python for some: {len(NEEDS_PYTHON)}; suspect off Windows: {len(SUSPECT_OFF_WINDOWS)}; "
          f"timed: {len(TIMED)}")
    for p in problems:
        print("PROBLEM: " + p)
    return 1 if problems else 0


def select(found, groups):
    """(ids to run, {id: why it is left out here})"""
    want, left = [], {}
    for i in sorted(found):
        g = group_of(i)
        suspect = sys.platform in SUSPECT_OFF_WINDOWS.get(i, ())
        if not ("all" in groups or g in groups or ("suspect" in groups and suspect)):
            continue
        need = NEEDS_PYTHON.get(i)
        if need and sys.version_info[:2] < need:
            left[i] = f"needs Python {need[0]}.{need[1]} to parse its corpus"
            continue
        if suspect and "suspect" not in groups and "all" not in groups:
            left[i] = f"suspected to assume Windows (run it with the group 'suspect' on {sys.platform})"
            continue
        want.append(i)
    return want, left


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    found = _discover()
    if argv[0] == "check":
        return check(found)
    if argv[0] == "list":
        want, left = select(found, argv[1:])
        print("\n".join(want))
        return 0
    bad = [g for g in argv if g not in GROUPS + ("all", "suspect")]
    if bad:
        print(f"unknown group {bad[0]!r}; groups: {', '.join(GROUPS + ('all', 'suspect'))}")
        return 2
    want, left = select(found, argv)
    print(f"running {len(want)} tests ({' + '.join(argv)}) on Python {sys.version.split()[0]}, {sys.platform}")
    for i, why in sorted(left.items()):
        print(f"not run here: {i}: {why}")
    if not want:
        return 0
    timed = [i for i in want if i in TIMED]
    if timed:
        print(f"{len(timed)} of these assert on wall-clock time: " + ", ".join(t.split(".")[-1] for t in timed))
    suite = unittest.TestSuite(found[i] for i in want)
    r = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if r.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
