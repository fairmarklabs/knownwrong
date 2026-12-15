# knownwrong

knownwrong checks whether the scientific Python libraries installed on your machine still give known wrong answers, and whether your own code calls the functions that give them. It covers numpy, scipy, scikit-learn, sympy, shapely and parts of the Python standard library, and each check computes the right answer exactly (fractions, mpmath, brute force) next to the library's answer. Fixes reach installed versions slowly, so it also carries 18 replacements you can switch on, each behind a guard and each with a proof that re-runs before it is accepted. A replacement loads only on the Python build and the exact library versions it was proven on (today one set) and refuses anywhere else; the audit and the scan do not depend on that.

**110 checks. Each one reproduces one known wrong answer, wrong error or hang in one function.** 51 of them link to a report already filed with the library (29 open, 16 closed with the fix not yet in the installed release, 6 marked unclear). The other 59 carry no link.

## Try it

The package is not on PyPI. From a clone of this repository, install it into the environment whose libraries you want checked (it has no dependencies of its own):

    pip install .
    knownwrong audit                     # which of the 110 faults are present in your installed versions
    knownwrong scan path/to/your/code    # which lines of your code call a function that has one

The audit runs each check in its own child process with a time cap (and a memory cap when `psutil` is installed), so a check that hangs cannot hang the audit. The scan reads your `.py` files as text. It does not import or run them.

## What the output looks like

Audit (trimmed; numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, sympy 1.14.0, shapely 2.1.2, Python 3.13.15):

    status         check                                       library answer                    right answer
    PRESENT        k_44_savgol_even_window                     max error 1                       max error 0 (the line itself)
    PRESENT        k_56_barnard_wald_ties                      0.3125                            0.5
    PRESENT        r2_10_statistics_correlation_overflow       0.0                               1.0
    PRESENT        r2_25_isclose_int64                         true                              false
    PRESENT        r2_48_coo_count_nonzero_axis                [12, 12]                          [[3, 3, 3, 3], [3, 3, 3, 3]]
    ...
    110 checks in 50.44 s (measured now, 3 workers): PRESENT 110

Scan with `--audit` (trimmed):

    examples\smooth.py
      line 13: savgol_filter(x, 10, 1)
          known wrong answer [k_44_savgol_even_window]: savgol_filter(2*x-1, 10, 1) is off by 1.0 (half a sample times the slope) at interior points; a degree-1 fit to a straight line must return the line.
          the fault needs: an even window_length such as 10
          reported to the library (open): https://github.com/scipy/scipy/issues/24512
          in the versions installed here: PRESENT
          no replacement in this package yet
      line 15: savgol_filter(x, window, 1)   (maybe: the scanner cannot see the value of 'window_length')
          ...

A line marked "call" names the function for certain. A line marked "maybe" reaches it, but the text does not show something the fault depends on, such as the value of an argument. Neither means your result is wrong: the scanner cannot see your data.

## What it is not

- Not a judgment on these libraries. Each check is one fault in one function, on one kind of input. Many are already reported upstream, and some are already fixed there; the tool exists for the time between a report or a fix and the version you have installed.
- Not a proof that your code is safe. The scanner misses calls it cannot follow (values passed across files, through attributes or containers). A clean report proves nothing.
- Not a patch to the libraries' files. A replacement works in memory, in your own process, only after you switch it on. Outside its guard every call goes to the stock function.
- Not widely tested yet. Every fault was reproduced on one Windows PC with one set of versions. In two Linux containers the audit said PRESENT for every check it could run there: 97 on Python 3.12.15 with numpy 2.5.2 and scipy 1.18.1 (the other 13 need scikit-learn, which was not installed there), and 64 on Python 3.11.17 with numpy 2.4.6 and scipy 1.17.1 (the other 46 need scikit-learn, sympy or mpmath, which were not installed there). Nothing was run on macOS. On other versions a check may say ABSENT.

Authors: The knownwrong authors. License: Apache-2.0 (see LICENSE).

## The four jobs

**SCAN** - read your own source files and list the lines that call a library function with a known fault.
Nothing of your program is run or imported. Each finding is a "call" (the line calls the function) or a "maybe"
(the text does not settle it), says what data the fault needs, and names the fix when this package has one.

    knownwrong scan path/to/your/code
    knownwrong scan path/to/your/code --audit    # also: is each fault present in your installed versions?
    knownwrong scan path/to/your/code --json     # the same as data

**AUDIT** - run small exact checks against *your* installed versions and see which known wrong-answer faults are
present. Each check computes the right answer on the spot (fractions, mpmath, brute force) in its own child
process with a time cap (and a memory cap when `psutil` is installed), so a hanging check cannot hang the audit.

    knownwrong audit
    # or in Python:
    from knownwrong.audit import audit
    table = audit()          # prints the table, returns it as data

**ENABLE** - swap in a proven replacement for a specific function, in memory, in your own process only.

    import knownwrong
    with knownwrong.enabled("scipy-olo"):
        Z = scipy.cluster.hierarchy.linkage(y, "average", optimal_ordering=True)   # optimal leaf order

    knownwrong.enable("pdfminer-textboxes")     # opt-in; see below
    knownwrong.disable()                        # puts back the exact original objects

**SHADOW** - run stock and replacement side by side on your real calls and log what happened. You always get the
stock answer back.

    from knownwrong.shadow import shadow
    with shadow(["scipy-olo"], "my_ledger.jsonl"):
        run_my_pipeline()

Each call that stock completes adds one JSON line: stock's time and, when the guard let the replacement run, its
time and whether the answers agree (otherwise the guard's reason); on a difference also the input shapes and a
SHA-256 of the inputs, never the inputs. (When stock raises, you get its error and no line.)

## Trust rules

1. A patch is installed only when the target is the object it claims to be and its code is the code the patch was
   proven against. The core checks this itself for every patch: the function must be defined by the library's own
   module file, a wrapped or disguised function is refused, and the SHA-256 of both its source text and its
   compiled code object (constants, defaults and closure included) must match. For a compiled function the bytes
   of the extension file are hashed, and the function must be the one the extension compiled under that name.
   Anything the core cannot identify is refused with a plain message.
2. Each patch's certificate re-runs its proof on your machine (under 30 s); `enable()` refuses it if it fails.
3. Each call first asks a guard; outside the proven domain the stock function runs untouched. A call with the
   wrong arguments goes straight to stock, which raises its own error. If the guard fails, stock runs. If the
   replacement fails, stock runs on the same call and the failure is counted (`knownwrong.core.stats()`); it is
   also recorded in `knownwrong.core.events()`, unless stock fails in the same way.
4. `disable()` and the context managers restore the exact original objects. A nested `enabled()` block or a
   refused `enable()` never switches off a patch that some other call switched on.
5. Nothing in the libraries' own files is changed, nor in this package's own folder (`ledger` writes
   `ledger.json` in the current folder, or the file named with `--out`).
   Nothing is sent anywhere.

What rule 1 does not cover: it identifies the function being replaced, not everything that function calls. Code
in the same process that swaps a helper module is not detected. The rule protects against wrappers left by other
tools and against a changed library version; it is not a sandbox.

Patch kinds: **SAME ANSWER, FASTER** (identical to stock on a stated domain) and **WRONG ANSWER FIXED** (stock
shown wrong by an exact oracle, the replacement shown right).

## Commands

    knownwrong scan PATH...     # the lines of your code that call a function with a known fault
    knownwrong audit            # the audit table
    knownwrong enable --check   # would each patch be accepted here? (hashes + certificate)
    knownwrong bench            # times each patch against stock, measured now
    knownwrong ledger           # prints the ledger and writes ledger.json in the current folder (--out FILE)

`python -m knownwrong <command>` does the same. The tests are in the repository, not in the installed
package: `python -I -m unittest discover -s tests` from the repository folder.

## What this version covers

Eighteen replacements. The exact claim and limits of each are in the ledger (`knownwrong ledger`);
what each costs on your machine is measured by `knownwrong bench [patch id]`.

WRONG ANSWER FIXED (stock shown wrong by an exact oracle, the replacement shown right; outside its guard every call
goes to stock unchanged):

- `scipy-olo`: `scipy.cluster.hierarchy.optimal_leaf_ordering` returns orders that are not optimal (scipy issue
  11227); the replacement is an exact dynamic programme.
- `scipy-is-isomorphic`: `scipy.cluster.hierarchy.is_isomorphic` says True for two flat clusterings that are not
  the same partition, for example `[0,1,2,3]` against `[0,1,0,1]`.
- `scipy-fcluster-monocrit`: `fcluster(criterion='maxclust_monocrit')` can return 1 cluster where 3 are right.
  A `monocrit` of the wrong length is a second fault of that function (check
  `r3_01_fcluster_monocrit_length`: scipy reads past the end of the array); this replacement does not cover it.
- `scipy-coo-setitem-duplicates`: `coo_array` assignment through an index that names a position twice keeps the
  first value; numpy and csr, csc, lil and dok keep the last. The same fix covers a second fault of that
  assignment: on 4 or more axes, with a slice first, one index list and a whole number not next to it, scipy
  stores positions outside the array, writes wrong positions or raises; the fix gives numpy's result.
- `scipy-laplacian-function-form`: `scipy.sparse.csgraph.laplacian(form='function')` applied to a 1-D vector
  returns an (n, n) array, and `form='lo'` raises on `L @ x` for the same vector.
- `scipy-barycentric-add-xi`: `BarycentricInterpolator.add_xi` leaves wrong weights, so a wrong interpolant, for
  example after building from an even number of points.
- `numpy-strings-partition`, `numpy-strings-rpartition`: `numpy.strings.partition` / `rpartition` (and
  `numpy.char.*`) cut the separator to the width of the array's items, so `partition(['b'], 'bc')` reports a
  separator that is not there.
- `numpy-strings-case`: `numpy.strings.upper`, `lower`, `capitalize`, `swapcase` and `title` cut the result to the
  input width when a case mapping lengthens a string (`upper(['ß'])` gives `['S']`).
- `numpy-isclose-int64`: `numpy.isclose`, `allclose` and `numpy.testing.assert_allclose` compare 64-bit whole
  numbers after rounding them to float64, so two different numbers above 2**53 count as equal
  (`isclose(int64(2**62 + 1), int64(2**62), rtol=0, atol=0)` is True); the replacement compares them exactly.
- `numpy-polydiv-remainder`: `numpy.polydiv` drops true leading terms of the remainder that are 1e-8 or smaller
  (`polydiv([1e-9, 5e-9], [1, 0, 0])` returns the remainder `[5e-9]`); the replacement returns the remainder at
  its exact length. Division of `poly1d` objects is not covered.
- `sklearn-pca-offset` (opt-in): `sklearn.decomposition.PCA` with the `covariance_eigh` solver, which
  `svd_solver='auto'`
  picks for tall data, loses components when the data's mean is far from zero compared with its spread
  (explained variances `[6.16, 0]` where `[8.74, 0.94]` is right); the replacement gives what
  `svd_solver='full'` gives. float64 data only. Opt-in because of its cost: on large data every fit that
  reaches that solver is checked with a second, full computation (10 to 17 times the stock fit on 200,000 x 20
  and 50,000 x 50 arrays on the PC it was built on; `knownwrong bench sklearn-pca-offset` measures it
  on yours).
- `py-statistics-correlation`, `py-statistics-linear-regression`: `statistics.correlation` and
  `statistics.linear_regression` return 0.0, nan, a wrong value or a spurious error when sums of squares overflow
  or underflow.
- `sympy-triangle-inradius`, `sympy-triangle-exradii` (opt-in): `Triangle.inradius`, `incircle` and `exradii` are
  negative for clockwise vertices.
- `sympy-partitions-bound` (opt-in): `partitions(n, m, k)` yields one empty partition where none exists.

SAME ANSWER, FASTER:

- `pdfminer-textboxes` (opt-in): `LTLayoutContainer.group_textboxes` without the heap of all box pairs. "Same"
  means the same tree as stock **when exact ties are broken by sequence number** (pdfminer.six pull request 1309);
  stock itself breaks ties by memory address, so it can disagree with itself. That is why this patch is opt-in.

The audit: 110 checks for scipy, numpy, scikit-learn, sympy, shapely and the Python standard library.

The scanner: 150 rules for 109 of those faults (the function itself, its other public
names, and the relatives found so far that run the same faulty code), and for the functions the fixes replace.
1 audited fault has no rule on purpose; `knownwrong/scan_rules.py` gives the reason.

A way to use the four together: scan your code, audit your installed versions, run the fixes that match in shadow
mode on your real calls, read the ledger, then enable the ones that made a difference.

How a fix gets in: one agent builds it, another attacks it, and this repeats until
an attack finds no wrong answer inside the guard, no difference from stock on plain inputs where stock is right
(value, type, error, warnings), and no false sentence in the fix's own text. What an attack finds only with
objects built to interfere (classes with their own `__hash__`, `__eq__` or `__array__`, subclasses of int or
str) does not block a fix; it is listed in the fix's limits. The sentence the last attack confirmed is stored
with each patch (`verify_quote`) and printed in the ledger.

Comments, test names and the ledger's source fields name records of that work (`VERIFY5.md`, `known_findings.json #12`, "the seventh hostile check"). Those records are not part of this repository.

## What it does not do

- A replacement is accepted only where it was proven: on the Python build and the exact library version its
  pins name (today one set: CPython 3.13.15 with numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1,
  sympy 1.14.0 and pdfminer.six 20260107). Anywhere else `enable()` refuses it with a plain message;
  `enable --check` shows what is accepted on your machine. The audit and the scanner do not use these pins.
- A name imported before `enable()` (`from x import f`) keeps the stock function when the fix replaces that
  function itself: `numpy.isclose`, `numpy.polydiv`, `numpy.strings.partition` and `rpartition`, scipy's
  `fcluster`, `is_isomorphic`, `optimal_leaf_ordering` and `csgraph.laplacian`, `statistics.correlation` and
  `linear_regression`, sympy's `partitions`. The other fixes replace something the library looks up when it is
  called, so a name imported earlier is the same object a later lookup gets. The scanner prints the advice to
  switch a fix on first only for the names in the first group (`FIX_REBINDS` in `knownwrong/scan_rules.py`;
  a test checks that list against what `enable()` does).
- A warning that a library points at its caller is reported against the line that called the library function:
  a line of `knownwrong/core.py` when an enabled patch hands the call to stock (of `knownwrong/shadow.py` in
  shadow mode), and the patch's own line when its replacement calls the stock function. Its class and text are
  unchanged. Under Python's default filter, which shows most warnings once per place, calls from several of
  your lines then show it once; a DeprecationWarning, which that filter shows only for code run as
  `__main__`, is then not shown at all.
- The scanner reads text. It does not follow a value across files, through function arguments, attributes or
  containers, and it lists a library function that calls a faulty one inside only where a rule names it. Its own
  docstring (`knownwrong/scan.py`) says exactly what it sees and what it cannot.
- Every fault was reproduced on one Windows PC with one set of versions (Python 3.13.15, numpy 2.5.3, scipy 1.18.1,
  scikit-learn 1.9.1, sympy 1.14.0). The audit was also run in two Linux containers and said PRESENT for every
  check it could run there: 97 on Python 3.12.15 with numpy 2.5.2 and scipy 1.18.1 (the other 13 need scikit-learn,
  which was not installed there), and 64 on Python 3.11.17 with numpy 2.4.6 and scipy 1.17.1 (the other 46 need
  scikit-learn, sympy or mpmath, which were not installed there). The tests that need no particular library (the
  group `independent` of `tests/ci_select.py`) pass in both containers. No replacement loads in either: each is
  tied to the build it was proven on. Nothing was run on macOS. On other versions a check may say ABSENT.
