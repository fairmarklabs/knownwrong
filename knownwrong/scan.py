"""SCAN: read a program's source text and list the lines that call a function with a known fault.

    knownwrong scan path/to/your/code [--audit] [--json]
    from knownwrong.scan import scan
    result = scan(["path/to/your/code"])        # prints a report, returns it as data

For every line it finds, the report says which audited fault the function has, whether a proven replacement for it
is in this package, and (with audit=True) whether the fault is present in the versions installed here.

WHAT A FINDING MEANS. The function on that line has a known fault on SOME inputs: a wrong answer, an error on valid
input, or a call that does not return. An exact check in knownwrong/checks/ shows one such input (for a
relative of the audited function that shows the same fault, the check runs the audited one and the report says
"this is not the audited function itself"; for the few
rules named "patch:..." the proof is the replacement's own certificate; a "faster replacement" finding is not a
fault at all). The scanner reads text only: it cannot see your data, so it cannot say that your result is wrong.
A finding is a lead, not a proof. To find out, run the code in shadow mode (knownwrong.shadow), which compares
the stock function with the replacement on your real calls.

HOW IT READS A FILE. For every name it keeps the SET of things the name may stand for at that point: a library
function, an object built from a known class, or something else. Imports, plain assignments of a library name
(u = html.unescape), parameters, loop and comprehension variables, local defs and classes, type parameters, del,
global and nonlocal all change that set (a walrus inside a comprehension adds to it: the comprehension may not
run), inside Python's scopes (a name bound anywhere in a function is local to
the whole function; names of a class body are not seen by its methods). Where the file branches (if/else,
try/except, loops, match) each arm is read on its own and the sets are joined after it. An arm that ends in
return or raise does not reach the code after the statement (for "with" blocks see ERRORS below). Code that
nothing reaches (the rest of a block after a return, raise, break or continue, the code after a loop that never
ends) is not read at all: a call there is not reported.

ERRORS. A try body can stop at any statement that can raise, at any depth (inside an if, a loop, another try, a
class body). An except arm starts from the states the body can be in at those statements. A statement that binds
in steps (several imports or targets in one statement, a star-import, a tuple target of a for or with, a walrus,
a match capture before its guard, a class body) also counts in the state after it. Taken NOT to raise: pass,
break, continue, global, nonlocal, a type alias, a constant on its own line (a docstring, a number), a plain name
set to a constant or to a name that is bound or built in (f = len; also with an annotation that is such a
value), a return of such a value, an if whose test is a constant, and a def without decorators, defaults and
annotations; everything else can, reading an attribute included (f = html.unescape: the attribute may be missing
in the installed version). In a class body every statement but pass can raise (the namespace of the class
decides what a binding does: enum.Enum refuses a second one). If no statement of the body can raise by this rule, its except arms are not reached
and not read. An error is taken to pass an inner try on its way out unless that try
has a bare "except:" or "except BaseException"; the scanner does not match exception classes. With "except*" a
later clause is read as if any earlier clause may have run before it. A finally part is read from every state
that reaches it: the end of the body and of each except arm, every state an error can leave them with, and every
break, continue and return inside. What goes on through it (the error, the break, the continue, the return)
keeps its own state, with the names the finally part binds set to what that reading gave them; a finally part
that itself ends in return, break, continue or raise on every path lets none of them go on. The name of
"except E as name" is unbound again when its arm is left, by its end or by a break, continue or return.
A with block: after "with contextlib.suppress(...)", "with pytest.raises(...)" and "with self.assertRaises(...)"
(told by the name alone; from that item of the with statement on) the code goes on from the end of the block or
from any statement in it that can raise. Every other with block is taken to let errors through: the code after
it starts from the end of the block, or, when the block cannot run to its end (it ends in return, break,
continue or raise), from the states at its statements that can raise; a block that neither runs to its end nor
can raise leaves the code after it unreached. Not followed: a call that re-binds the caller's names, a local name read before it is set (it is taken
as bound), and errors that can arrive at any moment (KeyboardInterrupt, MemoryError, a signal handler).

LOOPS. A loop body is read until the state at its top stops changing, so a later pass sees what an earlier one
bound (after four readings without rest, the names the body binds are treated as uncertain). A while loop's test
is read at the top of every pass and once more on the way out. A break carries its bindings to the code after
the loop, through any "finally" on the way. Loops nested more than four deep (the loops around an enclosing def
count) are read once, with every name their body binds treated as uncertain.

A finding is "call" when, by this reading, the name can only be the library function there, and "maybe" when it
is one of several things it may be. The reading is careful, not a proof. Where a program binds ONE name to
different things in the middle of a try, with, match or loop statement (f = len ... f = html.unescape), a turn of
Python's control flow that the rules above do not name can leave "call" where "maybe" would be right, or the
other way round. A program that binds each name once on every path (an import, an import with a fallback in
"except", one binding per arm of an "if") is not touched by this. Either way a finding is a lead, not a verdict.

NAMES. A rule names the function by its public paths: the documented one and the other public paths to the same
object that the installed libraries offer (older module paths such as scipy.ndimage.filters, see scan_rules.py).
A path that starts with an underscore module (scipy.signal._signaltools.lfilter) is not followed, unless a rule
lists that very path (sklearn.metrics._regression.r2_score and explained_variance_score are the two that do).

WHAT IT DOES NOT LIST. A library function that calls a faulty one somewhere inside (sklearn's Isomap runs
KernelPCA) is listed only where a rule names it. The rules name the audited function, its other public names, and
the relatives found so far, not every caller: scan the library's own folder to see its internal calls. An object
returned by a function of another name (sympy.Polygon with three points gives a Triangle) is followed only for
the functions scan_rules.FACTORIES lists.

WHAT IT CANNOT SEE. Values across files, through function arguments, attributes (self.model = KMeans()),
containers, star-imports, frozen distributions (rv = stats.geom(p); rv.isf(q)), a format string held in a variable,
and methods of objects it did not see being built (shapely geometry methods, for example). A library function
given to another function as a value is seen only in a few common forms: as the function argument of map,
filter, functools.partial, reduce, accumulate, lru_cache and cache, numpy.vectorize, .apply/.applymap/.agg/.pipe,
submit, apply_async and run_in_executor, as the keywords func=, float_format=, formatter=, callback= and target=,
and as key= of sorted, sort, min, max, nlargest, nsmallest and groupby; it is reported as "maybe", because the
scanner cannot see how it is then called (and a call named like one of these on another kind of object is
reported too). Where the form shows the arguments the function will get (builtin map, filter, reduce and
accumulate; key=; submit; run_in_executor; functools.partial, which may get more later), a fault that needs
other arguments is ruled out as it would be for a call written out. At module level the
file is read top to bottom: a function defined above a later re-binding of a module name is judged by the binding
in force where the function is written. A name re-bound through "global" or "nonlocal" inside a function is
treated as possibly re-bound from there on. Which arm runs is never worked out from the test (if HAS_NUMPY:, if
np is None: raise): both arms count. So the scanner misses calls; a clean report is not a proof of no exposure.
One audited fault is never reported (see scan_rules.SKIP).

"MAYBE". A finding marked "maybe" means the function is reached but something the fault depends on cannot be read
from the text: an argument that is not a literal, the value of an operand or an index, what a variable holds, how
a handed-on function is called, or which of several bindings is in force (a name bound one way in "try" and
another way in "except", in two arms of an "if", or possibly re-bound by a later star-import). Two bindings to
the SAME library object by two of its public paths (from shapely import Polygon, with from shapely.geometry
import Polygon as the fallback) are one binding: the finding stays "call". An item assignment or item read
(A[key] = x, A[key]) is judged by its key as far as the key is written out; the value assigned is not looked at:
the "needs" text says what the fault needs of it.

A REPLACEMENT NAMED IN THE REPORT takes effect only for calls that look the function up when they run. A name
bound by "from x import f" before the replacement is switched on keeps the old function: switch replacements on
before the modules that use them are imported.

TIME. Reading a file takes time in proportion to its size, with exceptions that only very unusual files meet:
each loop, each break and continue in it, and each match statement costs time in proportion to the number of names
its scope holds, and so does each try statement with a finally part; a loop body may be read up to five times per
level of nesting (four levels at most), a finally part twice per level (two levels at most). A file with
thousands of loops in one scope of thousands of names can take tens of seconds. No figure is given here: time it
on your own machine. Memory: at most a few dozen copies of a scope's name table per loop or try that is open.

In a folder, only files whose name ends in .py are read (not .pyw, .pyi or notebooks); a file you name yourself
is read whatever its name. Folders named site-packages, build,
dist, venv, .venv, .tox, node_modules, .git and __pycache__ below the paths you give are not scanned (pass such a
folder itself to scan it); the report says how many were left out.
Standard library only; no library is imported and no code of the scanned program is run.
"""
from __future__ import annotations

import ast
import builtins
import io
import json
import os
import re
import string
import sys
import threading
import tokenize

from . import scan_rules

_BUILTIN_CALLS = {"format": "builtins.format", "open": "builtins.open"}
_BINOPS = {ast.MatMult: "@", ast.Mult: "*", ast.Pow: "**", ast.Div: "/", ast.FloorDiv: "//", ast.Add: "+", ast.Sub: "-"}
_EXCLUDED = {"__pycache__", ".git", ".venv", "venv", "node_modules", "site-packages", ".tox", "build", "dist"}
_NUMBER_PERCENT = re.compile(r"^(?:.?[<>=^])?[+\- ]?z?#?0?\d*[_,]?(?:\.\d+)?%$")
_NESTED_FIELD = re.compile(r"\{[^{}]*\}")
_MISSING = object()
_ABSENT = object()
_RETURNS_SELF = ("fit", "partial_fit", "set_params")          # scikit-learn: Model(...).fit(X) is the model
_SAME_CLASS = ("T", "copy", "transpose")                      # scipy.sparse: A.T and A.copy() keep the class
_CONDITIONS = ("when", "when_not", "greater", "less", "at_least", "even", "present", "absent", "whole_number",
               "not_containing")
# callee name -> position of the argument that is the function
_HIGHER_ORDER = {"map": 0, "filter": 0, "partial": 0, "reduce": 0, "apply": 0, "applymap": 0, "agg": 0, "aggregate": 0,
                 "starmap": 0, "imap": 0, "imap_unordered": 0, "submit": 0, "pipe": 0, "lru_cache": 0, "cache": 0,
                 "vectorize": 0, "apply_async": 0, "run_in_executor": 1, "accumulate": 1}
_CALLBACK_KEYWORDS = {"func", "float_format", "formatter", "callback", "target"}
_KEY_TAKERS = {"sorted", "sort", "min", "max", "nlargest", "nsmallest", "groupby"}     # key= is a function there
_ENDS = (ast.Return, ast.Raise, ast.Continue, ast.Break)
_ANY = ast.Name(id="_", ctx=ast.Load())  # stands for an argument whose value the text does not show
_BUILTIN_NAMES = frozenset(dir(builtins))
_SWALLOWERS = {"suppress", "raises", "assertRaises", "assertRaisesRegex"}   # with blocks that end an error inside them
_COMPOUND = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match) \
    + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())
_OTHER = ("other", None)                 # bound to something the scanner does not follow
_FREE = ("free", None)                   # not bound in the file: a builtin, or an undefined name
_OTHERSET = frozenset({_OTHER})
_FREESET = frozenset({_FREE})
_GONESET = frozenset({_OTHER, _FREE})    # after del: nothing the scanner follows, and reading it can raise
_WEAK = "the name may be bound to something else on another path through the file"
_HANDED = "the function is handed on here; the scanner cannot see how it is called"
_LIMIT_LOCK = threading.Lock()
_LIMIT_USERS = [0, 0]                    # [scans running now, the recursion limit to put back]


def _index():
    calls, methods, attrs, ops, syntax = {}, {}, {}, {}, {}
    for rid, r in scan_rules.RULES.items():
        for c in r.get("calls", ()):
            calls.setdefault(c, []).append(rid)
        for cm in r.get("methods", ()):
            methods.setdefault(tuple(cm), []).append(rid)
        for ca in r.get("attributes", ()):
            attrs.setdefault(tuple(ca), []).append(rid)
        for co in r.get("ops", ()):
            ops.setdefault(tuple(co), []).append(rid)
        if r.get("syntax"):
            syntax.setdefault(r["syntax"], []).append(rid)
    classes = {c for (c, _) in list(methods) + list(attrs) + list(ops)}
    names = sorted({n for r in scan_rules.RULES.values()
                    for n in tuple(r.get("needs_name", ())) + tuple(r.get("unfixed_if_names", ()))})
    return calls, methods, attrs, ops, syntax, classes, names


_CALLS, _METHODS, _ATTRS, _OPS, _SYNTAX, _CLASSES, _NEED_NAMES = _index()


# ----------------------------------------------------------------------------------------------- arguments
def _literal(node):
    """("literal", value) for a constant (also -1, +1, -1j, True); ("display", None) for a list, tuple, set or dict written
    out (it is something, and not None; what it holds is not followed); else ("dynamic", None)."""
    if isinstance(node, ast.Constant):
        return "literal", node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
        return "display", None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) \
            and isinstance(node.operand, ast.Constant) \
            and isinstance(node.operand.value, (int, float, complex)) and not isinstance(node.operand.value, bool):
        return "literal", -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    return "dynamic", None


def _key_fits(rule: dict, key) -> bool:
    """False when the index key WRITTEN OUT here cannot meet what the rule's fault needs of a key: fewer entries
    than "key_min" (A[:, [0, 1], :, 0] has four; A[0], A[1:3] and A[[0, 1]] have one), or, for a rule with
    "key_none", entries that are all shown not to be None. A key the text does not show (a name, a call, a starred
    part) always fits."""
    if isinstance(key, ast.Tuple):
        if any(isinstance(e, ast.Starred) for e in key.elts):
            return True
        entries = key.elts
    elif isinstance(key, (ast.Constant, ast.Slice, ast.List)) or (
            isinstance(key, ast.UnaryOp) and isinstance(key.operand, ast.Constant)):
        entries = [key]
    else:
        return True
    if len(entries) < rule.get("key_min", 0):
        return False
    if rule.get("key_none") and all(_shown_not_none(e) for e in entries):
        return False
    if rule.get("key_list") and all(_shown_not_list(e) for e in entries):
        return False
    return True


def _shown_not_list(entry) -> bool:
    """An entry of a key that the text shows not to be an index list or array: a constant (a number, None, ...),
    a slice, a signed number. A name, an attribute, a call or a list may be one."""
    return isinstance(entry, (ast.Constant, ast.Slice)) or (
        isinstance(entry, ast.UnaryOp) and isinstance(entry.operand, ast.Constant))


def _shown_not_none(entry) -> bool:
    """An entry of a key that the text shows not to be None: a constant other than None, a slice, a list. A name,
    an attribute (np.newaxis) or a call may be None."""
    if isinstance(entry, ast.Constant):
        return entry.value is not None
    return isinstance(entry, (ast.Slice, ast.List, ast.Tuple, ast.Set, ast.Dict)) or (
        isinstance(entry, ast.UnaryOp) and isinstance(entry.operand, ast.Constant))


def _scalar_literal(node) -> bool:
    """A number written out: 2, 2.5, 1j, True, and the same with a sign in front."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex))


def _per_name(value, name):
    """A rule value that may be given per call name: {call name: value, "*": value}."""
    if isinstance(value, dict):
        return value.get(name, value.get("*", _MISSING))
    return value


def _argument(call: ast.Call, kw: str, pos, kwonly: bool = False):
    """How the call passes `kw`: ("literal", v), ("display", None), ("dynamic", None), ("possible", None) or
    ("absent", None). "display" = a list, tuple, set or dict written out; "possible" = not visible, but the call has
    *args or **kwargs it could be in (a keyword-only parameter, kwonly=True, can only be in **kwargs)."""
    for k in call.keywords:
        if k.arg == kw:
            return _literal(k.value)
    star = next((i for i, a in enumerate(call.args) if isinstance(a, ast.Starred)), None)
    if isinstance(pos, int) and len(call.args) > pos and (star is None or pos < star):
        return _literal(call.args[pos])  # written out, before any *args
    if any(k.arg is None for k in call.keywords) or (star is not None and not kwonly):
        return "possible", None
    return "absent", None


def _same(val, wanted) -> bool:
    if isinstance(wanted, bool):            # a flag: the library tests its truth (lower=0, 0.0, False, None)
        return (val is None or isinstance(val, (int, float))) and bool(val) == wanted
    if isinstance(val, bool):               # True is the integer 1 (iterations=True); it is not 1.0 and not "1"
        return type(wanted) is int and int(val) == wanted
    return type(val) is type(wanted) and val == wanted      # 1.0 is not 1: an integer option often refuses a float


def _number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _codec(v):
    return v.lower().replace("-", "").replace("_", "") if isinstance(v, str) else v


def _conditions(rule: dict):
    return [(k, kw) for k in _CONDITIONS for kw in (rule.get(k) or ())]


def _match(rule: dict, call, name: str):
    """None (the call cannot meet the fault), or ("call" | "maybe", reason)."""
    conds = _conditions(rule)
    count_hidden = False
    if rule.get("nargs") is not None and call is not None:       # the fault needs exactly this many arguments
        if any(isinstance(a, ast.Starred) for a in call.args):
            count_hidden = True
        elif len(call.args) != rule["nargs"]:
            return None
    if not conds:
        return ("maybe", "the scanner cannot see how many arguments are passed") if count_hidden else ("call", "")
    if call is None:
        return "maybe", "the scanner cannot see the arguments here"
    unseen = ["the number of arguments"] if count_hidden else []
    for what, kw in conds:
        pos = _per_name(rule.get("pos", {}).get(kw), name)
        how, val = _argument(call, kw, None if pos is _MISSING else pos, name in rule.get("kwonly", {}).get(kw, ()))
        if what == "present":
            if how == "absent" or (how == "literal" and val is None):
                return None
            if how not in ("literal", "display"):    # a variable or *args: the text does not show a None
                unseen.append(kw)
            continue
        if what == "absent":
            if how == "display" or (how == "literal" and val is not None):
                return None                 # it is passed: this rule is for calls that leave it out
            if how in ("dynamic", "possible"):
                unseen.append(kw)           # a variable may be None, *args may hold it
            continue
        if what == "whole_number":
            if how == "literal" and type(val) is int:
                continue                    # a whole number written out (True is a bool, not an int, here)
            if how in ("dynamic", "possible"):
                unseen.append(kw)           # a variable: a whole number or not, the text does not say
                continue
            return None                     # left out, or 2.5, 1j, True, a string or a list: not a whole number
        if kw in rule.get("unknown_if_absent", ()) and (how == "absent" or (how == "literal" and val is None)):
            unseen.append(kw)               # left out: the library takes the value from the data
            continue
        if how == "absent":
            d = _per_name(rule.get("default", {}).get(kw, _MISSING), name)
            if d is _MISSING:
                if what in ("when", "greater", "less", "at_least", "even"):
                    return None             # the fault needs a value and none is passed
                continue                    # when_not / not_containing: nothing passed, nothing excluded
            how, val = "literal", d
        if how != "literal":
            unseen.append(kw)
            continue
        if rule.get("norm", {}).get(kw) == "codec":
            val = _codec(val)
        if what == "when":
            if not any(_same(val, w) for w in rule["when"][kw]):
                return None
        elif what == "when_not":
            if any(_same(val, w) for w in rule["when_not"][kw]):
                return None
        elif what == "greater":
            if not _number(val) or not val > rule["greater"][kw]:
                return None
        elif what == "less":
            if not _number(val) or not val < rule["less"][kw]:
                return None
        elif what == "at_least":
            if not _number(val) or val < rule["at_least"][kw]:
                return None
        elif what == "even":
            if type(val) is not int or val % 2:
                return None
        elif what == "not_containing":
            if isinstance(val, str) and any(ch in val for ch in rule["not_containing"][kw]):
                return None
    test = rule.get("literal_test")
    if test:
        vals = []
        for kw in test[0]:
            pos = _per_name(rule.get("pos", {}).get(kw), name)
            how, val = _argument(call, kw, None if pos is _MISSING else pos)
            if how != "literal" or not _number(val):
                break
            vals.append(val)
        else:
            if not test[1](*vals):
                return None                 # every value is written out, and with them the fault cannot show
    if unseen:
        if rule.get("literal_only"):
            return None                     # a very common call: only a value written out in the text counts
        return "maybe", "the scanner cannot see the value of " + ", ".join(repr(u) for u in dict.fromkeys(unseen))
    return "call", ""


# ----------------------------------------------------------------------------------------------- % formats
def _percent_spec(text: str) -> bool:
    """A number format spec whose presentation type is % (nested {fields} count as digits)."""
    return bool(_NUMBER_PERCENT.match(_NESTED_FIELD.sub("0", text)))


def _spec_text(node):
    """Text of a format spec given as a constant or an f-string; nested fields become "0". None when unknown."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        parts = []
        for p in node.values:
            if isinstance(p, ast.Constant) and isinstance(p.value, str):
                parts.append(p.value)
            elif isinstance(p, ast.FormattedValue):
                parts.append("0")
            else:
                return None
        return "".join(parts)
    return None


def _format_string_has_percent(s: str, named_only: bool = False) -> bool:
    """A str.format template with a number field of type % (a !s or !r conversion makes the field a string).
    named_only: for format_map, which accepts named fields only (a positional field raises ValueError)."""
    try:
        for _, field, spec, conv in string.Formatter().parse(s):
            if field is None or not spec or conv is not None or not _percent_spec(spec):
                continue
            if named_only and (not field or field[0].isdigit()):
                continue
            return True
    except ValueError:
        pass
    return False


def _percent_template(node, attr: str) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) \
        and _format_string_has_percent(node.value, named_only=(attr == "format_map"))


# ----------------------------------------------------------------------------------------------- scopes
class _Scope:
    __slots__ = ("kind", "names", "logs", "globals_", "nonlocals")

    def __init__(self, kind: str):
        self.kind = kind                    # "module", "function", "class" or "comp"
        self.names: dict[str, frozenset] = {}   # name -> the set of things it may stand for here
        self.logs: list[dict] = []          # one undo log per arm being read: name -> value before the arm
        self.globals_: set[str] = set()
        self.nonlocals: set[str] = set()


def _target_names(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            yield n.id


def _type_param_names(node):
    return [tp.name for tp in getattr(node, "type_params", ()) or ()]


def _bound_names(body):
    """Names bound anywhere in these statements (Python makes them local to the whole function), without going
    into nested functions, lambdas and classes; comprehension variables stay in the comprehension, walrus does not."""
    names, globs, nonl = set(), set(), set()
    stack = list(body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(n.name)
            stack.extend(n.decorator_list)
            stack.extend(n.args.defaults)
            stack.extend(d for d in n.args.kw_defaults if d is not None)
            continue
        if isinstance(n, ast.ClassDef):
            names.add(n.name)
            stack.extend(n.decorator_list)
            stack.extend(n.bases)
            stack.extend(k.value for k in n.keywords)
            continue
        if isinstance(n, ast.Lambda):
            continue
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            for g in n.generators:
                stack.append(g.iter)
                stack.extend(g.ifs)
            stack.extend([n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt])
            continue
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name.split(".")[0]) for a in n.names if a.name != "*")
        elif isinstance(n, ast.Global):
            globs.update(n.names)
        elif isinstance(n, ast.Nonlocal):
            nonl.update(n.names)
        elif isinstance(n, ast.Name):
            if isinstance(n.ctx, (ast.Store, ast.Del)):
                names.add(n.id)
        elif isinstance(n, ast.ExceptHandler):
            if n.name:
                names.add(n.name)
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)):
            if n.name:
                names.add(n.name)
        elif isinstance(n, ast.MatchMapping):
            if n.rest:
                names.add(n.rest)
        elif hasattr(ast, "TypeAlias") and isinstance(n, ast.TypeAlias):
            if isinstance(n.name, ast.Name):
                names.add(n.name.id)
            continue
        stack.extend(ast.iter_child_nodes(n))
    return names - globs - nonl, globs, nonl


def _has_walrus(*nodes) -> bool:
    return any(isinstance(n, ast.NamedExpr) for e in nodes if e is not None for n in ast.walk(e))


def _binds_in_steps(st) -> bool:
    """A statement that can bind one name and then raise: several imports or targets in one statement, a
    star-import, a walrus inside it, a class statement (its body runs)."""
    if isinstance(st, (ast.Import, ast.ImportFrom)):
        return len(st.names) > 1 or st.names[0].name == "*"      # a star-import binds its names one by one
    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = st.args
        return _has_walrus(*st.decorator_list, *a.defaults, *a.kw_defaults)
    if isinstance(st, ast.ClassDef):
        return True             # its body runs now: it can re-bind outer names (global, nonlocal) and then raise
    if isinstance(st, ast.Assign) and (len(st.targets) > 1 or isinstance(st.targets[0], (ast.Tuple, ast.List))):
        return True
    return _has_walrus(st)


def _always_true(test) -> bool:
    return isinstance(test, ast.Constant) and bool(test.value) is True


def _irrefutable(case) -> bool:
    """case _:  or  case name:  without a guard: matches whatever comes."""
    p = case.pattern
    return case.guard is None and isinstance(p, ast.MatchAs) and p.pattern is None


# ----------------------------------------------------------------------------------------------- the visitor
class _Visitor(ast.NodeVisitor):
    def __init__(self, lines: list, file_names: set):
        self.lines = lines                   # the source lines as UTF-8 bytes (ast columns count bytes)
        self.file_names = file_names         # needs_name and unfixed_if_names names that occur somewhere in the file
        self.scopes = [_Scope("module")]
        self.stack: list[str] = []           # enclosing classes and functions of the node being visited
        self._ends = False                   # the statement just read lets nothing reach the code after it
        self.loops: list[dict] = []          # the loops being read: the states their breaks and continues carry
        self.tries: list[dict] = []          # the try statements being read: what names are where they can raise
        self.lazy_notes = False              # from __future__ import annotations: annotations are never evaluated
        self.rereads = 0                     # finally parts being read a second time (for the exact state after)
        self.out: list[dict] = []

    # ---- names and scopes
    def _lookup(self, name, skip_innermost=False) -> frozenset:
        sc = self.scopes
        last = len(sc) - 1
        for i in range(last - (1 if skip_innermost else 0), -1, -1):
            s = sc[i]
            if s.kind == "class" and i != last:
                continue                     # names of a class body are not visible inside its methods
            if name in s.names:              # also this scope's own view of a global or nonlocal it has just bound
                return s.names[name]
            if name in s.globals_:
                return sc[0].names.get(name, _FREESET)
        return _FREESET

    def _set(self, scope, name, poss: frozenset):
        if scope.logs:
            log = scope.logs[-1]
            if name not in log:
                log[name] = scope.names.get(name, _ABSENT)
        if self.tries:
            self._touch(scope, name, poss)
        scope.names[name] = poss

    # ---- where a try statement can be left by an error
    def _touch(self, scope, name, new=None):
        """Called before every change of a name: the try statements being read note that it changed."""
        for r in self.tries:
            if r["scope"] is scope:
                if name not in r["first"]:
                    r["first"][name] = scope.names.get(name, _ABSENT)
                r["dirty"].add(name)
                if new:
                    r["all"].setdefault(name, set()).update(new)

    def _seen(self, scope, name) -> frozenset:
        v = scope.names.get(name, _ABSENT)
        if v is not _ABSENT:
            return v
        if scope is self.scopes[-1] and len(self.scopes) > 1:
            return self._lookup(name, skip_innermost=True)
        return _FREESET

    def _raise_point(self):
        """The statement about to be read can raise here: every try statement around it (in this scope, up to
        the first one whose finally part or catch-all handler the error cannot pass unseen) joins the present
        state into what its handlers may start from. Only names changed since the last raise point are looked at."""
        s = self.scopes[-1]
        for r in reversed(self.tries):
            if r["scope"] is not s:
                continue
            j = r["J"]
            for n in r["dirty"]:
                if n not in j:
                    first = r["first"][n]
                    if not r["points"]:
                        j[n] = set()
                    elif first is _ABSENT:
                        j[n] = set(self._lookup(n, skip_innermost=True) if len(self.scopes) > 1 else _FREESET)
                    else:
                        j[n] = set(first)
                j[n] |= self._seen(s, n)
            r["dirty"].clear()
            r["points"] += 1
            if r["sealed"]:
                break

    def _open_try(self, scope, final: bool, sealed: bool) -> dict:
        r = {"scope": scope, "J": {}, "dirty": set(), "first": {}, "all": {}, "points": 0,
             "final": final, "sealed": sealed, "exits": []}
        self.tries.append(r)
        return r

    def _error_state(self, r) -> dict:
        """The whole name table an error can leave the statement with: the join over its raise points (call it
        only when the record has at least one). A name no raise point saw changed is what it was at the start."""
        s = r["scope"]
        j = r["J"]
        st = dict(s.names)
        for n, first in r["first"].items():
            if n in j:
                st[n] = frozenset(j[n])
            elif first is _ABSENT:
                st.pop(n, None)
            else:
                st[n] = first
        return st

    def _state_at_open(self, r) -> dict:
        """The whole name table as it was when this record was opened."""
        st = dict(r["scope"].names)
        for n, first in r["first"].items():
            if first is _ABSENT:
                st.pop(n, None)
            else:
                st[n] = first
        return st

    def _fold(self, states: list, lo: int = 0) -> None:
        """Many stored states (breaks, continues, returns): keep the join of the ones from index lo on. The code
        that uses them only ever joins them, so nothing is lost, and memory stays bounded."""
        if len(states) - lo >= 32:
            joined = self._join_full(states[lo:])
            del states[lo:]
            states.append(joined)

    def _safe(self, e) -> bool:
        """An expression that is taken not to raise: a constant, or a name that is bound or built in. Reading an
        attribute can raise (np.strings.partition on an older numpy), so f = html.unescape is not one."""
        if isinstance(e, ast.Constant):
            return True
        if isinstance(e, ast.Name):
            return _FREE not in self._lookup(e.id) or e.id in _BUILTIN_NAMES
        return False

    def _raises(self, st) -> bool:
        """False for the statements that are taken not to raise: pass, break, continue, global, nonlocal, a
        string or number on its own line, a return or a plain-name assignment of a safe value (see _safe), an if
        with a constant test, a def without decorators, defaults and annotations (all three run when the def
        does), and try (its body's statements are judged one by one)."""
        if self.scopes[-1].kind == "class" and not isinstance(st, (ast.Pass, ast.Try)):
            return True                      # the namespace of a class body can refuse a binding (enum.Enum does)
        if isinstance(st, (ast.Pass, ast.Break, ast.Continue, ast.Global, ast.Nonlocal, ast.Try)) \
                or (hasattr(ast, "TryStar") and isinstance(st, ast.TryStar)) \
                or (hasattr(ast, "TypeAlias") and isinstance(st, ast.TypeAlias)):
            return False
        if isinstance(st, ast.Expr):
            return not isinstance(st.value, ast.Constant)
        if isinstance(st, ast.Return):
            return st.value is not None and not self._safe(st.value)
        if isinstance(st, ast.Assign):
            return not (all(isinstance(t, ast.Name) for t in st.targets) and self._safe(st.value))
        if isinstance(st, ast.AnnAssign):
            return not self._safe(st.annotation) \
                or (st.value is not None and not (isinstance(st.target, ast.Name) and self._safe(st.value)))
        if isinstance(st, ast.If):
            return not isinstance(st.test, ast.Constant)     # the truth test of an object can raise (a numpy array)
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = st.args
            notes = [x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x is not None]
            return bool(st.decorator_list or a.defaults or any(k is not None for k in a.kw_defaults)
                        or st.returns is not None or any(n is not None for n in notes)
                        or getattr(st, "type_params", None))
        return True

    def _header_point(self, *exprs, always=False):
        """After the header of an if, loop, with or match: a walrus in it (or the first of several with items)
        may have bound a name before the rest of the header raised."""
        if self.tries and (always or _has_walrus(*exprs)):
            self._raise_point()

    def _bind(self, name, poss: frozenset = _OTHERSET, scope=None):
        s = scope or self.scopes[-1]
        if name in s.globals_ and s is not self.scopes[0]:
            m = self.scopes[0]               # whether and when this function runs is unknown: join, do not replace
            self._set(m, name, m.names.get(name, _FREESET) | poss)
            self._set(s, name, poss)         # inside this function, from here on, the binding is what was just set
            return
        if name in s.nonlocals:
            for t in reversed(self.scopes[:-1]):
                if t.kind == "function" and name in t.names:
                    self._set(t, name, t.names[name] | poss)
                    break
            self._set(s, name, poss)
            return
        self._set(s, name, poss)

    def _arms(self, arms, also_untouched=False) -> bool:
        """Read each arm from the same starting point and join what the arms that run off their end leave behind.
        arms: callables that read one arm and return True when it runs off its end. also_untouched: there is a
        path on which no arm runs. Returns False when nothing reaches the code after the statement."""
        s = self.scopes[-1]
        ends = []
        for read in arms:
            log = {}
            s.logs.append(log)
            try:
                falls = read()
            finally:
                s.logs.pop()
            changed = {n: s.names.get(n, _ABSENT) for n in log}
            for n, old in log.items():       # back to the starting point for the next arm
                if self.tries:
                    self._touch(s, n, None if old is _ABSENT else old)
                if old is _ABSENT:
                    s.names.pop(n, None)
                else:
                    s.names[n] = old
            if falls:
                ends.append(changed)
        if also_untouched:
            ends.append({})
        if not ends:
            return False
        for n in set().union(*ends):
            base = s.names.get(n, _ABSENT)
            poss = set()
            for e in ends:
                v = e.get(n, base)
                if v is _ABSENT:             # not bound in this scope on that path: what the enclosing scopes say
                    v = self._lookup(n, skip_innermost=True) if len(self.scopes) > 1 else _FREESET
                poss |= v
            self._set(s, n, frozenset(poss))
        return True

    def _walk(self, stmts) -> bool:
        """Read statements in order. True when the end of the list is reached on some path."""
        alive = True
        for st in stmts:
            self._ends = False
            if self.tries:
                if self._raises(st):
                    self._raise_point()
                self.visit(st)
                ended = self._ends
                if not isinstance(st, _COMPOUND) and _binds_in_steps(st):
                    self._raise_point()      # it may have bound one name and then raised
                self._ends = ended
            else:
                self.visit(st)
            if isinstance(st, _ENDS) or self._ends:
                alive = False
            self._ends = False
            if not alive:
                break                        # what follows in this block cannot run: it is not read
        return alive

    def resolve(self, node):
        """[(dotted library name, certain)] an expression may stand for. Two public paths to ONE library object
        (scan_rules.ALIAS_OF, CLASS_ALIAS_OF: an import with a fallback to an older path) count as one name."""
        names, sure, pure = self._names(node)
        if not sure and pure and len(names) > 1:
            same = {scan_rules.one_name(d) for d in names}
            if len(same) == 1:
                return [(same.pop(), True)]
        return [(d, sure) for d in names]

    def _names(self, node):
        """(dotted names, whether the name has ONE possibility, whether every possibility is a library path)."""
        if isinstance(node, ast.Name):
            poss = self._lookup(node.id)
            out = set()
            for k, v in poss:
                if k == "alias":
                    out.add(v)
                elif k == "free" and node.id in _BUILTIN_CALLS:
                    out.add(_BUILTIN_CALLS[node.id])
            return sorted(out), len(poss) == 1, bool(poss) and all(k == "alias" for k, _ in poss)
        if isinstance(node, ast.Attribute):
            names, sure, pure = self._names(node.value)
            return [d + "." + node.attr for d in names], sure, pure
        return [], False, False

    def classes(self, node):
        """[(dotted class, certain)] of the object an expression may be, when the file shows it."""
        if isinstance(node, ast.Name):
            poss = self._lookup(node.id)
            return [(v, len(poss) == 1) for k, v in sorted(poss, key=lambda e: (e[0], str(e[1]))) if k == "obj"]
        if isinstance(node, ast.Call):
            out = []
            for d, c in self.resolve(node.func):
                fac = scan_rules.FACTORIES.get(d)        # diags_array(...) builds a dia_array, unless format= says otherwise
                if fac is not None:
                    m = _match(fac, node, scan_rules.ALIAS_OF.get(d, d))
                    if m is None:
                        continue
                    d, c = fac["class"], c and m[0] == "call"
                if d in _CLASSES:
                    out.append((d, c))
            f = node.func
            if isinstance(f, ast.Attribute):
                for c, cert in self.classes(f.value):
                    if (f.attr in _RETURNS_SELF and c.startswith("sklearn.")) \
                            or (f.attr in _SAME_CLASS and c.startswith("scipy.sparse.")):
                        out.append((c, cert))
            return out
        if isinstance(node, ast.Attribute) and node.attr == "T":
            return [(c, cert) for c, cert in self.classes(node.value) if c.startswith("scipy.sparse.")]
        return []

    def _poss_of(self, value) -> frozenset:
        """What a name assigned this value may stand for."""
        if value is None:
            return _OTHERSET
        if isinstance(value, ast.Name):
            out = set()
            for k, v in self._lookup(value.id):
                if k in ("alias", "obj"):
                    out.add((k, v))
                elif k == "free" and value.id in _BUILTIN_CALLS:
                    out.add(("alias", _BUILTIN_CALLS[value.id]))
                else:
                    out.add(_OTHER)
            return frozenset(out)
        cl = self.classes(value)
        if cl:
            return frozenset({("obj", c) for c, _ in cl} | ({_OTHER} if not all(cert for _, cert in cl) else set()))
        if isinstance(value, ast.Attribute):
            rs = self.resolve(value)
            if rs:
                return frozenset({("alias", d) for d, _ in rs} | ({_OTHER} if not all(c for _, c in rs) else set()))
        return _OTHERSET

    def _assign(self, target, value):
        """Bind an assignment target. What each name gets is worked out before anything is bound (a, b = b, a)."""
        plan = []

        def collect(t, v):
            if isinstance(t, ast.Name):
                plan.append((t.id, self._poss_of(v)))
            elif isinstance(t, (ast.Tuple, ast.List)):
                vals = None
                if isinstance(v, (ast.Tuple, ast.List)) and len(v.elts) == len(t.elts) \
                        and not any(isinstance(e, ast.Starred) for e in list(v.elts) + list(t.elts)):
                    vals = v.elts
                for i, e in enumerate(t.elts):
                    collect(e, vals[i] if vals else None)
            elif isinstance(t, ast.Starred):
                collect(t.value, None)
            else:
                self.visit(t)                # attribute or item target (an item target may itself be a finding)
        collect(target, value)
        for name, poss in plan:
            self._bind(name, poss)

    # ---- findings
    def segment(self, node, limit=400) -> str:
        try:
            l0, c0, l1, c1 = node.lineno - 1, node.col_offset, node.end_lineno - 1, node.end_col_offset
            if l0 == l1:
                b = self.lines[l0][c0:c1]
            else:
                parts = [self.lines[l0][c0:]]
                last = min(l1, l0 + 30)
                parts.extend(self.lines[l0 + 1:last])
                if last == l1:
                    parts.append(self.lines[l1][:c1])
                b = b" ".join(parts)
            return b[:limit].decode("utf-8", "replace")
        except Exception:
            return ""

    def add(self, node, rid, level, why, name, early=False, certain=True):
        rule = scan_rules.RULES[rid]
        need = rule.get("needs_name")
        if need:
            text = self.segment(node, 4000)
            if not any(re.search(r"\b" + re.escape(n) + r"\b", text) for n in need):
                first = node.args[0] if isinstance(node, ast.Call) and node.args else None
                if not (isinstance(first, ast.Name) and any(n in self.file_names for n in need)):
                    return                   # the expression is written out here and does not hold the name
                level = "maybe"
                why = ("the fault needs an expression with " + " or ".join(need)
                       + ", and the scanner cannot see what the variable holds")
        if level == "call" and rule.get("max_level") == "maybe":
            level, why = "maybe", rule.get("maybe_why", "the fault depends on how the result is used")
        if not certain and level == "call":
            level, why = "maybe", _WEAK
        seg = " ".join(self.segment(node).split())
        unfixed_by = next((n for n in rule.get("unfixed_if_names", ()) if n in self.file_names), "")
        self.out.append({"line": node.lineno, "col": node.col_offset + 1, "rule": rid, "level": level, "why": why,
                         "name": name, "where": ".".join(self.stack) or "<module>", "bound_early": bool(early),
                         "unfixed_by": unfixed_by,
                         "code": seg if len(seg) <= 96 else seg[:93] + "..."})

    # ---- statements that bind names
    def visit_Module(self, node):
        self._walk(node.body)

    def visit_Import(self, node):
        for a in node.names:
            if a.asname:
                self._bind(a.asname, frozenset({("alias", a.name)}))
            else:
                top = a.name.split(".")[0]
                self._bind(top, frozenset({("alias", top)}))

    def visit_ImportFrom(self, node):
        if node.module == "__future__" and any(a.name == "annotations" for a in node.names):
            self.lazy_notes = True
        for a in node.names:
            if a.name == "*":                # whatever it brings may re-bind any name this scope holds
                s = self.scopes[-1]
                for n, poss in list(s.names.items()):
                    if _OTHER not in poss:
                        self._set(s, n, poss | _OTHERSET)
                continue
            if node.level == 0 and node.module:
                self._bind(a.asname or a.name, frozenset({("alias", node.module + "." + a.name)}))
            else:
                self._bind(a.asname or a.name)           # a relative import: not a library name

    def visit_Global(self, node):
        self.scopes[-1].globals_.update(node.names)

    def visit_Nonlocal(self, node):
        self.scopes[-1].nonlocals.update(node.names)

    def visit_Assign(self, node):
        self.visit(node.value)
        for t in node.targets:
            self._assign(t, node.value)

    def visit_AnnAssign(self, node):
        if not self.lazy_notes and self.scopes[-1].kind != "function":
            self.visit(node.annotation)      # evaluated at module and class level; never for a function's locals
        if node.value is not None:
            self.visit(node.value)
            self._assign(node.target, node.value)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        self._binop(node, node.op, node.target, node.value)
        if isinstance(node.target, ast.Name):
            self._bind(node.target.id)
        else:
            if isinstance(node.target, ast.Subscript):
                self._item(node.target, "[]")        # A[key] += x reads the item before it assigns it
            self.visit(node.target)

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            scope = next(s for s in reversed(self.scopes) if s.kind != "comp")
            poss = self._poss_of(node.value)
            if self.scopes[-1].kind == "comp":           # the comprehension may run zero times: join, do not replace
                poss = poss | self._lookup(node.target.id)
            self._bind(node.target.id, poss, scope)

    def visit_TypeAlias(self, node):         # type X = ...  binds X; its value is evaluated lazily
        if isinstance(node.name, ast.Name):
            self._bind(node.name.id)

    def visit_Delete(self, node):
        for t in node.targets:
            if isinstance(t, ast.Name):
                self._bind(t.id, _GONESET)   # unbound from here on: reading it raises, or finds the builtin again
            else:
                self.visit(t)

    # ---- statements with more than one path
    def visit_Return(self, node):
        if node.value is not None:
            self.visit(node.value)
        s = self.scopes[-1]
        for r in reversed(self.tries):       # the finally part of the nearest try around it runs on the way out
            if r["scope"] is s and r["final"]:
                r["exits"].append(dict(s.names))
                self._fold(r["exits"])
                break

    def visit_If(self, node):
        self.visit(node.test)
        self._header_point(node.test)
        falls = self._arms([lambda: self._walk(node.body), lambda: self._walk(node.orelse)])
        self._ends = not falls

    def _handler(self, h):
        if h.type is not None:
            self.visit(h.type)
        if not h.name:
            return self._walk(h.body)
        s = self.scopes[-1]
        self._bind(h.name)
        loop = self.loops[-1] if self.loops and self.loops[-1]["scope"] is s else None
        rec = next((r for r in reversed(self.tries) if r["scope"] is s and r["final"]), None)
        lists = ([loop["breaks"], loop["continues"]] if loop else []) + ([rec["exits"]] if rec else [])
        before = {id(st) for lst in lists for st in lst}
        alive = self._walk(h.body)
        if alive:
            self._bind(h.name, _GONESET)     # Python unbinds the name when the arm ends,
        for lst in lists:                    # and also when a break, continue or return leaves it
            for st in lst:
                if id(st) not in before:
                    st[h.name] = frozenset(st.get(h.name, frozenset()) | _GONESET)
        return alive

    def _try(self, node):
        """An except arm starts from the states the body can be in where one of its statements can raise. The
        finally part is read from every state that reaches it: the end of the body and of each handler, every
        error state (of the body, the handlers and the else part), and every break, continue and return inside.
        What leaves through the finally part (an error on its way out, a break, a continue, a return) carries
        the finally part's bindings with it."""
        s = self.scopes[-1]
        loop = self.loops[-1] if self.loops and self.loops[-1]["scope"] is s else None
        marks = (len(loop["breaks"]), len(loop["continues"])) if loop else None
        final = bool(node.finalbody)
        star = hasattr(ast, "TryStar") and isinstance(node, ast.TryStar)
        catch_all = any(h.type is None or (isinstance(h.type, ast.Name) and h.type.id == "BaseException")
                        for h in node.handlers)
        r = self._open_try(s, final=final, sealed=final or catch_all)
        at_handlers = {}
        if loop:                             # breaks and continues from here on belong to this statement
            floor = loop["floor"]
            loop["floor"] = marks

        def body():
            alive = self._walk(node.body)
            at_handlers["points"] = r["points"]
            at_handlers["j"] = {n: frozenset(v) for n, v in r["J"].items()} if r["points"] else {}
            r["sealed"] = final              # an error in the else part or in a handler is not caught here
            return alive and self._walk(node.orelse)

        def handler(h, index):
            # the arms were rolled back, so the table is the one before the try: put the error states on top
            if not at_handlers["points"]:
                return False                 # no statement of the body is taken to raise: this arm is not reached
            for n, v in at_handlers["j"].items():
                if v != s.names.get(n, _ABSENT):
                    self._set(s, n, v)
            if star and index:               # except*: the clauses before this one may have run for the same group
                for n, v in list(r["all"].items()):
                    self._set(s, n, frozenset(self._seen(s, n) | v))
            return self._handler(h)

        falls = self._arms([body] + [lambda h=h, i=i: handler(h, i) for i, h in enumerate(node.handlers)])
        self.tries.pop()
        after = True
        carried = ((loop["breaks"][marks[0]:] + loop["continues"][marks[1]:] if loop else []) + r["exits"]) if final else []
        errors = bool(r["points"])
        if final and (falls or errors or carried):           # (a finally part that nothing reaches is not read)
            if loop:                         # what the finally part itself adds is kept apart from what entered it
                held = (len(loop["breaks"]), len(loop["continues"]))
                loop["floor"] = held
            normal = dict(s.names) if falls else None
            err = self._error_state(r) if errors else None
            entries = ([normal] if falls else []) + ([err] if errors else []) + carried
            start = self._join_full(entries) if len(entries) > 1 else entries[0]
            self._restore(s, start)
            log = {}
            s.logs.append(log)
            after = self._walk(node.finalbody)
            s.logs.pop()
            fin = {n: s.names.get(n, _ABSENT) for n in log}
            if s.logs:                       # keep the enclosing arm's undo log complete
                for n, old in log.items():
                    s.logs[-1].setdefault(n, old)
            if errors and after and any(t["scope"] is s for t in self.tries):
                post = dict(s.names)         # the error goes on outwards: its own state, with what the finally part bound
                for n, v in fin.items():
                    if v is _ABSENT:
                        err.pop(n, None)
                    else:
                        err[n] = v
                self._restore(s, err)
                self._raise_point()
                self._restore(s, post)
            for st in carried:               # so do the breaks, continues and returns
                for n, v in fin.items():
                    if v is _ABSENT:
                        st.pop(n, None)
                    else:
                        st[n] = v
            if not after:                    # a finally part that ends in return, break, continue or raise on every
                if loop:                     # path: no break, continue or return that entered it goes on
                    del loop["breaks"][marks[0]:held[0]]
                    del loop["continues"][marks[1]:held[1]]
            elif r["exits"]:
                for outer in reversed(self.tries):
                    if outer["scope"] is s and outer["final"]:
                        outer["exits"].extend(r["exits"])
                        self._fold(outer["exits"])
                        break
            if loop:
                loop["floor"] = marks
            if falls:
                if not fin:
                    self._restore(s, normal)
                elif start != normal:
                    if self.rereads < 2:     # the state after the statement: the finally part read from the
                        self.rereads += 1    # normal end alone (its findings were taken in the reading above)
                        self._restore(s, normal)
                        mark = len(self.out)
                        after = self._walk(node.finalbody)
                        del self.out[mark:]
                        self.rereads -= 1
                    else:                    # nested too deep to read again: the finally part's bindings as they are
                        target = dict(normal)
                        for n, v in fin.items():
                            if v is _ABSENT:
                                target.pop(n, None)
                            else:
                                target[n] = v
                        self._restore(s, target)
        if loop:
            loop["floor"] = floor
        self._ends = not falls or not after

    visit_Try = visit_TryStar = _try

    def _loop_targets(self, node):
        """for a, b in ((Z, I), (I, Z)) and for a in (Z, I): the loop names take the class the items share."""
        rows = node.iter.elts if isinstance(node.iter, (ast.Tuple, ast.List)) else None

        def shared(items):
            sets = [self.classes(r) for r in items]
            kinds = {c for cl in sets for c, _ in cl}
            if len(kinds) == 1 and all(len(cl) == 1 and cl[0][1] for cl in sets):
                return frozenset({("obj", kinds.pop())})
            return _OTHERSET
        if isinstance(node.target, ast.Name) and rows:
            self._bind(node.target.id, shared(rows))
        elif isinstance(node.target, ast.Tuple) and rows and all(isinstance(t, ast.Name) for t in node.target.elts) \
                and all(isinstance(r, (ast.Tuple, ast.List)) and len(r.elts) == len(node.target.elts) for r in rows):
            for i, t in enumerate(node.target.elts):
                self._bind(t.id, shared([r.elts[i] for r in rows]))
        else:
            for name in _target_names(node.target):
                self._bind(name)

    def _join_full(self, states):
        """Join whole name tables (used at loops, where break and continue carry a state out of the body)."""
        out = {}
        for n in set().union(*states):
            poss = set()
            for st in states:
                v = st.get(n, _ABSENT)
                if v is _ABSENT:
                    v = self._lookup(n, skip_innermost=True) if len(self.scopes) > 1 else _FREESET
                poss |= v
            out[n] = frozenset(poss)
        return out

    def _replace(self, scope, new):
        for n, poss in new.items():
            if scope.names.get(n, _ABSENT) != poss:
                self._set(scope, n, poss)

    def _restore(self, scope, state):
        """Make the scope's table exactly `state` (names it does not hold are unbound again)."""
        for n in [n for n in scope.names if n not in state]:
            if scope.logs and n not in scope.logs[-1]:
                scope.logs[-1][n] = scope.names[n]
            if self.tries:
                self._touch(scope, n)
            del scope.names[n]
        self._replace(scope, state)

    def _loop_flow(self, node, bind_targets, zero_passes: bool, exits_by_itself: bool, on_exit=None):
        """Read a loop. The code after it is reached when the loop runs out (then through its else part) or
        through a break; a continue or the end of the body leads to the next pass. bind_targets runs at the top
        of every pass (a for loop's targets, a while loop's test); on_exit reads a while loop's test once more
        on the way out (its findings were taken at the top of the pass)."""
        s = self.scopes[-1]
        pre = dict(s.names)

        def one_pass():
            rec = {"scope": s, "breaks": [], "continues": [], "floor": (0, 0)}
            self.loops.append(rec)
            if self.tries:
                self._raise_point()          # the loop's own header (the next item, the test) can raise on any pass
            bind_targets()
            falls = self._walk(node.body)
            self.loops.pop()
            return rec, falls

        # A later pass starts with what an earlier pass left. The body is read until a reading starts from the state
        # the one before it left at the top of the loop (that reading's findings count, the earlier ones are
        # dropped); after four readings that still moved, once more with the names the body binds uncertain.
        # Loops nested more than four deep are read once, with every name the body binds marked as uncertain.
        settled = False
        if len(self.loops) < 4:
            entry = pre
            for _ in range(4):
                self._restore(s, entry)
                mark = len(self.out)
                rec, falls = one_pass()
                again = ([dict(s.names)] if falls else []) + rec["continues"]
                new = self._join_full([pre] + again) if again else pre
                if new == entry:             # this reading started from the settled state: it is the final one
                    settled = True
                    break
                del self.out[mark:]
                entry = new
            else:                            # still moving after four readings: the names the body binds are uncertain
                names, _, _ = _bound_names(node.body)
                entry = {n: (v | _OTHERSET if n in names else v) for n, v in entry.items()}
            if not settled:
                self._restore(s, entry)
        else:
            names, _, _ = _bound_names(node.body)
            self._restore(s, pre)
            for n in names:
                if n in s.names and _OTHER not in s.names[n]:
                    self._set(s, n, s.names[n] | _OTHERSET)
        if not settled:
            rec, falls = one_pass()
        ends = ([dict(s.names)] if falls else []) + rec["continues"] + ([pre] if zero_passes else [])
        after = False
        if exits_by_itself and ends:
            self._replace(s, self._join_full(ends))
            if on_exit is not None:
                mark = len(self.out)
                on_exit()
                del self.out[mark:]
            after = self._walk(node.orelse)
        finals = ([dict(s.names)] if after else []) + rec["breaks"]
        if finals:
            self._replace(s, self._join_full(finals))
        self._ends = not finals

    def _loop(self, node):
        self.visit(node.iter)
        self._header_point(node.iter)

        def targets():
            self._loop_targets(node)
            if self.tries and not isinstance(node.target, ast.Name):
                self._raise_point()          # a tuple target binds its names one by one and can fail part way
        self._loop_flow(node, targets, zero_passes=True, exits_by_itself=True)

    visit_For = visit_AsyncFor = _loop

    def visit_While(self, node):
        forever = _always_true(node.test)

        def test():                          # runs before every pass, and once more when the loop runs out
            self.visit(node.test)
            self._header_point(node.test)
        self._loop_flow(node, test, zero_passes=not forever, exits_by_itself=not forever,
                        on_exit=None if forever else test)

    def _carry(self, key: str):
        s = self.scopes[-1]
        if self.loops and self.loops[-1]["scope"] is s:
            rec = self.loops[-1]
            rec[key].append(dict(s.names))
            self._fold(rec[key], rec["floor"][0 if key == "breaks" else 1])

    def visit_Break(self, node):
        self._carry("breaks")

    def visit_Continue(self, node):
        self._carry("continues")

    def _case(self, case):
        self.visit(case.pattern)
        if case.guard is not None:
            if self.tries and not isinstance(case.guard, ast.Constant):
                self._raise_point()          # the pattern's captures are bound when the guard runs
            self.visit(case.guard)
            self._header_point(case.guard)
        return self._walk(case.body)

    def visit_Match(self, node):
        self.visit(node.subject)
        self._header_point(node.subject)
        falls = self._arms([lambda c=c: self._case(c) for c in node.cases],
                           also_untouched=not any(_irrefutable(c) for c in node.cases))
        self._ends = not falls

    def _with(self, node):
        """contextlib.suppress, pytest.raises, assertRaises (by name): from that item on, an error is taken to end
        at the block, so the code after starts from the end of the block or from any raise point in it. Any other
        with block lets errors through: the code after starts from the end of the block; when the block cannot
        run to its end, only a context manager that swallows an error leads there, from the block's raise points."""
        s = self.scopes[-1]
        r = None                             # opened at the first item that ends errors
        steps = len(node.items) > 1
        for item in node.items:
            e = item.context_expr
            if r is not None:
                self._raise_point()          # a later item raises inside the swallowing one
            self.visit(e)
            if item.optional_vars is not None:
                for name in _target_names(item.optional_vars):
                    self._bind(name)
                steps = steps or not isinstance(item.optional_vars, ast.Name)
            if r is None and isinstance(e, ast.Call):
                fn = e.func
                name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else None
                if name in _SWALLOWERS:
                    r = self._open_try(s, final=False, sealed=False)
        self._header_point(*[i.context_expr for i in node.items], always=steps)
        if r is not None:
            alive = self._walk(node.body)
            self.tries.pop()
            ends = ([dict(s.names)] if alive else []) + ([self._error_state(r)] if r["points"] else [])
            if ends:
                self._restore(s, self._join_full(ends) if len(ends) > 1 else ends[0])
            self._ends = not ends            # a block that neither ends nor can raise: nothing reaches the code after
            return
        deep = self.rereads >= 2             # nested too deep to read the block twice: keep a record from the start
        if deep:
            r = self._open_try(s, final=False, sealed=False)
        log = {}
        s.logs.append(log)
        alive = self._walk(node.body)
        s.logs.pop()
        if deep:
            self.tries.pop()
        if s.logs:                           # keep the enclosing arm's undo log complete
            for n, old in log.items():
                s.logs[-1].setdefault(n, old)
        if not alive:
            if not deep:                     # back to the start of the block, and read it again for its raise points
                for n, old in log.items():
                    if self.tries:
                        self._touch(s, n, None if old is _ABSENT else old)
                    if old is _ABSENT:
                        s.names.pop(n, None)
                    else:
                        s.names[n] = old
                r = self._open_try(s, final=False, sealed=False)
                self.rereads += 1
                mark = len(self.out)
                self._walk(node.body)
                del self.out[mark:]
                self.rereads -= 1
                self.tries.pop()
            if not r["points"]:              # the block neither ends nor can raise: nothing reaches the code after
                self._ends = True
                return
            self._restore(s, self._error_state(r))
        self._ends = False

    visit_With = visit_AsyncWith = _with

    def visit_MatchAs(self, node):
        if node.name:
            self._bind(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node):
        if node.name:
            self._bind(node.name)

    def visit_MatchMapping(self, node):
        if node.rest:
            self._bind(node.rest)
        self.generic_visit(node)

    # ---- scopes
    def _params(self, a):
        return [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + ([a.vararg] if a.vararg else [])
                + ([a.kwarg] if a.kwarg else [])]

    def _function(self, node):
        for d in node.decorator_list:
            self.visit(d)
        a = node.args
        for d in list(a.defaults) + [k for k in a.kw_defaults if k is not None]:
            self.visit(d)
        if not self.lazy_notes:              # annotations of a def run when the def does
            for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg]:
                if x is not None and x.annotation is not None:
                    self.visit(x.annotation)
            if node.returns is not None:
                self.visit(node.returns)
        self._bind(node.name)
        s = _Scope("function")
        names, globs, nonl = _bound_names(node.body)
        for n in set(self._params(a)) | set(_type_param_names(node)) | names:
            s.names[n] = _OTHERSET           # local to the whole function, whatever it is bound to later
        s.globals_ |= globs
        s.nonlocals |= nonl
        self.scopes.append(s)
        self.stack.append(node.name)
        self._walk(node.body)
        self.stack.pop()
        self.scopes.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Lambda(self, node):
        a = node.args
        for d in list(a.defaults) + [k for k in a.kw_defaults if k is not None]:
            self.visit(d)
        s = _Scope("function")
        for n in self._params(a):
            s.names[n] = _OTHERSET
        self.scopes.append(s)
        self.visit(node.body)
        self.scopes.pop()

    def visit_ClassDef(self, node):
        for d in node.decorator_list:
            self.visit(d)
        self._bind(node.name)
        tparams = _type_param_names(node)
        if tparams:                          # type parameters live in a scope around the class, seen by its methods
            outer = _Scope("function")
            for n in tparams:
                outer.names[n] = _OTHERSET
            self.scopes.append(outer)
        for d in node.bases + [k.value for k in node.keywords]:
            self.visit(d)
        self.scopes.append(_Scope("class"))
        self.stack.append(node.name)
        self._walk(node.body)
        self.stack.pop()
        self.scopes.pop()
        if tparams:
            self.scopes.pop()

    def _comprehension(self, node):
        gens = node.generators
        self.visit(gens[0].iter)             # the first iterable is evaluated outside the comprehension
        s = _Scope("comp")
        self.scopes.append(s)
        for i, g in enumerate(gens):
            if i:
                self.visit(g.iter)
            for n in _target_names(g.target):
                s.names[n] = _OTHERSET
            for c in g.ifs:
                self.visit(c)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.scopes.pop()

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehension

    # ---- expressions that can be findings
    def visit_Call(self, node):
        early = isinstance(node.func, ast.Name)       # the function object itself was bound earlier by name
        names = self.resolve(node.func)
        for d, certain in names:
            for rid in _CALLS.get(d, ()):
                m = _match(scan_rules.RULES[rid], node, scan_rules.ALIAS_OF.get(d, d))
                if m:
                    self.add(node, rid, m[0], m[1], d, early, certain)
        if isinstance(node.func, ast.Attribute):
            for c, certain in self.classes(node.func.value):
                for rid in _METHODS.get((c, node.func.attr), ()):
                    m = _match(scan_rules.RULES[rid], node, scan_rules.CLASS_ALIAS_OF.get(c, c) + "." + node.func.attr)
                    if m:
                        self.add(node, rid, m[0], m[1], c + "." + node.func.attr, certain=certain)
            if node.func.attr in ("format", "format_map") and _percent_template(node.func.value, node.func.attr):
                for rid in _SYNTAX.get("percent-format", ()):
                    self.add(node, rid, "call", "", "str.format with a % field")
        if any(d == "builtins.format" for d, _ in names) and len(node.args) >= 2:
            spec = _spec_text(node.args[1])
            if spec is not None and _percent_spec(spec):
                for rid in _SYNTAX.get("percent-format", ()):
                    self.add(node, rid, "call", "", "format(x, '...%')", certain=all(c for _, c in names))
        fn = node.func.func if isinstance(node.func, ast.Call) else node.func     # lru_cache(maxsize=None)(f)
        callee = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
        if callee in _HIGHER_ORDER and len(node.args) > _HIGHER_ORDER[callee] \
                and not any(isinstance(a, ast.Starred) for a in node.args[:_HIGHER_ORDER[callee] + 1]):
            self._handed_on(node.args[_HIGHER_ORDER[callee]], self._later_call(callee, fn, node))
        for k in node.keywords:
            if k.arg in _CALLBACK_KEYWORDS:
                self._handed_on(k.value)
            elif k.arg == "key" and callee in _KEY_TAKERS:
                self._handed_on(k.value, ([_ANY], [], False))          # a key function gets one argument
        self.generic_visit(node)

    @staticmethod
    def _later_call(callee, fn, node):
        """(positional arguments, keywords, more may follow) the handed-on function will be called with, where the
        form shows it; None where it does not."""
        plain = isinstance(fn, ast.Name)     # the builtin or imported function itself, not some object's method
        rest = node.args[1:]
        starred = any(isinstance(a, ast.Starred) for a in rest)
        if callee == "map" and plain:        # one argument per iterable
            return [_ANY for a in rest if not isinstance(a, ast.Starred)], [], starred
        if callee == "filter" and plain:
            return [_ANY], [], False
        if callee in ("reduce", "accumulate") and plain:
            return [_ANY, _ANY], [], False
        if callee == "partial":              # these arguments now, others later
            return rest, node.keywords, True
        if callee == "submit":               # executor.submit(f, *args, **kwargs)
            return rest, node.keywords, False
        if callee == "run_in_executor":      # loop.run_in_executor(pool, f, *args)
            return node.args[2:], [], False
        return None

    def _handed_on(self, arg, later=None):
        """map(html.unescape, xs), df.apply(f), float_format="{:.1%}".format: a faulty function given as a value to
        something that will call it. later: the arguments it will get, where the form shows them (_later_call);
        a rule whose conditions those arguments cannot meet is then not reported."""
        if isinstance(arg, ast.Attribute) and arg.attr in ("format", "format_map") and _percent_template(arg.value, arg.attr):
            for rid in _SYNTAX.get("percent-format", ()):
                self.add(arg, rid, "maybe", _HANDED, "str.format with a % field")
            return
        if not isinstance(arg, (ast.Name, ast.Attribute)):
            return
        for d, _ in self.resolve(arg):
            for rid in _CALLS.get(d, ()):
                rule = scan_rules.RULES[rid]
                if rule.get("literal_only") or rule.get("needs_name"):
                    continue
                args, kws, more = later if later is not None else ([], [], True)
                call = ast.Call(func=arg, args=list(args),
                                keywords=list(kws) + ([ast.keyword(arg=None, value=_ANY)] if more else []))
                if _match(rule, call, scan_rules.ALIAS_OF.get(d, d)):    # judged like a call with those arguments
                    self.add(arg, rid, "maybe", _HANDED, d, isinstance(arg, ast.Name))

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            for c, certain in self.classes(node.value):
                for rid in _ATTRS.get((c, node.attr), ()):
                    self.add(node, rid, "call", "", c + "." + node.attr, certain=certain)
        self.generic_visit(node)

    def visit_Subscript(self, node):
        op = "[]=" if isinstance(node.ctx, ast.Store) else "[]" if isinstance(node.ctx, ast.Load) else None
        if op is not None:
            self._item(node, op)
        self.generic_visit(node)

    def _item(self, node, op):
        """The rules on reading ("[]") or assigning ("[]=") an item of an object the file builds."""
        for c, _ in self.classes(node.value):
            for rid in _OPS.get((c, op), ()):
                if not _key_fits(scan_rules.RULES[rid], node.slice):
                    continue                 # the key written out here cannot meet what the fault needs of a key
                self.add(node, rid, "maybe", "the fault depends on the index, which the scanner cannot judge", c + op)

    def visit_BinOp(self, node):
        chain = []                           # a + b + c + ... is nested on the left: walk it without recursion
        while isinstance(node, ast.BinOp):
            chain.append(node)
            node = node.left
        self.visit(node)
        for n in reversed(chain):
            self._binop(n, n.op, n.left, n.right)
            self.visit(n.right)

    def _binop(self, node, op, left, right):
        sym = _BINOPS.get(type(op))
        if sym is None:
            return
        for i, (side, other) in enumerate(((left, right), (right, left))):
            cl = self.classes(side)
            for c, _ in cl:
                for rid in _OPS.get((c, sym), ()):
                    rule = scan_rules.RULES[rid]
                    how, val = _literal(other)
                    if rule.get("op_right") == "negative" \
                            and (i != 0 or (how == "literal" and (not _number(val) or val >= 0))):
                        continue             # the fault needs a negative power on the right
                    if rule.get("op_other") == "not a number" and _scalar_literal(other):
                        continue             # the fault needs two such objects, not a plain number
                    if rule.get("op_other") == "whole number" and how == "literal" and type(val) is not int:
                        continue             # the fault needs a whole number as the other operand, on either side
                    if rule.get("op_right") == "whole number" and (i != 0 or (how == "literal" and type(val) is not int)):
                        continue             # the fault needs a whole number on the right (2.0 or 1j: no finding)
                    self.add(node, rid, "maybe", "the fault depends on the values of the operands", c + " " + sym)
            if cl:
                return

    def visit_JoinedStr(self, node):
        for v in node.values:
            if isinstance(v, ast.FormattedValue) and v.format_spec is not None and v.conversion == -1:
                spec = _spec_text(v.format_spec)
                if spec is not None and _percent_spec(spec):
                    for rid in _SYNTAX.get("percent-format", ()):
                        self.add(node, rid, "call", "", "f-string with a % field")
                    break
        self.generic_visit(node)


# ----------------------------------------------------------------------------------------------- one source
class TooDeep(Exception):
    """The file parses, but its nesting is too deep for the scanner to walk."""


def _raise_limit():
    """Give the walk room for deep nesting. The recursion limit belongs to the whole process, so scans that run
    at the same time share one raise and the old value goes back when the last of them is done."""
    with _LIMIT_LOCK:
        if _LIMIT_USERS[0] == 0:
            _LIMIT_USERS[1] = sys.getrecursionlimit()
            sys.setrecursionlimit(max(_LIMIT_USERS[1], 20000))
        _LIMIT_USERS[0] += 1


def _restore_limit():
    with _LIMIT_LOCK:
        _LIMIT_USERS[0] -= 1
        if _LIMIT_USERS[0] == 0:
            sys.setrecursionlimit(_LIMIT_USERS[1])


def scan_source(src: str, filename: str = "<string>") -> list[dict]:
    """Findings for one source text. Raises what Python's own parser raises when the text does not parse
    (SyntaxError, and for extreme nesting RecursionError or MemoryError), and TooDeep when it parses but is nested
    too deeply for the scanner to walk. Nothing is run."""
    src = src.replace("\r\n", "\n").replace("\r", "\n")
    tree = ast.parse(src, filename=filename)
    names = {n for n in _NEED_NAMES if re.search(r"\b" + re.escape(n) + r"\b", src)}
    v = _Visitor([ln.encode("utf-8") for ln in src.split("\n")], names)
    _raise_limit()
    try:
        v.visit(tree)
    except RecursionError:
        raise TooDeep("nested too deeply for the scanner to walk") from None
    finally:
        _restore_limit()
    best = {}                                # one finding per place and fault; "call" before "maybe"
    for f in sorted(v.out, key=lambda f: (f["line"], f["col"], f["level"] != "call", f["rule"])):
        best.setdefault((f["line"], f["col"], scan_rules.fault_of(f["rule"])), f)
    return sorted(best.values(), key=lambda f: (f["line"], f["col"], f["rule"]))


def read_source(path: str) -> str:
    """The text of a Python file, decoded the way Python itself would (byte-order mark, coding line, else UTF-8)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    return raw.decode(enc)


# ----------------------------------------------------------------------------------------------- many files
def _python_files(paths):
    """([files], [(folder, why not scanned)]). Each real folder and file once (a link back up is not followed)."""
    files, skipped, seen_dirs, seen_files = [], [], set(), set()

    def take(fp):
        real = os.path.realpath(fp)
        if real not in seen_files:
            seen_files.add(real)
            files.append(fp)

    for p in paths:
        if not os.path.isdir(p):
            take(p)
            continue
        if os.path.realpath(p) in seen_dirs:
            continue                         # the same folder given twice
        for root, dirs, names in os.walk(p):
            real = os.path.realpath(root)
            if real in seen_dirs:
                skipped.append((root, "a link back to a folder that is already scanned"))
                dirs[:] = []
                continue
            seen_dirs.add(real)
            keep = []
            for d in sorted(dirs):
                if d in _EXCLUDED:
                    skipped.append((os.path.join(root, d), "a folder named " + d))
                else:
                    keep.append(d)
            dirs[:] = keep
            for fn in sorted(names):
                if fn.endswith(".py"):
                    take(os.path.join(root, fn))
    return files, skipped


def _checks() -> dict:
    from . import audit as _audit
    return {m["id"]: m for m in _audit.load_checks()}


def _registered_patches() -> dict:
    try:
        from . import core
        return {pid: p.opt_in for pid, p in core.patches().items()}
    except Exception:                      # the scan must still work when a patch file cannot be imported
        return {}


def scan(paths, audit: bool = False, print_report: bool = True) -> dict:
    """Scan files and folders. Returns {'findings', 'files_read', 'unreadable', 'skipped_folders', 'faults',
    'audit'}; prints a report unless print_report=False. Nothing in the scanned code is run or imported."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    checks, patches = _checks(), _registered_patches()
    files, skipped = _python_files([os.fspath(p) for p in paths])
    findings, unreadable, nread = [], [], 0
    for path in files:
        try:
            found = scan_source(read_source(path), path)
        except TooDeep as e:
            unreadable.append({"file": path, "why": "walk", "error": str(e)})
            continue
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError, LookupError, MemoryError) as e:
            unreadable.append({"file": path, "why": "read", "error": f"{type(e).__name__}: {str(e)[:120]}"})
            continue
        nread += 1
        for f in found:
            rule = scan_rules.RULES[f["rule"]]
            cid = scan_rules.check_of(f["rule"])
            meta = checks.get(cid, {}) if cid else {}
            fix = scan_rules.FIXES.get(f["name"])
            if isinstance(fix, dict):            # one name with several faults: the patch is named per fault
                fix = fix.get(scan_rules.fault_of(f["rule"]))
            if rule.get("unfixed"):              # a form of the fault that the patch for this name does not repair
                fix = None
            fix = fix if fix in patches else None
            if fix and f.get("unfixed_by"):      # the file names a form (float32) that this patch does not repair
                fix = None
            else:
                f["unfixed_by"] = ""
            # the advice to switch the patch on first holds only where the patch rebinds the name itself
            f["bound_early"] = bool(f["bound_early"] and fix and f["name"] in scan_rules.FIX_REBINDS)
            f.update(fix_scope=rule.get("fix_scope", ""), file=path, effect=rule.get("effect", "wrong answer"), fault_id=scan_rules.fault_of(f["rule"]),
                     fault=rule.get("text") or meta.get("description", ""), needs=rule.get("needs", ""),
                     label=rule.get("label", ""),
                     related=rule.get("related", "") or (
                         scan_rules.RELATIVE if scan_rules.ALIAS_OF.get(f["name"], f["name"]) in rule.get("relatives", ())
                         else ""),
                     busy=bool(rule.get("busy")), check=cid, upstream=list(meta.get("upstream", ())),
                     upstream_state=meta.get("upstream_state", ""), fix=fix,
                     fix_opt_in=bool(patches.get(fix)) if fix else False)
            findings.append(f)
    faults = {}
    for f in findings:
        d = faults.setdefault(f["fault_id"], {"findings": 0, "effect": f["effect"], "fault": f["fault"], "fixes": set()})
        d["findings"] += 1
        if f["fix"]:
            d["fixes"].add(f["fix"])
    for d in faults.values():
        d["fixes"] = sorted(d["fixes"])
    result = {"findings": findings, "files_read": nread, "unreadable": unreadable,
              "skipped_folders": [{"folder": a, "why": b} for a, b in skipped], "faults": faults, "audit": None}
    if audit:
        from . import audit as _audit
        ids = sorted({f["check"] for f in findings if f["check"]})
        if ids:
            rows = _audit.audit(ids=ids, print_table=False)["rows"]
            result["audit"] = {r["id"]: r["status"] for r in rows}
            result["audit_notes"] = {r["id"]: r.get("note") or r.get("error") for r in rows      # why NOT APPLICABLE
                                     if r["status"] == "NOT APPLICABLE" and (r.get("note") or r.get("error"))}
    if print_report:
        print_scan(result)
    return result


_LABEL = {"wrong answer": "known wrong answer", "raises": "known fault (an error on valid input)",
          "hangs": "known fault (the call does not return)", "faster": "faster replacement"}


def _n(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def _say(text: str = "") -> None:
    try:
        print(text)
    except UnicodeEncodeError:              # a console that cannot show a file name: replace, never fail
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, "replace").decode(enc))


def print_scan(result: dict) -> None:
    fs = result["findings"]
    by_file = {}
    for f in fs:
        by_file.setdefault(f["file"], []).append(f)

    def details(f):
        _say(f"      {f['label'] or _LABEL.get(f['effect'], f['effect'])} [{f['rule']}]: {f['fault']}")
        if f["related"]:
            _say(f"      this is not the audited function itself: {f['related']}")
        if f["needs"]:
            _say(f"      the fault needs: {f['needs']}")
        if f["upstream"]:
            _say(f"      reported to the library ({f['upstream_state'] or 'state not recorded'}): {f['upstream'][0]}")
        if result["audit"] is not None and f["check"]:
            _say(("      the audited function, in the versions installed here: " if f["related"]
                  else "      in the versions installed here: ") + result['audit'].get(f['check'], 'not run')
                 + (f" ({result['audit_notes'][f['check']]})" if f['check'] in result.get('audit_notes', {}) else ""))
        if f["fix"]:
            _say(f"      proven replacement in this package: {f['fix']}" + (" (opt-in)" if f["fix_opt_in"] else "")
                 + (" " + f["fix_scope"] if f.get("fix_scope") else "")
                 + ("; switch it on before this file is imported, because a name bound by 'from ... import' keeps "
                    "the function it got" if f["bound_early"] else ""))
        elif f.get("unfixed_by"):
            _say(f"      no replacement in this package for this file: it mentions {f['unfixed_by']}, and the "
                 f"replacement for this call works {f['fix_scope']}")
        elif f["effect"] != "faster":
            _say("      no replacement in this package yet")

    for path, items in by_file.items():
        _say(path)
        grouped = {}
        for f in items:
            if f["busy"]:                    # a very common function whose fault needs unusual data: once per file
                grouped.setdefault(f["rule"], []).append(f)
                continue
            maybe = f"   (maybe: {f['why']})" if f["level"] == "maybe" else ""
            _say(f"  line {f['line']}: {f['code']}{maybe}")
            details(f)
        for rid, group in grouped.items():
            lines = [str(f["line"]) for f in group]
            shown = ", ".join(lines[:8]) + (f" and {len(lines) - 8} more" if len(lines) > 8 else "")
            names = sorted({f["name"] for f in group})
            _say(f"  {len(group)} {'finding' if len(group) == 1 else 'findings'} (line {shown}): "
                 + ", ".join(names[:3]) + (" and others" if len(names) > 3 else ""))
            details(dict(group[0], bound_early=any(f["bound_early"] for f in group)))   # advice if any line needs it
        _say()
    known = {k: v for k, v in result["faults"].items() if v["effect"] != "faster"}
    fast = {k: v for k, v in result["faults"].items() if v["effect"] == "faster"}
    kf = [f for f in fs if f["effect"] != "faster"]
    busy = sum(1 for f in kf if f["busy"])
    fixed = sum(1 for v in known.values() if v["fixes"])
    bad = len(result["unreadable"])
    _say(_n(result['files_read'], "file") + " read" + (f", {bad} more could not be scanned" if bad else "") + ". "
         + _n(len(kf), "finding") + " on " + _n(len({(f['file'], f['line']) for f in kf}), "line") + " in "
         + _n(len({f['file'] for f in kf}), "file")
         + f": calls to functions with {_n(len(known), 'known fault')} (a wrong answer, an error on valid input, or a "
         f"call that does not return); a proven replacement is in this package for {fixed} of the {len(known)}."
         + (f" {busy} of the findings {'is a very common call' if busy == 1 else 'are very common calls'} whose "
            f"fault needs unusual data." if busy else "")
         + (f" Calls that can use a faster replacement with the same answer: {sum(v['findings'] for v in fast.values())}."
            if fast else ""))
    if bad:
        walk = sum(1 for u in result["unreadable"] if u.get("why") == "walk")
        _say("Not scanned (unreadable, or not valid Python for this interpreter"
             + (f"; {walk} valid but nested too deeply to walk" if walk else "") + "): "
             + "; ".join(os.path.basename(u["file"]) for u in result["unreadable"][:8]) + (" and others" if bad > 8 else ""))
    if result["skipped_folders"]:
        why = sorted({s["why"] for s in result["skipped_folders"]})
        _say(f"Folders not scanned: {len(result['skipped_folders'])} ({'; '.join(why)}). "
             "Pass such a folder itself to scan it.")
    _say("A finding means the function has a known fault on SOME inputs, not that your result is wrong: the scanner "
         "reads text and cannot see your data. It also misses calls it cannot follow (see knownwrong/scan.py).")
    _say("Next: 'knownwrong audit' shows whether each fault is present in your installed versions; "
         "knownwrong.shadow shows whether a replacement changes YOUR results.")


def to_json(result: dict) -> str:
    return json.dumps(result, indent=1, ensure_ascii=False, default=sorted)
