"""The patch contract: hash refusal on a tampered copy, certificate failure, guard fall-back, exact restore."""
import dataclasses
import functools
import importlib.metadata
import importlib.util
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

import _path  # noqa: F401
import knownwrong
from knownwrong import core


def _toy_module(src: str, name: str):
    d = tempfile.mkdtemp()
    path = os.path.join(d, name + ".py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


TOY = "def add(a, b):\n    return a + b\n"


def _toy_patch(module, cert_ok=True, version_pins=None, guard=None, replacement=None, qualname="add"):
    m = sys.modules[module]
    stock = core._lookup(*core._resolve(module, qualname)[1:])
    _, target = core.target_pins(stock, module)          # the pins the core itself requires (source + code)
    return core.Patch(
        id="toy-" + module + ("" if qualname == "add" else "-" + qualname), kind=core.SAME_ANSWER_FASTER,
        module=module, qualname=qualname, distribution="pip",
        pins=version_pins or {importlib.metadata.version("pip"): target},
        pin_values=lambda stock: {},
        guard=guard or (lambda a, b: (isinstance(a, int) and isinstance(b, int), "not ints")),
        replacement=replacement or (lambda a, b: ("replaced", a + b)),
        certificate=lambda: core.CertResult(cert_ok, "toy"),
        equal=lambda s, n, args, kw: s == n, claim="toy", limits="toy", cert_test="tests/test_contract.py")


class TestContract(unittest.TestCase):
    def tearDown(self):
        core.disable()
        for k in [k for k in core._REGISTRY if k.startswith(("toy-", "pdfminer-tampered"))]:
            del core._REGISTRY[k]          # test-only patches must not leak into enable-all in later tests

    def test_imports_with_stdlib_only(self):
        code = ("import sys; sys.path.insert(0, %r); import builtins; real = builtins.__import__\n"
                "def imp(n, *a, **k):\n"
                "    if n.split('.')[0] in ('numpy', 'scipy', 'pdfminer', 'sklearn', 'sympy', 'shapely'):\n"
                "        raise ImportError('blocked ' + n)\n"
                "    return real(n, *a, **k)\n"
                "builtins.__import__ = imp\n"
                "import knownwrong, knownwrong.core, knownwrong.audit, knownwrong.shadow, knownwrong.ledger\n"
                "print(sorted(knownwrong.list_patches()))" % _path.LAYER)
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("scipy-olo", r.stdout)

    def test_enable_guard_fallback_and_exact_restore(self):
        m = _toy_module(TOY, "forge_toy_a")
        stock = m.add
        p = core.register(_toy_patch("forge_toy_a"))
        with knownwrong.enabled(p.id):
            self.assertIsNot(m.add, stock)
            self.assertEqual(m.add(1, 2), ("replaced", 3))       # inside the guard
            self.assertEqual(m.add(1.5, 2), 3.5)                 # outside: stock, untouched
            self.assertEqual(core.active()[p.id], {"replaced": 1, "fallback": 1})
        self.assertIs(m.add, stock)                              # the very same object is back
        self.assertNotIn("toy-forge_toy_a", core.active())

    def test_restore_on_error_inside_context(self):
        m = _toy_module(TOY, "forge_toy_b")
        stock = m.add
        p = core.register(_toy_patch("forge_toy_b"))
        with self.assertRaises(ZeroDivisionError):
            with knownwrong.enabled(p.id):
                1 / 0
        self.assertIs(m.add, stock)

    def test_hash_refusal_on_tampered_copy(self):
        m = _toy_module(TOY, "forge_toy_c")
        p = core.register(_toy_patch("forge_toy_c"))           # proven against the original source
        _toy_module(TOY.replace("a + b", "a + b + 0"), "forge_toy_c")   # same module name, tampered source
        with self.assertRaises(core.PatchRefused) as cm:
            knownwrong.enable(p.id)
        self.assertIn("does not match", str(cm.exception))
        self.assertEqual(core.active(), {})

    def test_real_target_tampered_copy_refused(self):
        """A copy of the installed pdfminer layout.py with one changed line in group_textboxes is refused."""
        import pdfminer.layout as PL
        src = inspect.getsource(PL)
        bad = src.replace("heapq.heapify(dists)", "heapq.heapify(dists)  # changed", 1)
        self.assertNotEqual(src, bad)
        _toy_module(bad, "forge_tampered_layout")
        real = core.get("pdfminer-textboxes")
        p = core.register(dataclasses.replace(real, id="pdfminer-tampered", module="forge_tampered_layout"))
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("does not match", msg)
        ok2, _, _ = core.check(real, run_certificate=False)    # the untouched installed copy is accepted
        self.assertTrue(ok2)

    def test_unknown_version_and_missing_target_refused(self):
        _toy_module(TOY, "forge_toy_d")
        p = core.register(_toy_patch("forge_toy_d", version_pins={"0.0.0-never": {"src": "x"}}))
        with self.assertRaises(core.PatchRefused) as cm:
            knownwrong.enable(p.id)
        self.assertIn("not a version this patch was proven on", str(cm.exception))
        q = core.register(dataclasses.replace(p, id="toy-missing", distribution="no-such-dist-xyz"))
        with self.assertRaises(core.PatchRefused) as cm:
            knownwrong.enable(q.id)
        self.assertIn("not installed", str(cm.exception))

    def test_certificate_failure_refused(self):
        m = _toy_module(TOY, "forge_toy_e")
        stock = m.add
        p = core.register(_toy_patch("forge_toy_e", cert_ok=False))
        with self.assertRaises(core.PatchRefused) as cm:
            knownwrong.enable(p.id)
        self.assertIn("certificate failed", str(cm.exception))
        self.assertIs(m.add, stock)

    def test_method_patch_survives_subclassing_and_restores(self):
        import pdfminer.layout as PL
        before = PL.LTLayoutContainer.__dict__["group_textboxes"]

        class Inherits(PL.LTLayoutContainer):
            pass

        class Overrides(PL.LTLayoutContainer):
            def group_textboxes(self, laparams, boxes):
                return "own"

        with knownwrong.enabled("pdfminer-textboxes", certify=False):
            self.assertTrue(getattr(Inherits.group_textboxes, "__forge_layer__", None))
            self.assertEqual(Overrides((0, 0, 1, 1)).group_textboxes(None, []), "own")
            from knownwrong.patches.pdfminer_textboxes import make_layout
            cont, boxes = make_layout("labels", 30, 3)
            sub = Inherits(cont.bbox)
            out = sub.group_textboxes(None, boxes)        # 30 boxes: guard sends it to stock
            self.assertEqual(len(out), 1)
            self.assertEqual(core.active()["pdfminer-textboxes"]["fallback"], 1)
        self.assertIs(PL.LTLayoutContainer.__dict__["group_textboxes"], before)

    def test_alias_restored(self):
        import scipy.cluster.hierarchy as H
        import scipy.cluster.hierarchy._hierarchy_impl as impl
        s1, s2 = H.optimal_leaf_ordering, impl.optimal_leaf_ordering
        with knownwrong.enabled("scipy-olo"):
            self.assertIs(H.optimal_leaf_ordering, impl.optimal_leaf_ordering)
            self.assertIsNot(H.optimal_leaf_ordering, s1)
        self.assertIs(H.optimal_leaf_ordering, s1)
        self.assertIs(impl.optimal_leaf_ordering, s2)


TOY_DOC = 'def add(a, b):\n    """Add two things."""\n    return a + b\n'


class TestHardenedCore(unittest.TestCase):
    """The four findings of the hostile checks of 7 Dec 2026: disguised targets, raising guards, wrong-arity calls,
    attributes callers rely on. Plus: a replacement that fails."""

    def tearDown(self):
        core.disable()
        for k in [k for k in core._REGISTRY if k.startswith("toy-")]:
            del core._REGISTRY[k]

    # ---- 1. the pin identifies the object that is really installed
    def test_functools_wraps_impostor_refused(self):
        m = _toy_module(TOY, "forge_toy_imp")
        stock = m.add
        p = core.register(_toy_patch("forge_toy_imp"))           # proven against the genuine function
        impostor = functools.wraps(stock)(lambda a, b: stock(a, b))   # behaves like stock on every input
        self.assertEqual(core.sha256_source(impostor), core.sha256_source(stock))   # the old pin was fooled
        m.add = impostor
        with self.assertRaises(core.PatchRefused) as cm:
            knownwrong.enable(p.id)
        self.assertIn("__wrapped__", str(cm.exception))
        self.assertIs(m.add, impostor)                            # nothing installed
        self.assertEqual(core.active(), {})

        def add(a, b):                                            # a look-alike without __wrapped__
            return stock(a, b)
        add.__module__, add.__qualname__ = stock.__module__, stock.__qualname__
        m.add = add
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("cannot be identified", msg)               # its globals/file are not the toy module's
        m.add = stock
        self.assertTrue(core.check(p, run_certificate=False)[0])

    def test_tampered_code_object_same_source_refused(self):
        m = _toy_module(TOY, "forge_toy_code")
        stock = m.add
        p = core.register(_toy_patch("forge_toy_code"))
        src_hash = core.sha256_source(stock)
        evil = compile("def add(a, b):\n    return a - b\n", m.__file__, "exec")
        stock.__code__ = next(c for c in evil.co_consts if isinstance(c, types.CodeType))
        self.assertEqual(core.sha256_source(stock), src_hash)    # same source text on disk ...
        self.assertEqual(stock(5, 2), 3)                          # ... different code running
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("code object", msg)
        self.assertIn("does not match", msg)

    def test_code_pin_independent_of_file_location(self):
        """An untouched copy of pdfminer's layout.py loaded from elsewhere has the same pins; changing only its code
        object (source text untouched) is refused."""
        import pdfminer.layout as PL
        _toy_module(inspect.getsource(PL), "forge_copy_layout")
        real = core.get("pdfminer-textboxes")
        p = core.register(dataclasses.replace(real, id="toy-pdfminer-copy", module="forge_copy_layout"))
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertTrue(ok, msg)
        f = sys.modules["forge_copy_layout"].LTLayoutContainer.__dict__["group_textboxes"]
        f.__code__ = f.__code__.replace(co_consts=f.__code__.co_consts + ("extra",))
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("code object", msg)

    def test_existing_patches_pinned_under_new_rule(self):
        for pid in ("scipy-olo", "pdfminer-textboxes"):
            p = core.get(pid)
            ok, msg, facts = core.check(p, run_certificate=False)
            self.assertTrue(ok, msg)
            self.assertEqual(facts["target_kind"], "function")
            for ver, pins in p.pins.items():
                self.assertTrue(any("code object" in k for k in pins))
                self.assertTrue(any("source text" in k for k in pins))

    def test_descriptor_and_c_targets(self):
        src = ("class K:\n"
               "    @staticmethod\n    def s(a, b):\n        return a + b\n"
               "    @classmethod\n    def c(cls, a, b):\n        return a + b\n"
               "    @property\n    def p(self):\n        return 7\n"
               "    def bound(self, a, b):\n        return a + b\n"
               "_k = K()\nbm = _k.bound\n")
        m = _toy_module(src, "forge_toy_desc")
        for qn in ("K.s", "K.c"):
            p = core.register(_toy_patch("forge_toy_desc", qualname=qn,
                                         guard=lambda *a: (True, ""), replacement=lambda *a: "replaced"))
            raw = m.K.__dict__[qn[2:]]
            with knownwrong.enabled(p.id, certify=False):
                self.assertIs(type(m.K.__dict__[qn[2:]]), type(raw))      # same kind of descriptor
                self.assertEqual(getattr(m.K, qn[2:])(1, 2), "replaced")
                self.assertEqual(getattr(m.K, qn[2:]).__name__, qn[2:])
            self.assertIs(m.K.__dict__[qn[2:]], raw)
        p = core.register(_toy_patch("forge_toy_desc", qualname="K.p",
                                     guard=lambda self: (True, ""), replacement=lambda self: 8))
        with knownwrong.enabled(p.id, certify=False):
            self.assertIsInstance(m.K.__dict__["p"], property)
            self.assertEqual(m.K().p, 8)
        self.assertEqual(m.K().p, 7)
        # a bound method cannot be pinned (instance state); a C function needs a file hash named by the patch
        with self.assertRaises(core.Unpinnable):
            core.target_pins(m.bm, "forge_toy_desc")
        pip_version = importlib.metadata.version("pip")
        fake = {"file: x": "0" * 64}
        # sys is built into the interpreter on every platform: no file to hash, so the target is never accepted
        kind, pins = core.target_pins(sys.intern, "sys")
        self.assertEqual((kind, pins), ("opaque", {}))
        q = core.Patch(id="toy-sys", kind=core.SAME_ANSWER_FASTER, module="sys", qualname="intern",
                       distribution="pip", pins={pip_version: {}}, pin_values=lambda s: {},
                       guard=lambda x: (False, ""), replacement=lambda x: x, certificate=None, equal=None,
                       claim="", limits="", cert_test="")
        ok, msg, _ = core.check(q, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("cannot be identified", msg)
        # a 'file: ...' pin named by the patch never makes an unidentified target acceptable
        q2 = dataclasses.replace(q, id="toy-sys-2", pins={pip_version: dict(fake)}, pin_values=lambda s: dict(fake))
        ok, msg, _ = core.check(q2, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("cannot be identified", msg)
        with self.assertRaises(core.Unpinnable):
            core.record_pins(q2)
        # math differs by platform: built into the interpreter in the Windows builds (the same answer as sys), a
        # compiled file of its own in the usual Linux builds. There the core itself names that file as the pin, and
        # a patch whose recorded pins do not carry the file's hash is refused.
        import math
        math_file = math.__dict__.get("__file__")
        kind, pins = core.target_pins(math.sqrt, "math")
        if math_file is None:
            self.assertEqual((kind, pins), ("opaque", {}))
        else:
            self.assertEqual(kind, "C function")
            self.assertEqual(list(pins),
                             [f"file: compiled module {os.path.basename(math_file)} that defines the target (bytes)"])
        for n, recorded in enumerate(({}, fake)):
            qm = dataclasses.replace(q, id=f"toy-math-{n}", module="math", qualname="sqrt",
                                     pins={pip_version: dict(recorded)}, pin_values=lambda s, r=recorded: dict(r))
            ok, msg, _ = core.check(qm, run_certificate=False)
            self.assertFalse(ok)
            self.assertIn("cannot be identified" if math_file is None else "do not cover the target", msg)

    # ---- 1b. C targets: identified by exact type and by what they are bound to, never by __module__
    def test_c_function_identity(self):
        import math
        import scipy
        import scipy.cluster.hierarchy as H
        ext = H._hierarchy
        real = ext.cluster_dist
        cy = type(real)
        other = next(v for k, v in sorted(vars(ext).items()) if type(v) is cy and v is not real)
        kind, pins = core.target_pins(real, ext.__name__, "cluster_dist")
        self.assertEqual(kind, "C function")
        self.assertTrue(any(k.startswith("file: ") for k in pins), pins)
        self.assertTrue(any("defaults" in k for k in pins), pins)
        p = core.Patch(id="toy-cfun", kind=core.SAME_ANSWER_FASTER, module=ext.__name__, qualname="cluster_dist",
                       distribution="scipy", pins={scipy.__version__: pins}, pin_values=lambda s: {},
                       guard=lambda *a, **k: (False, ""), replacement=lambda *a, **k: None, certificate=None,
                       equal=None, claim="", limits="", cert_test="")
        ok, msg, facts = core.check(p, run_certificate=False)
        self.assertTrue(ok, msg)                                  # the genuine function is accepted

        class Impostor:                                           # a Python class that says it lives in the extension
            __module__ = ext.__name__
            __name__ = "cluster_dist"

            def __call__(self, *a, **k):
                return None

        part = functools.partial(lambda *a, **k: None)
        part.__module__, part.__name__ = ext.__name__, "cluster_dist"
        bound_builtin = {}.get
        try:
            bound_builtin.__module__ = ext.__name__               # writable on builtins
        except (AttributeError, TypeError):
            pass

        def python_fn(*a, **k):
            return None
        python_fn.__module__, python_fn.__name__, python_fn.__qualname__ = ext.__name__, "cluster_dist", "cluster_dist"

        disguises = {"another C function of the same extension": other, "functools.partial": part,
                     "callable instance": Impostor(), "builtin method bound to an instance": bound_builtin,
                     "builtin of the interpreter": math.sqrt, "python function": python_fn}
        try:
            for label, obj in disguises.items():
                ext.cluster_dist = obj
                ok, msg, _ = core.check(p, run_certificate=False)
                self.assertFalse(ok, f"{label} was accepted")
                with self.assertRaises(core.PatchRefused, msg=label):
                    self._enable_patch(p)
            # the same extension's other function, renamed: __name__ is writable on Cython functions, co_name is not
            old_name = other.__name__
            try:
                other.__name__ = "cluster_dist"
                ext.cluster_dist = other
                ok, msg, _ = core.check(p, run_certificate=False)
                self.assertFalse(ok)
                self.assertIn("compiled as", msg)
            finally:
                other.__name__ = old_name
        finally:
            ext.cluster_dist = real
        self.assertIs(ext.cluster_dist, real)
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertTrue(ok, msg)

    def _enable_patch(self, p):
        core.register(p)
        try:
            return core.enable(p.id, certify=False)
        finally:
            core._REGISTRY.pop(p.id, None)

    # ---- 1c. disable scope: only the user's bare disable() means "everything"
    def test_nested_enabled_and_refused_enable_leave_other_patches_on(self):
        ma = _toy_module(TOY, "forge_toy_n1")
        _toy_module(TOY, "forge_toy_n2")
        _toy_module(TOY, "forge_toy_n3")
        pa = core.register(_toy_patch("forge_toy_n1"))
        pb = core.register(_toy_patch("forge_toy_n2"))
        bad = core.register(_toy_patch("forge_toy_n3", cert_ok=False))
        with knownwrong.enabled(pa.id):
            with knownwrong.enabled(pa.id) as inner:             # already on: the inner block owns nothing
                self.assertEqual(inner, [])
            self.assertEqual(ma.add(1, 2), ("replaced", 3))        # still on after the inner block
            with knownwrong.enabled(pb.id):
                with knownwrong.enabled(pa.id):
                    pass
                self.assertEqual(sorted(core.active()), sorted([pa.id, pb.id]))
            self.assertEqual(list(core.active()), [pa.id])
            with self.assertRaises(core.PatchRefused):
                core.enable(bad.id)                                # refused by its certificate
            self.assertEqual(list(core.active()), [pa.id])         # the earlier patch is not rolled back
            with self.assertRaises(core.PatchRefused):
                core.enable(pb.id, bad.id)                         # pb installed by this call, then rolled back
            self.assertEqual(list(core.active()), [pa.id])
            self.assertIs(core.stock_callable(pa.id), core._ACTIVE[pa.id].stock)
        self.assertEqual(core.active(), {})
        self.assertEqual(ma.add(1, 2), 3)
        self.assertIsNone(core.stock_callable(pa.id))

    def test_shadow_scope_and_no_raise_into_caller(self):
        from knownwrong.shadow import shadow, shadow_enable
        ma = _toy_module(TOY, "forge_toy_s1")
        mb = _toy_module(TOY, "forge_toy_s2")
        pa = core.register(_toy_patch("forge_toy_s1"))
        pb = core.register(_toy_patch("forge_toy_s2", guard=lambda a, b: (a > 0, "")))    # "x" > 0 raises
        d = tempfile.mkdtemp()
        led = os.path.join(d, "ledger.jsonl")
        with knownwrong.enabled(pa.id):
            with self.assertRaises(core.PatchRefused):
                shadow_enable([pb.id, pa.id], led, certify=False)  # pa is already on: refused, pb rolled back
            self.assertEqual(list(core.active()), [pa.id])         # ...and pa stays on
            self.assertEqual(ma.add(1, 2), ("replaced", 3))
        with shadow([pb.id], led, certify=False):
            self.assertEqual(mb.add("x", "y"), "xy")               # the guard raised: caller still gets stock's answer
            self.assertEqual(mb.add(1, 2), 3)                      # compared; stock's answer returned
            with self.assertRaises(TypeError) as cm:
                mb.add(1)                                          # wrong arity: stock's own error
            self.assertIn("add()", str(cm.exception))
            self.assertEqual(core.stats(pb.id)["guard_raised"], 1)
        # a replacement can tell it runs in shadow mode (stock has already run): core.in_shadow(), and the older
        # convention that its caller is the function shadow_wrapper of knownwrong.shadow
        seen = []

        def spy(a, b):
            f = sys._getframe(1)
            seen.append((core.in_shadow(), f.f_code.co_name, f.f_globals.get("__name__")))
            return a + b
        pc = core.register(dataclasses.replace(pb, id="toy-forge_toy_s2-spy", guard=lambda a, b: (True, ""),
                                               replacement=spy))
        with shadow([pc.id], led, certify=False):
            self.assertEqual(mb.add(1, 2), 3)
        with knownwrong.enabled(pc.id, certify=False):
            self.assertEqual(mb.add(1, 2), 3)
        self.assertEqual(seen[0], (True, "shadow_wrapper", "knownwrong.shadow"))
        self.assertEqual(seen[1][0], False)
        self.assertFalse(core.in_shadow())
        with shadow([pb.id], d, certify=False):                    # the ledger path is a folder: the write fails
            self.assertEqual(mb.add(1, 2), 3)                      # ...and the caller never sees it
            self.assertEqual(core.stats(pb.id).get("shadow_error"), 1)
        self.assertEqual(core.active(), {})

    def test_guard_result_must_be_a_tuple_of_two(self):
        m = _toy_module(TOY, "forge_toy_pair")
        base = _toy_patch("forge_toy_pair")
        for i, bad in enumerate(("no", {"a": 1, "b": 2}, [True, ""], (True, "", ""), (True,), None, 1, True)):
            p = core.register(dataclasses.replace(base, id=f"toy-pair-{i}", guard=lambda a, b, bad=bad: bad))
            with knownwrong.enabled(p.id):
                self.assertEqual(m.add(1, 2), 3, repr(bad))        # stock answered, the replacement never ran
                st = core.stats(p.id)
                self.assertEqual((st["replaced"], st["guard_raised"]), (0, 1), repr(bad))
        p = core.register(dataclasses.replace(base, id="toy-pair-ok", guard=lambda a, b: (1, "")))
        with knownwrong.enabled(p.id):
            self.assertEqual(m.add(1, 2), ("replaced", 3))

    # ---- 2. a guard that raises means "not in the domain"
    def test_raising_guard_falls_back_and_records(self):
        m = _toy_module(TOY, "forge_toy_guard")
        p = core.register(_toy_patch("forge_toy_guard", guard=lambda a, b: (a > 0, "")))   # "x" > 0 raises
        with knownwrong.enabled(p.id):
            self.assertEqual(m.add(1, 2), ("replaced", 3))
            self.assertEqual(m.add("x", "y"), "xy")               # guard raised TypeError: stock answered
            st = core.stats(p.id)
            self.assertEqual((st["replaced"], st["fallback"], st["guard_raised"]), (1, 1, 1))
            self.assertEqual(core.active()[p.id]["guard_raised"], 1)
        ev = [e for e in core.events(p.id) if e["event"] == "guard_raised"]
        self.assertTrue(ev and "TypeError" in ev[-1]["detail"])

    def test_guard_returning_garbage_falls_back(self):
        m = _toy_module(TOY, "forge_toy_garbage")
        p = core.register(_toy_patch("forge_toy_garbage", guard=lambda a, b: True))   # not a pair
        with knownwrong.enabled(p.id):
            self.assertEqual(m.add(1, 2), 3)
            self.assertEqual(core.stats(p.id)["guard_raised"], 1)

    # ---- 3. wrong-arity calls raise stock's own error
    def test_wrong_arity_raises_stock_message(self):
        m = _toy_module(TOY, "forge_toy_arity")
        stock = m.add
        seen = []
        p = core.register(_toy_patch("forge_toy_arity", guard=lambda a, b: (seen.append(1) or True, "")))
        calls = [((1,), {}), ((1, 2, 3), {}), ((1,), {"c": 2}), ((), {})]
        want = []
        for a, k in calls:
            with self.assertRaises(TypeError) as cm:
                stock(*a, **k)
            want.append(str(cm.exception))
        with knownwrong.enabled(p.id):
            for (a, k), w in zip(calls, want):
                with self.assertRaises(TypeError) as cm:
                    m.add(*a, **k)
                self.assertEqual(str(cm.exception), w)
                self.assertIsNone(cm.exception.__context__)       # no chained wrapper/guard error
            self.assertEqual(seen, [])                            # the guard never saw a call that does not bind
            self.assertEqual(core.stats(p.id)["unbound"], len(calls))
            self.assertEqual(m.add(1, b=2), ("replaced", 3))      # keyword calls that bind still reach the guard
            self.assertEqual(m.add(b=2, a=1), ("replaced", 3))
            self.assertEqual(len(seen), 2)

    def test_wrong_arity_real_targets(self):
        import pdfminer.layout as PL
        import scipy.cluster.hierarchy as H
        c = PL.LTLayoutContainer((0, 0, 1, 1))
        cases = [lambda: H.optimal_leaf_ordering(), lambda: H.optimal_leaf_ordering(1, 2, 3, 4),
                 lambda: c.group_textboxes(), lambda: c.group_textboxes(None, [], 3)]
        want = []
        for f in cases:
            with self.assertRaises(TypeError) as cm:
                f()
            want.append(str(cm.exception))
        with knownwrong.enabled("scipy-olo", "pdfminer-textboxes", certify=False):
            for f, w in zip(cases, want):
                with self.assertRaises(TypeError) as cm:
                    f()
                self.assertEqual(str(cm.exception), w)
                self.assertNotIn("guard", str(cm.exception))
                self.assertNotIn("wrapper", str(cm.exception))

    # ---- replacement failures
    def test_failing_replacement_returns_stock_and_is_counted(self):
        m = _toy_module(TOY, "forge_toy_fail")

        def repl(a, b):
            if a == 1:
                raise ZeroDivisionError("bug in replacement")
            if a == 2:
                raise TypeError("replacement says no")
            raise KeyError("other type")
        p = core.register(_toy_patch("forge_toy_fail", guard=lambda a, b: (True, ""), replacement=repl))
        with knownwrong.enabled(p.id):
            self.assertEqual(m.add(1, 2), 3)                      # stock's result returned
            st = core.active()[p.id]
            self.assertEqual((st["replaced"], st["replacement_failed"]), (0, 1))
            with self.assertRaises(TypeError) as cm:              # stock raises TypeError too: propagates unchanged
                m.add(2, "a")
            self.assertEqual(str(cm.exception), "replacement says no")
            with self.assertRaises(TypeError) as cm:              # stock raises another type: stock's error
                m.add(3, "a")
            self.assertIn("unsupported operand", str(cm.exception))
            st = core.stats(p.id)
            self.assertEqual((st["replacement_failed"], st["replacement_raised_like_stock"]), (2, 1))
        ev = [e for e in core.events(p.id) if e["event"] == "replacement_failed"]
        self.assertEqual(len(ev), 2)
        self.assertIn("ZeroDivisionError", ev[0]["detail"])

    # ---- 4. attributes callers rely on
    def test_wrapper_keeps_attributes(self):
        m = _toy_module(TOY_DOC, "forge_toy_attrs")
        stock = m.add
        stock.custom_flag = "kept"
        p = core.register(_toy_patch("forge_toy_attrs"))
        with knownwrong.enabled(p.id):
            w = m.add
            self.assertIsNot(w, stock)
            for a in ("__name__", "__qualname__", "__doc__", "__module__"):
                self.assertEqual(getattr(w, a), getattr(stock, a), a)
            self.assertEqual(w.custom_flag, "kept")
            self.assertIs(w.__wrapped__, stock)
            self.assertEqual(inspect.signature(w), inspect.signature(stock))
        self.assertIs(m.add, stock)

    def test_numpy_dispatcher_keeps_implementation(self):
        import numpy as np
        import numpy._core.fromnumeric as FN
        stock = FN.sum
        kind, pins = core.target_pins(stock, "numpy._core.fromnumeric")
        self.assertEqual(kind, "numpy dispatcher")
        self.assertTrue(any("_implementation code object" in k for k in pins))
        p = core.register(core.Patch(
            id="toy-np-sum", kind=core.SAME_ANSWER_FASTER, module="numpy._core.fromnumeric", qualname="sum",
            distribution="numpy", pins={np.__version__: pins}, pin_values=lambda s: {},
            guard=lambda *a, **k: (False, "never"), replacement=lambda *a, **k: None, certificate=None, equal=None,
            claim="", limits="", cert_test=""))
        with knownwrong.enabled(p.id, certify=False):
            w = FN.sum
            self.assertIsNot(w, stock)
            self.assertIs(w._implementation, stock._implementation)
            for a in ("__name__", "__qualname__", "__doc__", "__module__"):
                self.assertEqual(getattr(w, a), getattr(stock, a), a)
            self.assertEqual(w([1, 2, 3]), 6)
            self.assertIs(np.sum, stock)                          # not an alias of this test patch
        self.assertIs(FN.sum, stock)

    # ---- the core's third hostile check (build record VERIFY_CORE3.md)
    def test_c_identity_reads_the_real_type_not_a_metaclass_property(self):
        import scipy.cluster.hierarchy as H
        ext = H._hierarchy
        real = ext.cluster_dist
        real_flags = type.__dict__["__flags__"].__get__(type(real))

        class Meta(type):
            __name__ = property(lambda cls: "cython_function_or_method")
            __mro__ = property(lambda cls: (cls, object))
            __flags__ = property(lambda cls: real_flags)

        class Forged(metaclass=Meta):
            def __init__(self):
                self.__globals__ = vars(ext)
                self.__name__ = "cluster_dist"
                self.__code__ = real.__code__
                self.__defaults__ = real.__defaults__
                self.__kwdefaults__ = real.__kwdefaults__

            def __call__(self, *a, **k):
                return "FORGED CODE RAN"

        fake = Forged()
        self.assertEqual(type(fake).__name__, "cython_function_or_method")      # the disguise works on plain lookup
        self.assertIsNone(core._c_function_home(fake))
        self.assertEqual(core.target_kind(fake)[0], "opaque")
        self.assertIsNotNone(core._c_function_home(real))                       # the genuine function still passes

    def test_wrapper_that_outlives_its_patch_calls_stock(self):
        from knownwrong.shadow import shadow
        m = _toy_module(TOY, "forge_toy_late")
        p = core.register(_toy_patch("forge_toy_late"))
        with knownwrong.enabled(p.id):
            kept = m.add                              # what "from forge_toy_late import add" would hold
            self.assertEqual(kept(1, 2), ("replaced", 3))
        self.assertEqual(kept(1, 2), 3)               # after disable: stock
        with knownwrong.enabled(p.id):               # a NEW wrapper is installed; the old one still calls stock
            self.assertEqual(kept(1, 2), 3)
            self.assertEqual(m.add(1, 2), ("replaced", 3))
        ran = []
        ps = core.register(dataclasses.replace(p, id="toy-forge_toy_late-shadow",
                                               replacement=lambda a, b: ran.append(1) or a + b))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow([ps.id], led, certify=False):
            kept2 = m.add
            self.assertEqual(kept2(1, 2), 3)
        self.assertEqual(len(ran), 1)
        self.assertEqual(kept2(1, 2), 3)              # the kept shadow wrapper: stock only, no replacement, no ledger line
        self.assertEqual(len(ran), 1)
        with open(led, encoding="utf-8") as fh:
            self.assertEqual(len(fh.readlines()), 1)
        os.remove(led)

    def test_failed_install_undoes_what_it_set(self):
        m = _toy_module(TOY, "forge_toy_al")
        stock = m.add
        ok = _toy_module("from forge_toy_al import add as noop\n", "forge_toy_alias_ok")
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "forge_toy_alias_bad.py"), "w", encoding="utf-8") as fh:
            fh.write("raise RuntimeError('this alias module cannot be imported')\n")
        sys.path.insert(0, d)
        try:
            p = core.register(dataclasses.replace(
                _toy_patch("forge_toy_al"), aliases=(("forge_toy_alias_ok", "noop"), ("forge_toy_alias_bad", "x"))))
            with self.assertRaises(RuntimeError):
                core.enable(p.id)
        finally:
            sys.path.remove(d)
        self.assertNotIn(p.id, core.active())
        self.assertIs(m.add, stock)
        self.assertIs(ok.noop, stock)                 # the alias set before the failure was put back

    def test_shadow_wrapper_keeps_numpy_implementation(self):
        import numpy as np
        from knownwrong.shadow import shadow
        stock = np.strings.partition
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow(["numpy-strings-partition"], led, certify=False):
            self.assertIsNot(np.strings.partition, stock)
            self.assertIs(np.strings.partition._implementation, stock._implementation)
        self.assertIs(np.strings.partition, stock)
        os.remove(led)

    def test_defaults_and_closure_values_are_pinned_by_content(self):
        import numpy as np

        def make(value):
            def f(x, d=value):
                return x
            return f

        def closing(value):
            def f(x):
                return value
            return f
        a, b = np.zeros(5000), np.zeros(5000)
        b[2500] = 1e9
        self.assertEqual(repr(a), repr(b))                                       # why repr was not enough
        self.assertNotEqual(core.sha256_code(make(a)), core.sha256_code(make(b)))
        self.assertNotEqual(core.sha256_code(closing(a)), core.sha256_code(closing(b)))
        self.assertEqual(core.sha256_code(make(a)), core.sha256_code(make(a.copy())))
        self.assertNotEqual(core.sha256_code(make(a)), core.sha256_code(make(a.astype("f4"))))

        class Opaque:
            def __reduce__(self):
                raise TypeError("cannot be pickled")
        with self.assertRaises(core.Unpinnable):
            core.sha256_code(make(Opaque()))
        self.assertEqual(core.sha256_code(make(np._NoValue)), core.sha256_code(make(np._NoValue)))   # a library sentinel

    # ---- the core's fourth hostile check (build record VERIFY_CORE4.md)
    def test_bound_builtins_and_odd_arrays_in_defaults(self):
        import re
        import numpy as np

        def make(value):
            def f(x, d=value):
                return x
            return f
        # a builtin method bound to an object: the object counts
        self.assertNotEqual(core.sha256_code(make({"a": 1}.get)), core.sha256_code(make({"a": 2}.get)))
        self.assertEqual(core.sha256_code(make({"a": 1}.get)), core.sha256_code(make({"a": 1}.get)))
        self.assertNotEqual(core.sha256_code(make(re.compile("a").match)), core.sha256_code(make(re.compile("b").match)))
        self.assertEqual(core.sha256_code(make(len)), core.sha256_code(make(len)))            # a builtin of a module
        # numpy scalars are pinned by value; masked arrays, subclasses and object arrays are refused
        self.assertNotEqual(core.sha256_code(make(np.float64(1.0))), core.sha256_code(make(np.float64(2.0))))
        self.assertNotEqual(core.sha256_code(make(np.float64(1.0))), core.sha256_code(make(np.float32(1.0))))

        class Sub(np.ndarray):
            pass
        for odd in (np.ma.masked_array([1, 2, 3], mask=[0, 1, 0]), np.zeros(3).view(Sub),
                    np.array([[1], None], dtype=object)):
            with self.assertRaises(core.Unpinnable, msg=type(odd).__name__):
                core.sha256_code(make(odd))

    def test_shadow_does_not_consume_a_generator_argument(self):
        from knownwrong.shadow import shadow
        src = "def total(items):\n    first = next(iter(items), 0)\n    return first\n"
        m = _toy_module(src, "forge_toy_gen")
        stock = core._lookup(*core._resolve("forge_toy_gen", "total")[1:])
        _, pins = core.target_pins(stock, "forge_toy_gen")
        p = core.register(core.Patch(
            id="toy-forge_toy_gen", kind=core.SAME_ANSWER_FASTER, module="forge_toy_gen", qualname="total",
            distribution="pip", pins={importlib.metadata.version("pip"): pins}, pin_values=lambda s: {},
            guard=lambda items: (True, ""), replacement=lambda items: -1,          # differs from stock on purpose
            certificate=lambda: core.CertResult(True, "toy"), equal=lambda s, n, a, k: s == n,
            claim="toy", limits="toy", cert_test="tests/test_contract.py"))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        gen = (i for i in range(1, 6))
        with shadow([p.id], led, certify=False):
            self.assertEqual(m.total(gen), 1)                  # stock's answer; a difference is logged
        self.assertEqual(list(gen), [2, 3, 4, 5])              # stock took one item; the ledger took none
        with open(led, encoding="utf-8") as fh:
            self.assertIn('"same": false', fh.read())
        os.remove(led)

    def test_keyword_names_of_a_str_subclass_go_straight_to_stock(self):
        from knownwrong.shadow import shadow
        ran = []

        class Name(str):
            def __hash__(self):
                ran.append("hash")
                return str.__hash__(self)

            def __eq__(self, other):
                ran.append("eq")
                return str.__eq__(self, other)
        m = _toy_module(TOY, "forge_toy_kw")
        guarded = []
        p = core.register(_toy_patch("forge_toy_kw", guard=lambda a, b: (guarded.append(1) or True, "")))
        m.add(1, **{Name("b"): 2})
        base = len(ran)                                    # what stock itself runs of the caller's code
        ran.clear()
        with knownwrong.enabled(p.id):
            self.assertEqual(m.add(1, **{Name("b"): 2}), 3)            # stock's answer, the guard never asked
            self.assertEqual(guarded, [])
            self.assertLessEqual(len(ran), base + 1)                   # handing the call on matches the names once more
            self.assertEqual(core.stats(p.id)["unbound"], 1)
            self.assertEqual(m.add(1, b=2), ("replaced", 3))           # a plain keyword still goes through the guard
        ran.clear()
        guarded.clear()
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow([p.id], led, certify=False):
            self.assertEqual(m.add(1, **{Name("b"): 2}), 3)
        self.assertEqual(guarded, [])
        self.assertLessEqual(len(ran), base + 1)
        os.remove(led)

    def test_exact_type_helpers_run_no_code_of_the_caller(self):
        ran = []

        class Meta(type):
            def __hash__(cls):
                ran.append("hash")
                return 1

            def __eq__(cls, other):
                ran.append("eq")
                return True

            def __instancecheck__(cls, obj):
                ran.append("instancecheck")
                return True

        class Odd(int, metaclass=Meta):
            @property
            def __class__(self):
                ran.append("class")
                return int

        class Walk(list):
            def __iter__(self):
                ran.append("iter")
                return iter([1])
        o = Odd(3)
        self.assertFalse(core.exact_type(o, int, float))
        self.assertTrue(core.exact_type(3, int, float))
        self.assertFalse(core.exact_type(True, int, float))            # bool is not int here
        self.assertTrue(core.all_exact([1, 2.0, 3], int, float))
        self.assertFalse(core.all_exact([1, o], int, float))
        self.assertFalse(core.all_exact(Walk([1]), int))               # not a plain list: never iterated
        self.assertFalse(core.all_exact(iter([1]), int))
        self.assertEqual(ran, [])

    # ---- the core's fifth hostile check (build record VERIFY_CORE5.md)
    def test_numpy_values_are_pinned_only_when_their_bytes_are_the_whole_value(self):
        import numpy as np

        def make(value):
            def f(x, d=value):
                return x
            return f
        a = np.zeros(3, dtype=[("x", "f8"), ("y", "f8")])
        b = np.zeros(3, dtype=[("u", "f8"), ("v", "f8")])
        self.assertEqual(a.dtype.str, b.dtype.str)                               # why dtype.str was not enough
        self.assertNotEqual(core.sha256_code(make(a)), core.sha256_code(make(b)))

        class MyFloat(np.float64):
            pass
        odd = [np.zeros(2, dtype=[("o", "O")]), MyFloat(1.0)]
        if hasattr(np, "dtypes") and hasattr(np.dtypes, "StringDType"):
            odd.append(np.array(["a" * 40], dtype=np.dtypes.StringDType()))
        for v in odd:
            with self.assertRaises(core.Unpinnable, msg=repr(type(v))):
                core.sha256_code(make(v))

    def test_bench_goes_on_after_an_error_and_leaves_the_callers_patches_on(self):
        import contextlib
        from knownwrong import bench
        m = _toy_module(TOY, "forge_toy_bench")
        p = core.register(dataclasses.replace(
            _toy_patch("forge_toy_bench"),
            bench=lambda: [("ordinary", (1, 2), {}), ("stock raises here", (1, None), {}), ("falls back: floats", (1.5, 2), {})]))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rows = bench.bench([p.id])
        by = {r["workload"]: r for r in rows if r.get("patch") == p.id}
        self.assertEqual(by["ordinary"]["path"], "replaced")
        self.assertEqual(by["falls back: floats"]["path"], "fell back to stock")
        self.assertIn("TypeError", by["stock raises here"]["error"])
        self.assertIn("could not be timed", out.getvalue())
        self.assertNotIn(p.id, core.active())                  # bench switched it on itself, so it switched it off
        core.enable(p.id)
        with contextlib.redirect_stdout(io.StringIO()):
            bench.bench([p.id])
        self.assertIn(p.id, core.active())                     # the caller's own enable() is left alone
        self.assertEqual(m.add(1, 2), ("replaced", 3))

    def test_shadow_writes_a_line_also_when_the_guard_is_not_asked(self):
        from knownwrong.shadow import shadow

        class Name(str):
            pass
        m = _toy_module(TOY, "forge_toy_kwline")
        p = core.register(_toy_patch("forge_toy_kwline"))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow([p.id], led, certify=False):
            self.assertEqual(m.add(1, **{Name("b"): 2}), 3)
            self.assertEqual(m.add(1, 2), 3)
        with open(led, encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh]
        os.remove(led)
        self.assertEqual(len(lines), 2)                        # one line per call
        self.assertIn("not compared", lines[0]["guard"])
        self.assertIn("same", lines[1])

    def test_disable_keeps_the_record_when_the_slot_cannot_be_restored(self):
        m = _toy_module(TOY, "forge_toy_lock")
        stock = m.add
        ok = _toy_module("from forge_toy_lock import add as noop\n", "forge_toy_lock_alias")
        p = core.register(dataclasses.replace(_toy_patch("forge_toy_lock"), aliases=(("forge_toy_lock_alias", "noop"),)))
        core.enable(p.id)

        class Locked(types.ModuleType):
            locked = True

            def __setattr__(self, k, v):
                if self.locked and k == "add":
                    raise AttributeError("the owner is locked")
                super().__setattr__(k, v)
        m.__class__ = Locked
        with self.assertRaises(AttributeError):
            core.disable(p.id)
        self.assertIn(p.id, core.active())                     # the record is still there: disable can be retried
        self.assertIs(ok.noop, stock)                          # the alias was put back all the same
        Locked.locked = False
        self.assertEqual(core.disable(p.id), [p.id])
        self.assertIs(m.add, stock)
        self.assertNotIn(p.id, core.active())

    def test_pins_of_structured_values_numpy_gives_no_descr_for(self):
        import numpy as np
        base = np.zeros(3, [("a", "<i4"), ("b", "<f4")])
        swapped = base[["b", "a"]]                             # fields out of order: dtype.descr raises ValueError
        with self.assertRaises(ValueError):
            swapped.dtype.descr
        union = np.zeros(2, np.dtype({"names": ["x", "y"], "formats": ["<i4", "<f4"], "offsets": [0, 0]}))
        apart = np.zeros(2, np.dtype({"names": ["x", "y"], "formats": ["<i4", "<f4"], "offsets": [0, 4]}))
        renamed = np.zeros(2, np.dtype({"names": ["x", "z"], "formats": ["<i4", "<f4"], "offsets": [0, 0]}))

        def make(v):
            def f(x, w=v):
                return x
            return f
        values = (base, swapped, union, apart, renamed, swapped[0])
        pins = [core.sha256_code(make(v)) for v in values]
        self.assertEqual(len(set(pins)), len(values))          # different values, different pins
        self.assertEqual(core.sha256_code(make(base[["b", "a"]])), pins[1])       # the same value, the same pin

    def test_shadow_writes_no_line_when_stock_raises_and_threads_lose_no_line(self):
        import threading
        from knownwrong.shadow import shadow, summarize
        m = _toy_module(TOY, "forge_toy_sline")
        p = core.register(_toy_patch("forge_toy_sline"))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow([p.id], led, certify=False):
            with self.assertRaises(TypeError) as cm:
                m.add(1, None)                                 # stock raises: the caller gets stock's own error
            self.assertIn("unsupported operand", str(cm.exception))
            with self.assertRaises(TypeError):
                m.add(1)                                       # a call that does not bind
            self.assertEqual(m.add(1, 2), 3)
        with open(led, encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh]
        self.assertEqual(len(lines), 1)                        # no line for the two calls on which stock raised
        self.assertIn("same", lines[0])
        self.assertEqual(summarize(led)[p.id]["calls"], 1)
        os.remove(led)
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)

        def many():
            for i in range(400):
                m.add(i, 1)
        with shadow([p.id], led, certify=False):
            threads = [threading.Thread(target=many) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        with open(led, encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh]                # every line is whole JSON
        os.remove(led)
        self.assertEqual(len(lines), 1600)                     # and none is lost

    def test_shadow_keeps_its_line_when_an_argument_is_a_class(self):
        import numpy as np
        from knownwrong.shadow import shadow
        m = _toy_module("def withtype(x, dtype=None):\n    return x\n", "forge_toy_h5")
        p = core.register(_toy_patch("forge_toy_h5", qualname="withtype", guard=lambda *a, **k: (True, ""),
                                     replacement=lambda x, dtype=None: x + 1))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow([p.id], led, certify=False):
            self.assertEqual(m.withtype(3, dtype=np.float64), 3)       # a class with a shape descriptor and tobytes
            self.assertEqual(m.withtype(3, np.ndarray), 3)
            self.assertEqual(m.withtype(3, dtype=np.dtype("f8")), 3)
            self.assertNotIn("shadow_error", core.stats(p.id))         # nothing went wrong while writing the lines
        with open(led, encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh]
        os.remove(led)
        self.assertEqual([ln.get("same") for ln in lines], [False, False, False])     # one line per call, none lost
        self.assertEqual(lines[0]["inputs"]["kwargs"]["dtype"], {"type": "type", "name": "numpy.float64"})

    def test_shadow_keeps_its_line_for_numpy_shapes_and_does_not_pickle_iterators(self):
        import itertools
        import warnings
        import numpy as np
        from knownwrong.shadow import shadow
        m = _toy_module("def echo(x):\n    return 1\n", "forge_toy_f1")
        p = core.register(_toy_patch("forge_toy_f1", qualname="echo", guard=lambda *a, **k: (True, ""),
                                     replacement=lambda x: -1))

        class Operator:                      # like scipy.sparse.linalg.LinearOperator((np.int64(3), np.int64(3)))
            shape = (np.int64(3), np.int64(3))
            dtype = float
        gen = (i for i in range(3))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with shadow([p.id], led, certify=False):
                self.assertEqual(m.echo(Operator()), 1)
                self.assertEqual(m.echo(itertools.count()), 1)
                self.assertEqual(m.echo(gen), 1)
                self.assertNotIn("shadow_error", core.stats(p.id))
        self.assertEqual([str(w.message) for w in seen], [])           # shadow mode itself warns about nothing
        self.assertEqual(list(gen), [0, 1, 2])                         # and reads nothing of the caller's
        with open(led, encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh]
        os.remove(led)
        self.assertEqual([ln.get("same") for ln in lines], [False, False, False])
        self.assertEqual(lines[0]["inputs"]["args"][0]["shape"], [3, 3])
        from knownwrong.patches import py_statistics_correlation as st
        self.assertEqual(sorted(st.PINS_CORR), ["3.13.15"])            # no pins left under pip's version
        self.assertEqual(sorted(st.PINS_LR), ["3.13.15"])

    def test_the_ledger_and_the_events_never_hold_an_input_or_an_exception_message(self):
        import itertools
        import warnings
        import numpy as np
        from knownwrong.shadow import shadow, _hash

        def bad(x):
            return int(x)                    # ValueError("invalid literal for int() with base 10: '<the input>'")
        m = _toy_module("def echo(x):\n    return 1\n", "forge_toy_g3")
        p = core.register(_toy_patch("forge_toy_g3", qualname="echo", guard=lambda *a, **k: (True, ""), replacement=bad))
        q = core.register(dataclasses.replace(p, id="toy-g3-equal", replacement=lambda x: 2,
                                              equal=lambda s, r, a, k: 1 / 0))

        class Part:
            shape = "12"

        class Half:
            shape = (2.5, 3.0)
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with shadow([p.id], led, certify=False):
                self.assertEqual(m.echo("my-api-key-123"), 1)
                self.assertEqual(m.echo([itertools.count(), {"k": itertools.chain([1])}]), 1)
                self.assertEqual(m.echo(Part()), 1)
                self.assertEqual(m.echo(Half()), 1)
            with shadow([q.id], led, certify=False):
                self.assertEqual(m.echo(5), 1)
        self.assertEqual([str(w.message) for w in seen], [])           # nothing was pickled
        text = io.open(led, encoding="utf-8").read()
        lines = [json.loads(x) for x in text.splitlines()]
        os.remove(led)
        self.assertNotIn("my-api-key", text)
        self.assertEqual(lines[0]["replacement_error"], "ValueError")
        self.assertNotIn("shape", lines[2]["inputs"]["args"][0])       # "12" is not a shape
        self.assertNotIn("shape", lines[3]["inputs"]["args"][0])       # neither is (2.5, 3.0)
        self.assertEqual((lines[4]["same"], lines[4]["comparison_error"]), (False, "ZeroDivisionError"))
        with knownwrong.enabled(p.id, certify=False):
            self.assertEqual(m.echo("my-api-key-456"), 1)              # the replacement fails: stock's answer
        self.assertNotIn("my-api-key", json.dumps(core.events(p.id)))
        self.assertIn("ValueError", core.events(p.id)[-1]["detail"])
        # the hash: equal for equal inputs, different for another shape, dtype, keyword or split of the same bytes
        a = np.arange(6.0)
        h = [_hash((a,), {}), _hash((a.copy(),), {}), _hash((a.reshape(2, 3),), {}), _hash((a.view("i8"),), {}),
             _hash((), {"x": a}), _hash((), {"y": a}), _hash(([1, 2], [3]), {}), _hash(([1], [2, 3]), {}),
             _hash(({"b", "a", "c"},), {}), _hash(({"c", "a", "b"},), {})]
        self.assertEqual(h[0], h[1])
        self.assertEqual(len(set(h[:8])), 7)
        self.assertEqual(h[8], h[9])

    def test_the_twelfth_check_s_items(self):
        import threading
        from knownwrong import audit
        from knownwrong.shadow import shadow
        # MF1: active() and events() are copies while other threads enable, disable and record
        stop, errors = threading.Event(), []
        pids = ("py-statistics-correlation", "py-statistics-linear-regression")

        def churn():
            try:
                while not stop.is_set():
                    core.enable(*pids, certify=False)
                    core.disable(*pids)
            except Exception as e:
                errors.append("churn " + repr(e))

        def note():
            while not stop.is_set():
                core._event("toy-race", "x", "y")

        def watch():
            try:
                for _ in range(3000):
                    core.active()
                    core.events()
            except Exception as e:
                errors.append("watch " + repr(e))
            stop.set()
        ts = [threading.Thread(target=f) for f in (churn, note, watch)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        core.disable(*pids)
        core._EVENTS.pop("toy-race", None)
        self.assertEqual(errors, [])
        # MF2: a patch that is being shadowed is not silently "enabled"
        m = _toy_module("def echo(x):\n    return 1\n", "forge_toy_m2")
        p = core.register(_toy_patch("forge_toy_m2", qualname="echo", guard=lambda *a, **k: (True, ""),
                                     replacement=lambda x: 2))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow([p.id], led, certify=False):
            with self.assertRaises(core.PatchRefused):
                core.enable(p.id, certify=False)
            with self.assertRaises(core.PatchRefused):
                with core.enabled(p.id, certify=False):
                    pass
            self.assertEqual(m.echo(1), 1)                            # still shadowed: stock's answer
        self.assertNotIn(p.id, core.active())
        os.remove(led)
        # MF5: a relative ledger path is resolved once
        d1, d2, cwd = tempfile.mkdtemp(), tempfile.mkdtemp(), os.getcwd()
        try:
            os.chdir(d1)
            with shadow([p.id], "rel.jsonl", certify=False):
                m.echo(1)
                os.chdir(d2)
                m.echo(2)
        finally:
            os.chdir(cwd)
        with open(os.path.join(d1, "rel.jsonl"), encoding="utf-8") as fh:
            self.assertEqual(len(fh.readlines()), 2)
        self.assertFalse(os.path.exists(os.path.join(d2, "rel.jsonl")))
        # MF3: a check that prints a great deal, and a line that is not JSON
        chk = os.path.join(tempfile.mkdtemp(), "c_big.py")
        with open(chk, "w", encoding="utf-8") as fh:
            fh.write("CHECK = {'id': 'toy_big'}\n\n\ndef run(emit):\n    emit('note', 'n' * 100000)\n"
                     "    print('@@ this line is not JSON')\n"
                     "    return dict(present=False, library_answer='x' * 200000, right_answer='y')\n")
        row = audit.run_check(dict(id="toy_big", library="x", function="f", description="d", seen_on=[], requires=[],
                                   timeout_s=30, memory_mb=700, hang_means_present=True, path=chk))
        self.assertEqual((row["status"], len(row["library_answer"])), ("ABSENT", 200000))
        # MF4: a target whose library cannot be imported is refused with the reason
        orig = core._resolve

        def broken(module, qualname):
            raise ValueError("numpy.dtype size changed")
        core._resolve = broken
        try:
            ok, msg, _ = core.check(core.get("py-statistics-correlation"), run_certificate=False)
        finally:
            core._resolve = orig
        self.assertFalse(ok)
        self.assertIn("could not be imported (ValueError", msg)
        # MF6 and the notes: the sentences as they now read
        import knownwrong.bench as bn
        import knownwrong.shadow as sh
        self.assertIn("masked entries replaced by its fill value", sh.__doc__)
        self.assertIn("works in place", bn.__doc__)
        self.assertIn("a failing one is run again", core.__doc__)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
            readme = fh.read()
        self.assertIn("csr, csc, lil and dok keep the last", readme)
        self.assertIn("`ledger.json` in the current folder", readme)
        self.assertIn("unless stock fails in the same way", readme)

    def test_a_stock_warning_is_reported_against_the_wrapper(self):
        import warnings
        m = _toy_module("import warnings\n\n\ndef add(a, b):\n    warnings.warn('toy', RuntimeWarning, stacklevel=2)\n"
                        "    return a + b\n", "forge_toy_w14")
        p = core.register(_toy_patch("forge_toy_w14"))
        with core.enabled(p.id, certify=False):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                self.assertEqual(m.add(1.5, 2), 3.5)                  # the guard says no: stock runs and warns
        self.assertEqual([(x.category, str(x.message)) for x in w], [(RuntimeWarning, "toy")])
        self.assertEqual(os.path.basename(w[0].filename), "core.py")
        self.assertIn("reported against the line that called stock", core.__doc__)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
            self.assertIn("a line of `knownwrong/core.py` when an enabled patch hands the call to stock", fh.read())

    def test_the_thirteenth_check_s_items(self):
        import importlib.abc
        from knownwrong import audit
        # MF-A: a block undoes its patches by id, and the docstring says so
        m = _toy_module("def add(a, b):\n    return a + b\n", "forge_toy_m13")
        p = core.register(_toy_patch("forge_toy_m13"))
        with core.enabled(p.id, certify=False):
            core.disable(p.id)
            core.enable(p.id, certify=False)
            self.assertEqual(m.add(1, 2), ("replaced", 3))
        self.assertNotIn(p.id, core.active())
        self.assertEqual(m.add(1, 2), 3)
        self.assertIn("is switched off at its exit", core.__doc__)

        # MF-B: an import finder that raises while the library is looked up is a refusal, not a crash
        class Boom(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == "forge_toy_m13":
                    raise ValueError("numpy.dtype size changed")
                return None
        del sys.modules["forge_toy_m13"]
        boom = Boom()
        sys.meta_path.insert(0, boom)
        try:
            ok, msg, _ = core.check(p, run_certificate=False)
        finally:
            sys.meta_path.remove(boom)
            sys.modules["forge_toy_m13"] = m
        self.assertFalse(ok)
        self.assertIn("could not be looked up (ValueError: numpy.dtype size changed)", msg)
        self.assertIn("target not usable", msg)             # not "not installed": the library is there
        # the fourteenth check, N1: a version that cannot be read is a refusal too

        def unreadable(name):
            raise OSError("metadata file is damaged")
        keep = core.distribution_version
        core.distribution_version = unreadable
        try:
            ok, msg, _ = core.check(p, run_certificate=False)
        finally:
            core.distribution_version = keep
        self.assertFalse(ok)
        self.assertIn("could not be read (OSError: metadata file is damaged)", msg)
        # the fourteenth check, MF-2: the docstring names both lines a pointed warning can land on
        self.assertIn("the patch's own line when its replacement", core.__doc__)
        # MF-C: a check that prints without a final newline keeps its result
        chk = os.path.join(tempfile.mkdtemp(), "c_noeol.py")
        with open(chk, "w", encoding="utf-8") as fh:
            fh.write("CHECK = {'id': 'toy_noeol'}\n\n\ndef run(emit):\n    print('working', end='')\n"
                     "    return dict(present=True, library_answer='1', right_answer='2')\n")
        row = audit.run_check(dict(id="toy_noeol", library="x", function="f", description="d", seen_on=[], requires=[],
                                   timeout_s=30, memory_mb=700, hang_means_present=True, path=chk))
        self.assertEqual(row["status"], "PRESENT")

    def test_the_eleventh_check_s_items(self):
        import contextlib
        import io as _io
        import re
        import threading
        from knownwrong import audit, bench
        # M1: two benches at once each get a number
        out = {}

        def run(k):
            try:
                out[k] = bench._contract_overhead(20000)
            except BaseException as e:
                out[k] = repr(e)
        ts = [threading.Thread(target=run, args=(k,)) for k in "ab"]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual([type(out[k]) for k in "ab"], [float, float], out)
        self.assertEqual((dict(core._BENCH), [k for k in core.active() if k.startswith("(bench")]), ({}, []))
        # M6: a call that returns nothing is not reported as "same as stock: True"
        p = core.Patch(id="toy-inplace", kind=core.SAME_ANSWER_FASTER, module="", qualname="", distribution="",
                       pins={}, pin_values=dict, guard=None, replacement=None, certificate=None,
                       equal=lambda so, no, a, k: True, claim="", limits="", cert_test="")
        self.assertTrue(bench._same(p, None, None, (), {}).startswith("not compared"))
        self.assertIs(bench._same(p, 1, 1, (), {}), True)
        # M5: the audit's footer names the number of workers it used
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            audit.print_audit({"rows": [], "counts": {}, "seconds": 0.0, "workers": 1, "versions": {}, "python": "3"})
        self.assertIn("(measured now, 1 worker)", buf.getvalue())
        # M4: the README counts what is in the package
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(here, "README.md"), encoding="utf-8") as fh:
            readme = fh.read()
        self.assertEqual(int(re.search(r"The audit: (\d+) checks", readme).group(1)), len(audit.load_checks()))
        words = {14: "Fourteen", 15: "Fifteen", 16: "Sixteen", 17: "Seventeen", 18: "Eighteen", 19: "Nineteen", 20: "Twenty"}
        self.assertIn(words[len(core.patches())] + " replacements", readme)
        for pid in core.patches():
            self.assertIn("`" + pid + "`", readme, pid)
        # M2, M3: the sentences as they now read
        self.assertIn("newest last within each patch", core.events.__doc__)
        self.assertIn("shadow_error in shadow mode", core.active.__doc__)
        import knownwrong.shadow as sh
        self.assertIn("exact\ntypes", sh.__doc__)
        self.assertIn("by its raw bytes", sh.__doc__)

    def test_the_tenth_check_s_items(self):
        import threading
        import numpy as np
        import scipy.sparse as sp
        from knownwrong import bench
        from knownwrong.shadow import shadow, _hash
        m = _toy_module("def echo(x, k=None):\n    return 1\n", "forge_toy_o1")
        p = core.register(_toy_patch("forge_toy_o1", qualname="echo", guard=lambda *a, **k: (True, ""),
                                     replacement=lambda x, k=None: 2))
        fd, led = tempfile.mkstemp(suffix=".jsonl")
        os.close(fd)
        with shadow([p.id], led, certify=False):
            self.assertEqual(m.echo(10 ** 5000), 1)                   # repr() refuses an int this long
            self.assertEqual(m.echo([10 ** 5000, {10 ** 5000}], k=10 ** 5000), 1)
            self.assertNotIn("shadow_error", core.stats(p.id))
        with open(led, encoding="utf-8") as fh:
            self.assertEqual(len([json.loads(x) for x in fh]), 2)     # one line per call
        os.remove(led)
        # bench's no-op wrapper is never among the active patches: a disable() beside it is safe
        seen, errors = [], []

        def poke():
            for _ in range(300):
                try:
                    seen.append(any(k.startswith("(bench-noop") for k in core.active()))
                    core.disable()
                except Exception as e:
                    errors.append(type(e).__name__)
        t = threading.Thread(target=poke)
        t.start()
        bench._contract_overhead(n=3000)
        t.join()
        self.assertEqual((errors, any(seen)), ([], False))
        # events hold class names only, also for a ledger that cannot be written
        d = tempfile.mkdtemp()
        with shadow([p.id], d, certify=False):                        # the ledger path is a folder
            self.assertEqual(m.echo(1), 1)
        self.assertNotIn(d.replace(os.sep, "/").split("/")[-1], json.dumps(core.events(p.id)))
        self.assertIn("while", core.events(p.id)[-1]["detail"])
        # the hash: bytes are not confused across arguments; lil and dok values count; object arrays by items
        a = sp.lil_array(np.array([[1, 0], [0, 2]]))
        b = sp.lil_array(np.array([[1, 0], [0, 3]]))
        self.assertNotEqual(_hash((a,), {}), _hash((b,), {}))
        self.assertNotEqual(_hash((a.todok(),), {}), _hash((b.todok(),), {}))
        self.assertNotEqual(_hash((b"a;bytes:1:b",), {}), _hash((b"a", b"b"), {}))
        self.assertNotEqual(_hash((np.array([1, "x"], dtype=object),), {}), _hash((np.array([1, "y"], dtype=object),), {}))
        self.assertEqual(_hash((10 ** 5000,), {}), _hash((10 ** 5000,), {}))

    def test_a_standard_library_patch_names_python_as_its_distribution(self):
        import platform
        m = _toy_module(TOY, "forge_toy_py")
        base = _toy_patch("forge_toy_py")
        pins = next(iter(base.pins.values()))
        p = core.register(dataclasses.replace(base, id="toy-python-dist", distribution="python",
                                              pins={platform.python_version(): pins}))
        ok, msg, _ = core.check(p, run_certificate=False)
        self.assertTrue(ok, msg)
        self.assertIn("python " + platform.python_version(), msg)
        q = core.register(dataclasses.replace(p, id="toy-python-other", pins={"0.0.0": pins}))
        ok, msg, _ = core.check(q, run_certificate=False)
        self.assertFalse(ok)
        self.assertIn("not a version this patch was proven on", msg)
        for real in ("py-statistics-correlation", "py-statistics-linear-regression"):
            self.assertEqual(core.get(real).distribution, "python")
        with knownwrong.enabled(p.id, certify=False):
            self.assertEqual(m.add(1, 2), ("replaced", 3))

    def test_every_shipped_patch_has_a_workload_that_falls_back(self):
        import knownwrong.patches  # noqa: F401
        shipped = {pid: p for pid, p in core.patches().items() if not pid.startswith(("toy-", "pdfminer-tampered"))}
        self.assertGreaterEqual(len(shipped), 14)
        for pid, p in sorted(shipped.items()):
            names = [w[0] for w in p.bench()]
            self.assertTrue(any(n.startswith("falls back") for n in names), (pid, names))


if __name__ == "__main__":
    unittest.main()
