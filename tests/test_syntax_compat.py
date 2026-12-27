"""Every plugin file must compile on the oldest Python a supported QGIS ships.

``metadata.txt`` allows QGIS 3.34, whose official macOS build runs Python
3.9 and whose Ubuntu 22.04 / Debian 12 packages run 3.10 / 3.11. v1.0.2
shipped single-quoted f-strings with a line break inside ``{...}``, which
is Python 3.12+ syntax (PEP 701), so those builds could not open the dock
or the Setup panel at all.

Run with any Python::

    python tests/test_syntax_compat.py

On Python < 3.12 the sources are simply compiled. On 3.12+ (where PEP 701
strings parse fine) each file is tokenized and any single-quoted f-string
spanning several lines is reported. ``ast.parse(feature_version=(3, 9))``
does not catch this construct, which is why the tokenizer is used.

Compiling does not evaluate annotations, so a PEP 604 union such as
``float | None`` in a function signature passes the compile check and only
fails on Python 3.9 when the module is imported (``type.__or__`` exists from
3.10). ``test_no_runtime_pep604_unions`` walks the syntax tree for unions
that Python evaluates at run time: in annotations of modules without
``from __future__ import annotations``, and in ``isinstance`` and
``issubclass`` calls of every module.
"""

import ast
import io
import sys
import tokenize
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _plugin_sources():
    roots = [PLUGIN_ROOT / name for name in
             ("core", "utils", "workers", "processing", "gui", "dialogs", "widgets", "tools")]
    return sorted(list(PLUGIN_ROOT.glob("*.py")) + [
        p for root in roots for p in root.rglob("*.py") if "__pycache__" not in p.parts])


def _has_union(node) -> bool:
    return node is not None and any(
        isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr) for sub in ast.walk(node))


def _postponed(tree) -> bool:
    return any(isinstance(node, ast.ImportFrom) and node.module == "__future__"
               and any(alias.name == "annotations" for alias in node.names)
               for node in tree.body)


def _runtime_unions(source: str):
    """Line numbers of ``X | Y`` unions Python evaluates at run time."""
    tree = ast.parse(source)
    found = set()
    for node in ast.walk(tree):
        # isinstance(x, int | None) is evaluated whatever the future imports.
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("isinstance", "issubclass") and len(node.args) == 2
                and _has_union(node.args[1])):
            found.add(node.lineno)
    if _postponed(tree):
        return sorted(found)

    def annotations_of(node):
        args = node.args
        every = args.posonlyargs + args.args + args.kwonlyargs
        every += [arg for arg in (args.vararg, args.kwarg) if arg is not None]
        return [arg.annotation for arg in every] + [node.returns]

    def visit(body, in_function):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Evaluated when the def statement runs (import time for a
                # module-level or class-level function).
                for annotation in annotations_of(node):
                    if _has_union(annotation):
                        found.add(annotation.lineno)
                visit(node.body, True)
            elif isinstance(node, ast.ClassDef):
                visit(node.body, False)
            elif isinstance(node, ast.AnnAssign):
                # Module and class annotations are evaluated; local ones are not.
                if not in_function and _has_union(node.annotation):
                    found.add(node.lineno)
            else:
                for field in ("body", "orelse", "finalbody", "handlers"):
                    inner = getattr(node, field, None)
                    if isinstance(inner, list):
                        visit([n for n in inner if isinstance(n, ast.AST)], in_function)
                for case in getattr(node, "cases", None) or []:
                    visit(case.body, in_function)
    visit(tree.body, False)
    return sorted(found)


def _multiline_fstrings(source: str):
    """Return (start_line, end_line) of single-quoted f-strings that span lines."""
    if not hasattr(tokenize, "FSTRING_START"):
        return []  # < 3.12: such strings are already a SyntaxError
    found = []
    stack = []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.FSTRING_START:
            stack.append(tok)
        elif tok.type == tokenize.FSTRING_END:
            start = stack.pop()
            triple = start.string.endswith(('"""', "'''"))
            if not triple and tok.end[0] > start.start[0]:
                found.append((start.start[0], tok.end[0]))
    return found


def test_what_older_qgis_and_network_drives_refuse_is_not_used():
    """Two mistakes that no run on this computer shows. The type of a QgsField: a
    QMetaType.Type is refused before QGIS 3.38 although PyQt5 has it, so the version chooses it
    in one place (processing/tool_common.field_type). And the address of an SQLite file
    (uri=True): SQLite refuses the name of a server in it, which every file on a network drive
    of Windows has."""
    fields, types, addresses = [], [], []
    for path in _plugin_sources():
        name = path.relative_to(PLUGIN_ROOT).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                called = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if called == "QgsField":
                    kind = node.args[1] if len(node.args) > 1 else None
                    if not (isinstance(kind, ast.Call)
                            and getattr(kind.func, "id", "") == "field_type"):
                        fields.append(f"{name}:{node.lineno}")
                if any(word.arg == "uri" for word in node.keywords):
                    addresses.append(f"{name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if any(alias.name == "QMetaType" for alias in node.names):
                    types.append(name)
    assert not fields, f"the type of a field must come from field_type(): {fields}"
    assert sorted(set(types)) == ["processing/tool_common.py"], types
    assert not addresses, f"an SQLite file is opened by its path: {addresses}"


def test_every_file_compiles_on_this_python():
    failures = []
    for path in _plugin_sources():
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            failures.append(f"{path.relative_to(PLUGIN_ROOT)}:{exc.lineno}: {exc.msg}")
    assert not failures, "\n".join(failures)


def test_no_python312_only_fstrings():
    offenders = []
    for path in _plugin_sources():
        for start, end in _multiline_fstrings(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(PLUGIN_ROOT)}:{start}-{end}")
    assert not offenders, (
        "single-quoted f-strings spanning lines (Python 3.12+ only):\n"
        + "\n".join(offenders)
    )


def test_no_runtime_pep604_unions():
    offenders = []
    for path in _plugin_sources():
        for line in _runtime_unions(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(PLUGIN_ROOT)}:{line}")
    assert not offenders, (
        "'X | Y' unions evaluated at run time fail on Python 3.9; add "
        "'from __future__ import annotations' or use Optional/Union:\n"
        + "\n".join(offenders)
    )


def test_runtime_union_detector():
    """The detector itself, on small sources."""
    assert _runtime_unions("def f(a: float | None): pass\n") == [1]
    assert _runtime_unions("def f(a) -> list[int | None]: pass\n") == [1]
    assert _runtime_unions("class A:\n    x: int | None = None\n") == [2]
    assert _runtime_unions("X: int | None = None\n") == [1]
    assert _runtime_unions("def f():\n    y: int | None = None\n") == []
    assert _runtime_unions("def f():\n    def g(a: int | None): pass\n") == [2]
    assert _runtime_unions("if True:\n    def f(a: int | None): pass\n") == [2]
    assert _runtime_unions("x = 1 | 2\ndef f(a: 'int | None'): pass\n") == []
    future = "from __future__ import annotations\n"
    assert _runtime_unions(future + "def f(a: float | None) -> int | None: pass\n") == []
    assert _runtime_unions(future + "isinstance(1, int | None)\n") == [2]


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}:\n{exc}")
    print(f"(checked with Python {sys.version.split()[0]})")
    raise SystemExit(1 if failures else 0)
