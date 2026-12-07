"""Check the mechanical rubric items of the code-style skill and list the items left to judge.

Usage: python rubric_check.py <dir> [--base REF] [--sources] [--only PATH ...]

Prints JSON with the failed checks (file and line), the passed, skipped and judged items, and the files checked.
In a git repo, it checks the Python files changed since REF (default HEAD) plus untracked ones, otherwise all of them.
"""

import argparse
import ast
import contextlib
import importlib
import io
import json
import re
import shutil
import subprocess
import sys
import tokenize

from pathlib import Path

ABSTRACT = {"Sequence", "MutableSequence", "Iterable", "Collection", "Container", "Sized", "Mapping", "MutableMapping"}
ABSTRACT |= {"AbstractSet", "Any", "ArrayLike"}
COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
ARRAY_LIBS = {"numpy": "numpy", "jax.numpy": "jax.numpy", "torch": "torch"}
JUDGED = ["C2", "C3", "C4", "C5", "C7", "C8", "C9", "D1", "D2", "D3", "T1", "T2"]


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], check=False, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def is_test(path):
    return path.name.startswith("test_") or path.stem.endswith("_test") or "tests" in path.parts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dir")
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--sources", action="store_true", help="also print the checked files")
    parser.add_argument("--only", nargs="*", default=[], help="check only files under these paths, relative to dir")
    args = parser.parse_args()

    root = Path(args.dir).resolve()
    in_git = git(root, "rev-parse", "--is-inside-work-tree") == "true"
    every = [p for p in root.rglob("*.py") if not any(part.startswith(".") for part in p.relative_to(root).parts)]
    if in_git:
        top = Path(git(root, "rev-parse", "--show-toplevel"))
        names = (git(root, "diff", "--name-only", args.base) or "").splitlines()
        names += (git(root, "ls-files", "--others", "--exclude-standard") or "").splitlines()
        files = sorted({(top / n).resolve() for n in names if n.endswith(".py") and (top / n).exists()})
    else:
        files = sorted(every)

    if args.only:
        prefixes = [(root / p).resolve() for p in args.only]
        files = [f for f in files if any(f.is_relative_to(prefix) for prefix in prefixes)]

    trees = {p: ast.parse(p.read_text()) for p in files}
    sources = {p: p.read_text() for p in files}
    failed, skipped = [], []

    def fail(item, path, line, detail):
        failed.append({"id": item, "file": str(path.relative_to(root)), "line": line, "detail": detail})

    # C1: private functions and classes with exactly one call site anywhere in the directory
    used = {}
    for p in every:
        for node in ast.walk(ast.parse(p.read_text())):
            name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
            if isinstance(node, ast.Name | ast.Attribute):
                used[name] = used.get(name, 0) + 1

    for path, tree in trees.items():
        for node in ast.walk(tree):
            is_def = isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            private = is_def and node.name.startswith("_") and not node.name.endswith("__")
            if private and used.get(node.name, 0) == 1:
                fail("C1", path, node.lineno, f"{node.name} has one call site")

    for path, tree in trees.items():
        for node in ast.walk(tree):
            # C6: abstract return hints, except on generators
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.returns is not None:
                generator = any(isinstance(n, ast.Yield | ast.YieldFrom) for n in ast.walk(node))
                names = {getattr(n, "id", None) or getattr(n, "attr", None) for n in ast.walk(node.returns)}
                if not generator and names & ABSTRACT:
                    fail("C6", path, node.lineno, f"abstract return hint {sorted(names & ABSTRACT)}")

            # C10: annotated variables in function bodies
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.AnnAssign):
                        fail("C10", path, inner.lineno, "local variable annotation")

            # C11: multi-line returns
            if isinstance(node, ast.Return) and node.end_lineno > node.lineno:
                fail("C11", path, node.lineno, f"return spans {node.end_lineno - node.lineno + 1} lines")

            # C12: nested comprehensions over more than one line
            if isinstance(node, COMPREHENSIONS) and node.end_lineno > node.lineno:
                nested = any(isinstance(n, COMPREHENSIONS) for n in ast.walk(node) if n is not node)
                if nested:
                    fail("C12", path, node.lineno, "nested comprehension spans several lines")

    # D4: comments on lines with code
    comments = 0
    for path, text in sources.items():
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                comments += 1
                if token.line[: token.start[1]].strip():
                    fail("D4", path, token.start[0], "comment on a code line")

    # G1: linter and formatter
    ruff = shutil.which("ruff") or shutil.which("ruff", path=str(Path(sys.executable).parent))
    if ruff and files:
        paths = [str(p) for p in files]
        lint = subprocess.run([ruff, "check", "--quiet", *paths], check=False, capture_output=True, text=True, cwd=root)
        fmt = subprocess.run([ruff, "format", "--check", *paths], check=False, capture_output=True, text=True, cwd=root)
        if lint.returncode:
            fail("G1", root, 0, lint.stdout.strip()[:300])
        if fmt.returncode:
            fail("G1", root, 0, "ruff format would change: " + fmt.stdout.strip()[:300])
    else:
        skipped.append("G1")

    # G2-G4: commits since the base
    base_is_commit = in_git and git(root, "cat-file", "-t", args.base) == "commit"
    commits = (git(root, "rev-list", f"{args.base}..HEAD") or "").split() if base_is_commit else []
    if not base_is_commit:
        skipped += ["G2", "G3", "G4"]
    elif not commits:
        skipped.append("G4")
    for commit in commits:
        fail("G2", root, 0, f"commit {commit[:8]}")
        if git(root, "branch", "-r", "--contains", commit):
            fail("G3", root, 0, f"commit {commit[:8]} is on a remote branch")

        message = git(root, "log", "-1", "--format=%B", commit) or ""
        if "Co-Authored-By:" not in message or "code-style" not in message:
            fail("G4", root, 0, f"commit {commit[:8]} lacks the AI and skill attribution")

    # skip rules: items that cannot apply to these files
    code_files = [p for p in files if not is_test(p)]
    new_classes, new_raises, method_calls = [], [], []
    for path, tree in trees.items():
        old_text = git(root, "show", f"{args.base}:{path.relative_to(top)}") if in_git else None
        old = ast.parse(old_text) if old_text is not None else None
        old_dump = {ast.dump(n) for n in ast.walk(old)} if old else set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and ast.dump(node) not in old_dump:
                new_raises.append(node)
            if isinstance(node, ast.ClassDef) and ast.dump(node) not in old_dump:
                marks = {
                    getattr(n, "id", None) or getattr(n, "attr", None)
                    for d in node.decorator_list + node.bases
                    for n in ast.walk(d)
                }
                if marks & {"dataclass", "NamedTuple", "BaseModel"}:
                    new_classes.append(node)

        aliases = {
            a.asname or a.name
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for a in n.names
            if a.name in ARRAY_LIBS
        }
        functions = set()
        for alias in ARRAY_LIBS.values():
            with contextlib.suppress(ImportError):
                functions |= {name for name in dir(importlib.import_module(alias)) if not name.startswith("_")}

        for node in ast.walk(tree):
            call = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            base = call and getattr(node.func.value, "id", None)
            if aliases and call and base not in aliases and node.func.attr in functions:
                method_calls.append(node)

    docstrings = " ".join(
        ast.get_docstring(n) or ""
        for t in trees.values()
        for n in ast.walk(t)
        if isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
    )
    rules = {
        "C3": len(code_files) < 2,
        "C4": not new_classes,
        "C5": not new_raises,
        "C8": not new_raises,
        "C9": not new_raises,
        "C7": not method_calls,
        "D2": comments == 0,
        "D3": not re.search(r"https?://|doi|arxiv|>>>", docstrings, re.IGNORECASE),
        "T1": not any(is_test(p) for p in files),
        "T2": not any(is_test(p) for p in files),
    }
    skipped += [item for item, skip in rules.items() if skip]

    mechanical = ["C1", "C6", "C10", "C11", "C12", "D4", "G1", "G2", "G3", "G4"]
    failed_ids = {f["id"] for f in failed}
    report = {
        "failed": failed,
        "passed": [i for i in mechanical if i not in failed_ids and i not in skipped],
        "skipped": sorted(skipped),
        "judge": [i for i in JUDGED if i not in skipped],
        "self_report": ["G5"],
        "files": [str(p.relative_to(root)) for p in files],
    }
    if args.sources:
        report["sources"] = {str(p.relative_to(root)): text for p, text in sources.items()}

    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
