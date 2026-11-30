"""Enforces the project rule: every function and method has a docstring."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Check both package code and the command-line entry point, plus test helpers.
SOURCE_FILES = sorted(ROOT.glob("imagen_it/*.py")) + [ROOT / "run.py"] + sorted(ROOT.glob("tests/*.py"))


def find_undocumented(path: Path) -> list:
    """Return 'file:line name' for every function without a docstring and every
    lambda (a lambda cannot carry a docstring, so use a named function instead)."""
    problems = []
    # Walk nested functions too, since local helpers also need documentation.
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is None:
            problems.append(f"{path.name}:{node.lineno} {node.name}")
        elif isinstance(node, ast.Lambda):
            problems.append(f"{path.name}:{node.lineno} <lambda> (use a documented def)")
    return problems


def test_every_function_has_a_docstring():
    """Fail with a list of all undocumented functions, so they can be fixed in one pass."""
    problems = [p for f in SOURCE_FILES for p in find_undocumented(f)]
    assert not problems, "undocumented functions:\n" + "\n".join(problems)
