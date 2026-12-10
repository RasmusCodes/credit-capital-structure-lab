"""Packaging: a plain `pip install` must give a package whose every module imports.

Every third-party module imported anywhere under src/creditlab has to be a declared core dependency in
pyproject.toml; extras are installed only on request.
"""
import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTION = {"dateutil": "python-dateutil"}  # import name -> distribution name, where they differ


def declared_dependencies() -> set[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return {re.match(r"[A-Za-z0-9._-]+", d).group(0).lower() for d in project["dependencies"]}


def imported_third_party() -> set[str]:
    names = set()
    for path in (ROOT / "src" / "creditlab").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return {n for n in names if n not in sys.stdlib_module_names and n not in {"creditlab", "__future__"}}


def test_core_dependencies_cover_every_package_import():
    needed = {DISTRIBUTION.get(n, n).lower() for n in imported_third_party()}
    missing = needed - declared_dependencies()
    assert not missing, f"imported in src/creditlab but not declared in [project].dependencies: {sorted(missing)}"
