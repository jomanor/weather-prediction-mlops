"""Repository layout rules (docs/architecture.md), checked instead of hoped for.

The pipeline shares the API's ``app.core`` constants (thresholds, city registry) on purpose:
it is the one place both sides read. The rule that matters is the direction — nothing the API
serves may depend on an offline job — plus the frontend never reaching into the backend.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND_APP = ROOT / "backend" / "app"
PIPELINE = ROOT / "pipeline"
SCRIPTS = ROOT / "scripts"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
    return modules


def _python_files(root: Path):
    return sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)


def test_backend_never_imports_an_offline_job():
    offenders = {
        str(path.relative_to(ROOT)): sorted(
            module
            for module in _imported_modules(path)
            if module.split(".")[0] in {"pipeline", "scripts"}
        )
        for path in _python_files(BACKEND_APP)
    }
    assert {path: modules for path, modules in offenders.items() if modules} == {}


def test_offline_jobs_touch_only_app_core():
    """`pipeline/` and `scripts/` may share thresholds and the city registry, nothing else."""
    allowed = {"app.core"}
    offenders: dict[str, list[str]] = {}
    for root in (PIPELINE, SCRIPTS):
        for path in _python_files(root):
            for module in _imported_modules(path):
                if not module.startswith("app"):
                    continue
                if any(module == prefix or module.startswith(prefix + ".") for prefix in allowed):
                    continue
                offenders.setdefault(str(path.relative_to(ROOT)), []).append(module)
    assert offenders == {}


def test_frontend_never_imports_the_backend():
    """Only module specifiers count: a comment may name a backend path."""
    specifier = re.compile(
        r"""^\s*(?:import|export)\b.*?from\s+['"]([^'"]+)['"]""",
        re.MULTILINE,
    )
    pythonish = re.compile(r"\.py\b|^(?:backend|pipeline|scripts)(?:/|$)")
    offenders: dict[str, list[str]] = {}
    for path in sorted((ROOT / "frontend" / "src").rglob("*.ts*")):
        if ".test." in path.name:
            continue
        for match in specifier.finditer(path.read_text(encoding="utf-8")):
            target = match.group(1)
            if pythonish.search(target):
                offenders.setdefault(str(path.relative_to(ROOT)), []).append(target)
    assert offenders == {}
