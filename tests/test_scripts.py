"""Every maintained script must at least compile."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = [p for d in ("src", "scripts", "papers") for p in sorted((ROOT / d).rglob("*.py"))]


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_compiles(path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
