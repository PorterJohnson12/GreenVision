"""Make the ``greenvision`` package importable in tests without requiring an
editable install (``include/src`` is the package root per pyproject.toml)."""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "include" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
