"""Independent anti-leakage, edge-case, ranking/OOF, and E2E verification suite for XTAI-FM V3."""

from pathlib import Path
import sys

# When pytest collects `tests/daily_k_forecast_v3/` without a parent `tests/__init__.py`,
# it binds this directory to top-level package name `daily_k_forecast_v3`. Extend `__path__`
# so imports like `from daily_k_forecast_v3.config import ...` resolve to the real package.
_WORKTREE_ROOT = Path(__file__).resolve().parents[2]
_REAL_PKG_DIR = _WORKTREE_ROOT / "daily_k_forecast_v3"
if __name__ == "daily_k_forecast_v3" and _REAL_PKG_DIR.is_dir():
    _pkg_str = str(_REAL_PKG_DIR)
    if _pkg_str not in __path__:
        __path__.insert(0, _pkg_str)
    _root_str = str(_WORKTREE_ROOT)
    if _root_str not in sys.path:
        sys.path.insert(0, _root_str)
