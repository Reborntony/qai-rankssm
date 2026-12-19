"""Central paths, canonical prediction schema, hashing, and environment snapshots for XTAI-FM V3."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Workspace & Read-Only Data Root Paths
# ---------------------------------------------------------------------------
WORKTREE_ROOT: Path = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT: Path = Path(os.environ.get("XTAI_DATA_ROOT", str(WORKTREE_ROOT / "local_data")))
INTRADAY_DATA_ROOT: Path = Path(os.environ.get("XTAI_MINUTE_ROOT", str(WORKTREE_ROOT / "local_intraday")))
MINUTE_ROOT: Path = INTRADAY_DATA_ROOT / "1min"

V2_TMP_ROOT: Path = MAIN_REPO_ROOT / "tmp" / "daily_k_forecast_v2"
MF_H5_FROZEN_DIR: Path = V2_TMP_ROOT / "mf_h5_20261120"
MF_PANEL_96_PATH: Path = V2_TMP_ROOT / "mf_panel_96.parquet"
MF_FEATURES_96_PATH: Path = V2_TMP_ROOT / "mf_features_96.parquet"
PANEL_512_PATH: Path = V2_TMP_ROOT / "history_2016_20261016_512_sample.parquet"
DAILY_FULL_PATH: Path = MAIN_REPO_ROOT / "tmp" / "daily_prepared_full_20261016_adjusted_consistent.parquet"
ROLLING_DAILY_PATH: Path = (
    MAIN_REPO_ROOT / "data" / "run03_rolling_inputs" / "through_20261119" / "daily_history.parquet"
)
KRONOS_REVIEW_DIR: Path = MAIN_REPO_ROOT / "tmp" / "kronos_review_20261218"

UPSTREAM_KRONOS_ROOT: Path = V2_TMP_ROOT / "upstream"
KRONOS_CODE_DIR: Path = UPSTREAM_KRONOS_ROOT / "Kronos"
KRONOS_WEIGHTS_DIR: Path = UPSTREAM_KRONOS_ROOT / "Kronos-base"
KRONOS_TOKENIZER_DIR: Path = UPSTREAM_KRONOS_ROOT / "Kronos-Tokenizer-base"

# All V3 outputs MUST live strictly under WORKTREE_ROOT / tmp / daily_k_forecast_v3 / <run_id>
V3_OUTPUT_ROOT: Path = WORKTREE_ROOT / "tmp" / "daily_k_forecast_v3"
V3_AUDIT_DIR: Path = (V3_OUTPUT_ROOT / "v3_0_audit") if (V3_OUTPUT_ROOT / "v3_0_audit" / "p0_repro.json").is_file() else (WORKTREE_ROOT / "results" / "v3_0")
PROTOCOL_PATH: Path = V3_AUDIT_DIR / "protocol.json"
SPLIT_AUDIT_PATH: Path = V3_AUDIT_DIR / "split_audit.json"
P0_REPRO_PATH: Path = V3_AUDIT_DIR / "p0_repro.json"
DATA_AUDIT_PATH: Path = V3_AUDIT_DIR / "data_audit.json"
V32_AVAILABILITY_PATH: Path = V3_AUDIT_DIR / "v32_data_availability.json"

BASE_COMMIT_EXPECTED: str = "dca721cd575dce145a6165eefd05f0dbfdd564d5"
EXPECTED_BRANCH: str = "codex/xtai-fm-v3-research"

# ---------------------------------------------------------------------------
# Protocol & Statistical Testing Constants
# ---------------------------------------------------------------------------
HORIZON: int = 5
LOOKBACK_DEFAULT: int = 32
TRAIN_SEEDS: tuple[int, ...] = (7, 19, 37)
SEED_ENSEMBLE: int = 0
SEED_DETERMINISTIC: int = -1

BOOTSTRAP_DRAWS: int = 5000
BOOTSTRAP_SEED: int = 739
BOOTSTRAP_PRIMARY_BLOCK: int = 10
BOOTSTRAP_SENSITIVITY_BLOCKS: tuple[int, ...] = (5, 20)
MIN_STOCKS_PER_DAY: int = 30

# P0 frozen reproduction anchor targets (2026-01-05..2026-09-17, 173 days, 80 stocks, 9,784 rows)
P0_ANCHOR_TOLERANCE: float = 0.0001
P0_ANCHOR_RANK_IC: dict[str, dict[str, float]] = {
    "Kronos": {"close": 0.0146, "from_next_open": 0.0060},
    "daily_reg": {"close": 0.0658, "from_next_open": 0.0582},
    "mf_reg": {"close": 0.0781, "from_next_open": 0.0689},
    "mf_dir": {"close": 0.0885, "from_next_open": 0.0719},
    "reversal20": {"close": 0.0927, "from_next_open": 0.0827},
}
P0_ANCHOR_META: dict[str, int] = {
    "start_date": 20260105,
    "end_date": 20260917,
    "days": 173,
    "stocks": 80,
    "rows": 9784,
    "pre_filter_train": 52103,
    "post_filter_train": 6669,
    "post_filter_valid": 6209,
}

# ---------------------------------------------------------------------------
# Canonical Prediction Parquet Schema
# ---------------------------------------------------------------------------
KEY_COLS: tuple[str, str] = ("stock_code", "stock_date")
PRICE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close")
VALID_TRACKS: tuple[str, str] = ("A_ohlcva", "B_extra")

ACTUAL_COLS: tuple[str, ...] = tuple(
    f"h{h}_actual_{field}_log_relative"
    for h in range(1, HORIZON + 1)
    for field in PRICE_FIELDS
)
PRED_OHLC_COLS: tuple[str, ...] = tuple(
    f"h{h}_pred_{field}_log_relative"
    for h in range(1, HORIZON + 1)
    for field in PRICE_FIELDS
)
PRED_P_UP_COLS: tuple[str, ...] = tuple(f"h{h}_p_up" for h in range(1, HORIZON + 1))
PRED_Q10_COLS: tuple[str, ...] = tuple(f"h{h}_close_q10_log_relative" for h in range(1, HORIZON + 1))
PRED_Q90_COLS: tuple[str, ...] = tuple(f"h{h}_close_q90_log_relative" for h in range(1, HORIZON + 1))
PRED_COLS: tuple[str, ...] = PRED_OHLC_COLS + PRED_P_UP_COLS + PRED_Q10_COLS + PRED_Q90_COLS
META_COLS: tuple[str, ...] = (
    "score_primary",
    "model_name",
    "track",
    "fold_id",
    "seed",
    "has_minute",
)
CANONICAL_PREDICTION_COLUMNS: tuple[str, ...] = KEY_COLS + ACTUAL_COLS + PRED_COLS + META_COLS

FLOAT_PREDICTION_COLUMNS: tuple[str, ...] = ACTUAL_COLS + PRED_COLS + ("score_primary",)

CANONICAL_DTYPES: dict[str, str] = {
    "stock_code": "object",
    "stock_date": "int32",
    **{col: "float64" for col in ACTUAL_COLS},
    **{col: "float64" for col in PRED_COLS},
    "score_primary": "float64",
    "model_name": "object",
    "track": "object",
    "fold_id": "object",
    "seed": "int32",
    "has_minute": "bool",
}


# ---------------------------------------------------------------------------
# Write-Boundary Guards & Run Directories
# ---------------------------------------------------------------------------
def assert_not_in_main_repo(path: Path | str) -> Path:
    """Refuse any write targeting the read-only main repository."""
    target = Path(path).resolve()
    main_resolved = MAIN_REPO_ROOT.resolve()
    try:
        target.relative_to(main_resolved)
    except ValueError:
        return target
    raise PermissionError(
        f"Refused write inside strictly read-only main repository: {target} (under {main_resolved})"
    )


def get_run_dir(run_id: str, *, create: bool = True) -> Path:
    """Return isolated output directory `<WORKTREE_ROOT>/tmp/daily_k_forecast_v3/<run_id>`."""
    if not run_id or any(sep in run_id for sep in ("/", "\\", "..")):
        raise ValueError(f"Invalid run_id: {run_id!r}")
    out_dir = assert_not_in_main_repo(V3_OUTPUT_ROOT / run_id)
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# ---------------------------------------------------------------------------
# Normalization & Canonical Prediction Frame Construction / Validation
# ---------------------------------------------------------------------------
def normalize_stock_code(values: pd.Series | Sequence[Any]) -> pd.Series:
    """Normalize A-share stock codes to 6-digit zero-padded strings."""
    series = pd.Series(values)
    out = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    return out.astype("object")


def normalize_stock_date(values: pd.Series | Sequence[Any]) -> pd.Series:
    """Normalize trading dates (datetime64, YYYY-MM-DD, YYYYMMDD str/int) to int32 YYYYMMDD."""
    series = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.strftime("%Y%m%d").astype(np.int32)
    if pd.api.types.is_integer_dtype(series):
        return series.astype(np.int32)
    cleaned = series.astype(str).str.strip().str.replace("-", "", regex=False).str.slice(0, 8)
    return cleaned.astype(np.int32)


def make_canonical_prediction_frame(
    keys: pd.DataFrame,
    *,
    actuals: pd.DataFrame | Mapping[str, Any] | None = None,
    predictions: pd.DataFrame | Mapping[str, Any] | None = None,
    score_primary: Sequence[float] | np.ndarray | pd.Series,
    model_name: str,
    track: str,
    fold_id: str,
    seed: int,
    has_minute: Sequence[bool] | np.ndarray | pd.Series | bool,
) -> pd.DataFrame:
    """Build a schema-compliant canonical prediction DataFrame.

    Any prediction field not explicitly supplied in `predictions` is populated with NaN
    and NEVER copied or inherited from another model.
    """
    if track not in VALID_TRACKS:
        raise ValueError(f"track must be one of {VALID_TRACKS}, got {track!r}")
    if "stock_code" not in keys.columns or "stock_date" not in keys.columns:
        raise ValueError("keys DataFrame must contain 'stock_code' and 'stock_date'")
    n = len(keys)
    data: dict[str, Any] = {
        "stock_code": normalize_stock_code(keys["stock_code"]).to_numpy(),
        "stock_date": normalize_stock_date(keys["stock_date"]).to_numpy(),
    }

    def _lookup(source: pd.DataFrame | Mapping[str, Any] | None, col: str) -> np.ndarray:
        if source is not None and col in source:
            arr = np.asarray(source[col], dtype=np.float64)
            if len(arr) != n:
                raise ValueError(f"Column {col} length {len(arr)} != keys length {n}")
            return arr
        return np.full(n, np.nan, dtype=np.float64)

    for col in ACTUAL_COLS:
        data[col] = _lookup(actuals, col)
    for col in PRED_COLS:
        data[col] = _lookup(predictions, col)

    score_arr = np.asarray(score_primary, dtype=np.float64)
    if len(score_arr) != n:
        raise ValueError(f"score_primary length {len(score_arr)} != keys length {n}")
    data["score_primary"] = score_arr
    data["model_name"] = np.full(n, str(model_name), dtype=object)
    data["track"] = np.full(n, str(track), dtype=object)
    data["fold_id"] = np.full(n, str(fold_id), dtype=object)
    data["seed"] = np.full(n, int(seed), dtype=np.int32)
    if isinstance(has_minute, (bool, np.bool_)):
        data["has_minute"] = np.full(n, bool(has_minute), dtype=bool)
    else:
        hm = np.asarray(has_minute, dtype=bool)
        if len(hm) != n:
            raise ValueError(f"has_minute length {len(hm)} != keys length {n}")
        data["has_minute"] = hm

    frame = pd.DataFrame(data, columns=list(CANONICAL_PREDICTION_COLUMNS))
    frame["stock_date"] = frame["stock_date"].astype(np.int32)
    frame["seed"] = frame["seed"].astype(np.int32)
    frame["has_minute"] = frame["has_minute"].astype(bool)
    validate_prediction_schema(frame, strict=True)
    return frame


def validate_prediction_schema(df: pd.DataFrame, *, strict: bool = True) -> dict[str, Any]:
    """Validate canonical prediction schema, key uniqueness, dtypes, and non-inf finiteness."""
    missing_cols = [c for c in CANONICAL_PREDICTION_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in CANONICAL_PREDICTION_COLUMNS]
    errors: list[str] = []
    if missing_cols:
        errors.append(f"Missing canonical columns: {missing_cols}")
    if strict and extra_cols:
        errors.append(f"Unexpected extra columns: {extra_cols}")
    if errors:
        raise ValueError("; ".join(errors))

    if df.duplicated(list(KEY_COLS)).any():
        dup_n = int(df.duplicated(list(KEY_COLS)).sum())
        errors.append(f"Duplicate (stock_code, stock_date) keys: {dup_n}")

    # stock_code 6-digit string check
    if len(df) > 0:
        codes = df["stock_code"].astype(str)
        bad_codes = ~codes.str.fullmatch(r"\d{6}")
        if bad_codes.any():
            errors.append(f"Non-6-digit stock_code count: {int(bad_codes.sum())}")

        if df["stock_date"].dtype != np.int32:
            errors.append(f"stock_date dtype must be int32, got {df['stock_date'].dtype}")
        else:
            min_d, max_d = int(df["stock_date"].min()), int(df["stock_date"].max())
            if min_d < 19900101 or max_d > 20991231:
                errors.append(f"stock_date out of YYYYMMDD bounds: [{min_d}, {max_d}]")

        if df["score_primary"].dtype != np.float64:
            errors.append(f"score_primary dtype must be float64, got {df['score_primary'].dtype}")

        bad_tracks = set(df["track"].dropna().unique()) - set(VALID_TRACKS)
        if bad_tracks or df["track"].isna().any():
            errors.append(f"Invalid track values: {sorted(bad_tracks)}")

        if not pd.api.types.is_integer_dtype(df["seed"]):
            errors.append(f"seed must be integer dtype, got {df['seed'].dtype}")

        if not pd.api.types.is_bool_dtype(df["has_minute"]):
            errors.append(f"has_minute must be bool dtype, got {df['has_minute'].dtype}")

        inf_cols = {}
        for col in FLOAT_PREDICTION_COLUMNS:
            arr = df[col].to_numpy(dtype=np.float64)
            n_inf = int(np.isinf(arr).sum())
            if n_inf > 0:
                inf_cols[col] = n_inf
        if inf_cols:
            errors.append(f"Infinite values detected: {inf_cols}")

    if errors:
        raise ValueError("Canonical prediction schema validation failed: " + "; ".join(errors))

    return {
        "rows": int(len(df)),
        "stocks": int(df["stock_code"].nunique()) if len(df) else 0,
        "days": int(df["stock_date"].nunique()) if len(df) else 0,
        "non_null_score_primary": int(df["score_primary"].notna().sum()),
        "non_null_h5_actual": int(df["h5_actual_close_log_relative"].notna().sum()),
        "has_minute_rows": int(df["has_minute"].sum()) if len(df) else 0,
    }


def write_prediction_parquet(df: pd.DataFrame, path: Path | str) -> str:
    """Validate and atomically write a canonical prediction Parquet file, returning its SHA256."""
    validate_prediction_schema(df, strict=True)
    target = assert_not_in_main_repo(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered = df[list(CANONICAL_PREDICTION_COLUMNS)]
    staging = target.with_suffix(target.suffix + ".partial")
    ordered.to_parquet(staging, index=False)
    staging.replace(target)
    return sha256_file(target)


# ---------------------------------------------------------------------------
# Hashing & Manifests
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256_bytes(encoded)


def sha256_file(path: Path | str, chunk_size: int = 4 * 1024 * 1024) -> str:
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_dir(
    root: Path | str,
    *,
    patterns: Sequence[str] | None = None,
    exclude_names: Iterable[str] = ("__pycache__", ".git"),
) -> dict[str, Any]:
    """Deterministically hash files in a directory and compute an aggregate directory SHA256."""
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {base}")
    exclude_set = set(exclude_names)
    files: list[Path] = []
    if patterns:
        seen: set[Path] = set()
        for pat in patterns:
            for item in base.rglob(pat):
                if item.is_file() and item not in seen and not (set(item.parts) & exclude_set):
                    seen.add(item)
                    files.append(item)
    else:
        for item in base.rglob("*"):
            if item.is_file() and not (set(item.parts) & exclude_set):
                files.append(item)
    files.sort(key=lambda p: p.relative_to(base).as_posix())
    file_hashes: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    agg = hashlib.sha256()
    for item in files:
        rel = item.relative_to(base).as_posix()
        digest = sha256_file(item)
        file_hashes[rel] = digest
        file_sizes[rel] = item.stat().st_size
        agg.update(f"{rel}\t{digest}\n".encode("utf-8"))
    return {
        "root": str(base.resolve()),
        "file_count": len(files),
        "total_bytes": int(sum(file_sizes.values())),
        "dir_sha256": agg.hexdigest(),
        "files": file_hashes,
    }


def write_sha256_manifest(
    root: Path | str,
    out_file: Path | str | None = None,
    *,
    exclude: Iterable[str] = ("SHA256.txt",),
) -> dict[str, str]:
    """Write standard `SHA256.txt` (`<sha256>  <rel_posix_path>`) for an output directory."""
    base = Path(root).resolve()
    target = assert_not_in_main_repo(Path(out_file) if out_file is not None else (base / "SHA256.txt"))
    exclude_set = set(exclude)
    entries: dict[str, str] = {}
    for item in sorted(base.rglob("*"), key=lambda p: p.relative_to(base).as_posix()):
        if not item.is_file():
            continue
        rel = item.relative_to(base).as_posix()
        if item.name in exclude_set or rel in exclude_set or item.resolve() == target.resolve():
            continue
        entries[rel] = sha256_file(item)
    lines = [f"{digest}  {rel}" for rel, digest in entries.items()]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return entries


def write_json(path: Path | str, payload: Any, *, indent: int = 2) -> str:
    """Atomically write strict JSON (allow_nan=False) inside the worktree and return SHA256."""
    target = assert_not_in_main_repo(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"
    staging = target.with_suffix(target.suffix + ".partial")
    staging.write_text(text, encoding="utf-8")
    staging.replace(target)
    return sha256_file(target)


# ---------------------------------------------------------------------------
# Git, Gitignore & Environment Snapshots (Strictly Read-Only)
# ---------------------------------------------------------------------------
def _run_git(repo_root: Path, args: Sequence[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def git_snapshot(repo_root: Path | str) -> dict[str, Any]:
    """Capture read-only git identity and exact working-tree status hash."""
    root = Path(repo_root).resolve()
    _, head, _ = _run_git(root, ["rev-parse", "HEAD"])
    _, branch, _ = _run_git(root, ["branch", "--show-current"])
    _, status_porcelain, _ = _run_git(root, ["status", "--porcelain=v1", "--untracked-files=normal"])
    _, worktrees, _ = _run_git(root, ["worktree", "list", "--porcelain"])
    status_lines = [line for line in status_porcelain.splitlines() if line.strip()]
    return {
        "repo_root": str(root),
        "branch": branch.strip(),
        "head": head.strip(),
        "dirty": bool(status_lines),
        "status_line_count": len(status_lines),
        "status_sha256": sha256_bytes(status_porcelain.encode("utf-8")),
        "status_lines": status_lines,
        "worktrees_raw": worktrees.strip(),
    }


def verify_tmp_gitignored(worktree_root: Path | str = WORKTREE_ROOT) -> dict[str, Any]:
    """Verify `tmp/daily_k_forecast_v3/...` is matched by `.gitignore`."""
    root = Path(worktree_root).resolve()
    probe = "tmp/daily_k_forecast_v3/_gitignore_probe.parquet"
    rc, stdout, stderr = _run_git(root, ["check-ignore", "-v", probe])
    return {
        "worktree_root": str(root),
        "probe_path": probe,
        "gitignored": rc == 0,
        "rule": stdout.strip(),
        "stderr": stderr.strip(),
    }


def env_snapshot(
    packages: Sequence[str] = (
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "torch",
        "safetensors",
        "TA-Lib",
        "pytest",
    ),
) -> dict[str, Any]:
    """Capture deterministic Python, OS, GPU, and key package version snapshot."""
    pkg_versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    cuda_info: dict[str, Any] = {"available": False}
    try:
        import torch

        cuda_avail = bool(torch.cuda.is_available())
        cuda_info["available"] = cuda_avail
        cuda_info["torch_cuda_version"] = torch.version.cuda
        if cuda_avail:
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            cuda_info.update(
                {
                    "device_count": int(torch.cuda.device_count()),
                    "device_name": str(props.name),
                    "total_vram_mb": round(total_bytes / (1024**2), 1),
                    "free_vram_mb": round(free_bytes / (1024**2), 1),
                }
            )
    except Exception as exc:
        cuda_info["error"] = repr(exc)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": pkg_versions,
        "cuda": cuda_info,
    }


def full_workspace_snapshot() -> dict[str, Any]:
    """Snapshot both worktree and read-only main repo + gitignore check + environment."""
    return {
        "worktree_git": git_snapshot(WORKTREE_ROOT),
        "main_repo_git": git_snapshot(MAIN_REPO_ROOT),
        "tmp_gitignore": verify_tmp_gitignored(WORKTREE_ROOT),
        "env": env_snapshot(),
    }
