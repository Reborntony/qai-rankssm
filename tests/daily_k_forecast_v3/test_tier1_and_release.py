"""Tier 1 blind holdout, public data converter, paper integrity, and open-source release tests.

Covers (with explicit RED / GREEN / Reverse-RED verification):
1. Tier 2 sealed boundary guard (`> 2026-12-17` hard PermissionError) and Tier 1 lock constants.
2. Pre-unseal cryptographic lock bundle verification (GREEN on intact bundle; Reverse-RED on
   missing bundle, `tier2_sealed=False`, 1-byte checkpoint tamper, and missing artifact).
3. Static AST/source verification that `tier1_lock._metadata_only_tier1_inventory` reads ONLY
   `(code, date)` columns before unsealing (zero OHLC/return/label reads).
4. Offline public A-share OHLCVA converter (`AkShare`, `Baostock`, `Tushare`, `canonical`) unit
   scaling, halt filtering, A-share prefix filtering, max_date sealing, and duplicate rejection.
5. Deterministic zero-external-data synthetic panel generation, validation (+ Reverse-RED corrupt
   OHLC rejection), and end-to-end V3.2 cross-sectional forward pass + rescoring smoke check.
6. Release hygiene scanner (`audit_staged_release`) with Reverse-RED checks catching forbidden
   weight/data extensions, injected drive-path leaks, and non-Apache licenses.
7. Live artifact verification (cleanly skipped when optional private `tmp/` archives are absent
   in standalone public release): Tier 1 lock/parity/adjustment/date-window audit, arXiv paper
   double-blind & spec consistency, and staged Apache-2.0 release SHA-256 & zero-remote hygiene.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import re
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from daily_k_forecast_v3.config import (
    HORIZON,
    LOOKBACK_DEFAULT,
    MIN_STOCKS_PER_DAY,
    WORKTREE_ROOT,
    sha256_file,
)
from daily_k_forecast_v3.dataset import prepare_panel_v3
from daily_k_forecast_v3.public_data_builder import (
    PUBLIC_PANEL_COLUMNS,
    convert_public_daily_bars,
    convert_public_daily_frame,
    generate_synthetic_panel,
    validate_public_panel,
)
from daily_k_forecast_v3.tier1_holdout_eval import (
    TIER1_FOLD_ID,
    assert_tier2_sealed,
    verify_tier1_lock_bundle,
)
from daily_k_forecast_v3.tier1_lock import (
    TIER1_EXPECTED_H5_ORIGINS,
    TIER1_LAST_ORIGIN_DATE,
    TIER1_LAST_SESSION_DATE,
    TIER1_LOCK_BUNDLE_PATH,
    TIER1_OUTPUT_DIR,
    TIER1_START_DATE,
    TIER2_SEALED_AFTER_DATE,
    _metadata_only_tier1_inventory,
)
from daily_k_forecast_v3.v32_cross_sectional import (
    CrossSectionalSpatialForecasterV32,
    compute_causal_cross_sectional_context,
    fit_v32_context_standardizer,
)

try:
    from daily_k_forecast_v3 import package_release as _package_release
except ImportError:  # Excluded inside the staged public release itself
    _package_release = None


# ---------------------------------------------------------------------------
# 1. Tier 2 Sealed Boundary Guard & Lock Constants (GREEN + Reverse-RED)
# ---------------------------------------------------------------------------
def test_tier2_seal_guard_and_reverse_red() -> None:
    """Dates <= 2026-12-17 pass; ANY date > 2026-12-17 MUST raise PermissionError."""
    assert TIER1_START_DATE == 20260928
    assert TIER1_LAST_ORIGIN_DATE == 20261210
    assert TIER1_LAST_SESSION_DATE == 20261217
    assert TIER1_EXPECTED_H5_ORIGINS == 49
    assert TIER2_SEALED_AFTER_DATE == 20261217

    # GREEN: Tier 1 dates and empty arrays are permitted
    assert_tier2_sealed([])
    assert_tier2_sealed(np.array([20260401, 20260924, 20260928, 20261210, 20261217], dtype=np.int64))

    # Reverse-RED: first Tier 2 date (2026-12-18) or any future session MUST be blocked
    with pytest.raises(PermissionError, match="TIER 2 SEAL VIOLATION"):
        assert_tier2_sealed(np.array([20260928, 20261217, 20261218], dtype=np.int64))
    with pytest.raises(PermissionError, match="TIER 2 SEAL VIOLATION"):
        assert_tier2_sealed([20270104])


# ---------------------------------------------------------------------------
# 2. Pre-Unseal Cryptographic Lock Verification (GREEN + Reverse-RED Tamper)
# ---------------------------------------------------------------------------
def test_tier1_lock_bundle_verification_and_reverse_red_tamper(tmp_path: Path) -> None:
    """Lock verifier accepts intact artifacts and catches tamper/missing/unsealed bundles."""
    ckpt_a = tmp_path / "model_seed7.pt"
    ckpt_b = tmp_path / "model_seed19.pt"
    ckpt_a.write_bytes(b"frozen_weights_seed7_v1")
    ckpt_b.write_bytes(b"frozen_weights_seed19_v1")

    bundle = {
        "tier1_lock_bundle_sha256": "0" * 64,
        "locked_at_utc": "2026-12-19T00:00:00+00:00",
        "approval_record": {"tier2_sealed": True, "tier2_sealed_after_date": 20261217},
        "frozen_fold_2026_checkpoints": {
            "seed_7": {"path": str(ckpt_a.resolve()), "sha256": sha256_file(ckpt_a)},
            "seed_19": {"path": str(ckpt_b.resolve()), "sha256": sha256_file(ckpt_b)},
        },
    }
    bundle_path = tmp_path / "tier1_lock_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    # GREEN: intact bundle verifies 2/2 files
    parsed, report = verify_tier1_lock_bundle(bundle_path)
    assert report["passed"] is True
    assert report["locked_files_verified"] == 2
    assert report["mismatches"] == 0
    assert parsed["approval_record"]["tier2_sealed"] is True

    # Reverse-RED 1: missing lock bundle raises PermissionError
    with pytest.raises(PermissionError, match="REFUSING TO UNSEAL TIER 1"):
        verify_tier1_lock_bundle(tmp_path / "nonexistent_lock.json")

    # Reverse-RED 2: tier2_sealed=False raises PermissionError
    unsealed_path = tmp_path / "unsealed_lock.json"
    bad_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    bad_bundle["approval_record"]["tier2_sealed"] = False
    unsealed_path.write_text(json.dumps(bad_bundle), encoding="utf-8")
    with pytest.raises(PermissionError, match="tier2_sealed=True"):
        verify_tier1_lock_bundle(unsealed_path)

    # Reverse-RED 3: 1-byte checkpoint tamper MUST fail verification
    ckpt_a.write_bytes(b"frozen_weights_seed7_v2")
    with pytest.raises(RuntimeError, match="Tier 1 lock verification FAILED"):
        verify_tier1_lock_bundle(bundle_path)

    # Restore ckpt_a, then Reverse-RED 4: deleted artifact MUST fail verification
    ckpt_a.write_bytes(b"frozen_weights_seed7_v1")
    ckpt_b.unlink()
    with pytest.raises(RuntimeError, match="missing"):
        verify_tier1_lock_bundle(bundle_path)


# ---------------------------------------------------------------------------
# 3. Static Audit: Pre-Unseal Inventory Reads Strictly (code, date) Only
# ---------------------------------------------------------------------------
def test_tier1_lock_metadata_only_source_invariant() -> None:
    """Ensure _metadata_only_tier1_inventory never passes OHLC/price/return columns to Parquet read."""
    src = inspect.getsource(_metadata_only_tier1_inventory)
    tree = ast.parse(src)

    read_table_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "read_table":
            kw = {k.arg: k.value for k in node.keywords}
            assert "columns" in kw, "pq.read_table in lock inventory must explicitly pass columns=[...]"
            col_node = kw["columns"]
            assert isinstance(col_node, (ast.List, ast.Tuple)), "columns argument must be explicit list/tuple"
            col_src = ast.unparse(col_node)
            for forbidden in ("open", "high", "low", "close", "raw_close", "volume", "amount", "target", "ret"):
                assert forbidden not in col_src.lower(), f"Forbidden column {forbidden!r} read during lock: {col_src}"
            read_table_calls.append(col_src)

    assert len(read_table_calls) >= 1, "Expected at least one metadata-only pq.read_table call"


# ---------------------------------------------------------------------------
# 4. Offline Public A-Share Data Converter (AkShare / Baostock / Tushare)
# ---------------------------------------------------------------------------
def test_public_data_builder_schemas_and_unit_conversion(tmp_path: Path) -> None:
    """Verify auto-detection, unit normalization, halt/prefix/date filtering, and duplicate guard."""
    # 4a. AkShare Chinese columns with volume in lots (100 shares)
    ak_df = pd.DataFrame(
        {
            "股票代码": ["000001", "000001", "830001"],
            "日期": ["2024-01-02", "2024-01-03", "2024-01-02"],
            "开盘": [10.0, 10.2, 5.0],
            "最高": [10.5, 10.6, 5.2],
            "最低": [9.8, 10.0, 4.9],
            "收盘": [10.2, 10.4, 5.1],
            "成交量": [1000.0, 1200.0, 500.0],  # lots -> 100,000 / 120,000 shares
            "成交额": [1020000.0, 1248000.0, 255000.0],  # CNY -> implied VWAP = 10.20 / 10.40
        }
    )
    out_ak, audit_ak = convert_public_daily_frame(ak_df, schema="auto")
    assert audit_ak["detected_schema"] == "akshare"
    assert audit_ak["volume_scale_applied"] == 100.0
    assert audit_ak["non_a_share_dropped"] == 1
    assert list(out_ak.columns) == list(PUBLIC_PANEL_COLUMNS)
    assert len(out_ak) == 2
    assert np.allclose(out_ak["physical_volume"].to_numpy(), [100000.0, 120000.0])

    # 4b. Baostock schema with exchange prefix and halted tradestatus=0 row
    bs_df = pd.DataFrame(
        {
            "code": ["sh.600000", "sh.600000", "sz.300750"],
            "date": ["2024-01-02", "2024-01-03", "2024-01-02"],
            "open": [8.0, 8.0, 150.0],
            "high": [8.2, 8.0, 155.0],
            "low": [7.9, 8.0, 149.0],
            "close": [8.1, 8.0, 152.0],
            "volume": [200000.0, 0.0, 50000.0],  # shares
            "amount": [1620000.0, 0.0, 7600000.0],
            "tradestatus": [1, 0, 1],
        }
    )
    out_bs, audit_bs = convert_public_daily_frame(bs_df, schema="auto")
    assert audit_bs["detected_schema"] == "baostock"
    assert audit_bs["halted_tradestatus_dropped"] == 1
    assert set(out_bs["code"].tolist()) == {"600000", "300750"}

    # 4c. Tushare schema (lots + thousand CNY) + max_date cutoff + file-based CLI converter
    ts_df = pd.DataFrame(
        {
            "ts_code": ["688001.SH", "688001.SH"],
            "trade_date": [20260924, 20260928],
            "open": [20.0, 21.0],
            "high": [20.8, 21.5],
            "low": [19.8, 20.5],
            "close": [20.5, 21.2],
            "vol": [500.0, 600.0],  # lots -> 50,000 shares
            "amount": [1025.0, 1272.0],  # thousand CNY -> 1,025,000 CNY
        }
    )
    csv_in = tmp_path / "tushare_sample.csv"
    ts_df.to_csv(csv_in, index=False)
    pq_out = tmp_path / "tushare_canonical.parquet"
    file_audit = convert_public_daily_bars(csv_in, pq_out, schema="auto", max_date=20260924)
    assert file_audit["detected_schema"] == "tushare"
    assert file_audit["amount_scale_applied"] == 1000.0
    assert file_audit["volume_scale_applied"] == 100.0
    assert file_audit["output_validation"]["rows"] == 1
    assert file_audit["output_validation"]["date_last"] == 20260924

    # Reverse-RED: duplicate (code, date) keys MUST fail under strict default deduplicate="error"
    dup_df = pd.concat([ak_df.iloc[:1], ak_df.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        convert_public_daily_frame(dup_df, schema="akshare", deduplicate="error")


# ---------------------------------------------------------------------------
# 5. Deterministic Synthetic Panel + V3.2 Zero-Data E2E Smoke (+ Reverse-RED)
# ---------------------------------------------------------------------------
def test_synthetic_panel_determinism_and_e2e_v32_smoke(tmp_path: Path) -> None:
    """Zero-private-data synthetic panel is bit-deterministic and runs V3.2 end-to-end cleanly."""
    p1 = tmp_path / "syn1.parquet"
    p2 = tmp_path / "syn2.parquet"
    df1, meta1 = generate_synthetic_panel(p1, n_stocks=36, n_sessions=90, seed=42)
    df2, meta2 = generate_synthetic_panel(p2, n_stocks=36, n_sessions=90, seed=42)

    assert meta1["output_sha256"] == meta2["output_sha256"]
    pd.testing.assert_frame_equal(df1, df2)
    val = validate_public_panel(p1)
    assert val["valid"] is True
    assert val["stocks"] == 36
    assert val["weekend_sessions"] == 0
    assert val["duplicate_keys"] == 0
    assert val["unit_warning"] is None

    # Reverse-RED: corrupt OHLC bar (high < close) MUST be rejected by validate_public_panel
    bad_df = df1.copy()
    bad_df.loc[0, "high"] = bad_df.loc[0, "close"] - 1.0
    with pytest.raises(ValueError, match="OHLC high"):
        validate_public_panel(bad_df)

    # Zero-external-data V3.2 cross-sectional context + forward pass smoke check
    panel = prepare_panel_v3(p1, horizon=HORIZON)
    ctx = compute_causal_cross_sectional_context(panel)
    assert ctx.cs_features.shape == (len(panel.rows), 24)
    assert ctx.market_temp.shape == (len(panel.rows), 15)
    assert np.isfinite(ctx.cs_features).all() and np.isfinite(ctx.market_temp).all()

    # Build a small batch from a single eligible date and run CrossSectionalSpatialForecasterV32
    dates = panel.rows["stock_date_int"].to_numpy()
    valid_mask = panel.rows["segment_age"].to_numpy() >= (LOOKBACK_DEFAULT - 1)
    last_dates = np.unique(dates[valid_mask])
    assert len(last_dates) >= 10
    target_date = int(last_dates[-6])
    idx = np.flatnonzero(valid_mask & (dates == target_date))
    assert len(idx) >= MIN_STOCKS_PER_DAY

    # Fit context standardizer on earlier rows only
    train_idx = np.flatnonzero(valid_mask & (dates < target_date))
    std_ctx = fit_v32_context_standardizer(panel, ctx, train_idx, lookback=LOOKBACK_DEFAULT)
    cs_norm = std_ctx.transform_cs(ctx.cs_features)
    mkt_norm = std_ctx.transform_mkt(ctx.market_temp)

    offsets = np.arange(-LOOKBACK_DEFAULT + 1, 1, dtype=np.int64)
    win_idx = idx[:, None] + offsets[None, :]
    daily_x = torch.from_numpy(panel.x[win_idx].astype(np.float32))
    daily_x = torch.nan_to_num(daily_x, nan=0.0, posinf=0.0, neginf=0.0)
    cs_w = torch.from_numpy(cs_norm[win_idx].astype(np.float32))
    mkt_w = torch.from_numpy(mkt_norm[win_idx].astype(np.float32))
    date_ids = torch.zeros(len(idx), dtype=torch.long)

    torch.manual_seed(7)
    model = CrossSectionalSpatialForecasterV32(
        n_daily_features=daily_x.shape[-1],
        horizon=HORIZON,
        cs_dim=cs_w.shape[-1],
        mkt_dim=mkt_w.shape[-1],
        use_cs_context=True,
        use_cs_attn=True,
        use_film=True,
    )
    model.eval()
    with torch.no_grad():
        out = model(daily_x, None, x_cs=cs_w, x_mkt=mkt_w, mkt_t=mkt_w[:, -1, :], date_ids=date_ids)
    # Verify finite outputs, non-negative OHLC wick excursions, and monotonic quantiles (B, H, 5, 3)
    q = out.quantiles
    assert q.shape == (len(idx), HORIZON, 5, 3)
    assert torch.isfinite(q).all() and torch.isfinite(out.direction_logits).all()
    assert (q[:, :, 1, 1] >= -1e-6).all() and (q[:, :, 2, 1] >= -1e-6).all()
    assert (q[:, :, :, 0] <= q[:, :, :, 1] + 1e-6).all() and (q[:, :, :, 1] <= q[:, :, :, 2] + 1e-6).all()


# ---------------------------------------------------------------------------
# 6. Release Sanitizer & Leak Scanner (GREEN + Reverse-RED Leak Injection)
# ---------------------------------------------------------------------------
def test_release_hygiene_audit_and_reverse_red_leak_detection(tmp_path: Path) -> None:
    """Verify audit_staged_release passes clean staging and catches binary/text/license violations."""
    if _package_release is None:
        pytest.skip("Internal package_release.py is intentionally excluded from public release")

    stage = tmp_path / "clean_release"
    stage.mkdir()
    (stage / "LICENSE").write_text(_package_release.APACHE_2_0_LICENSE, encoding="utf-8")
    (stage / "NOTICE").write_text("Notice text\n", encoding="utf-8")
    (stage / "README.md").write_text("# Clean Release\n", encoding="utf-8")
    (stage / "CITATION.cff").write_text("cff-version: 1.2.0\n", encoding="utf-8")
    (stage / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (stage / "requirements.txt").write_text("numpy>=2.0.0\n", encoding="utf-8")
    ci = stage / ".github" / "workflows" / "ci.yml"
    ci.parent.mkdir(parents=True)
    ci.write_text("name: CI\n", encoding="utf-8")
    pkg = stage / "daily_k_forecast_v3"
    pkg.mkdir()
    (pkg / "clean_mod.py").write_text("VALUE = 42\n", encoding="utf-8")

    # GREEN: clean release passes with zero leaks
    rep = _package_release.audit_staged_release(stage)
    assert rep["passed"] is True
    assert rep["forbidden_binary_files"] == []
    assert rep["text_leaks"] == []

    # Reverse-RED 1: forbidden weight or raw data file MUST be caught
    bad_weight = stage / "leaked_weights.safetensors"
    bad_weight.write_bytes(b"fake_safetensors")
    with pytest.raises(RuntimeError, match="Release hygiene audit FAILED"):
        _package_release.audit_staged_release(stage)
    bad_weight.unlink()

    bad_pq = stage / "raw_market.parquet"
    bad_pq.write_bytes(b"PAR1")
    with pytest.raises(RuntimeError, match="Release hygiene audit FAILED"):
        _package_release.audit_staged_release(stage)
    bad_pq.unlink()

    # Reverse-RED 2: private drive path string constructed dynamically MUST be caught
    leaked_py = pkg / "leak_check.py"
    synthetic_leak = "PATH = '" + chr(72) + ":" + chr(92) + "private_dir'\n"
    leaked_py.write_text(synthetic_leak, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Release hygiene audit FAILED"):
        _package_release.audit_staged_release(stage)
    leaked_py.unlink()

    # Reverse-RED 3: non-Apache LICENSE MUST be caught
    (stage / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Release hygiene audit FAILED"):
        _package_release.audit_staged_release(stage)


# ---------------------------------------------------------------------------
# 7. Live Tier 1 Lock, Parity, Adjustment & Date-Window Integrity
# ---------------------------------------------------------------------------
def test_live_tier1_holdout_and_lock_integrity() -> None:
    """Audit live Tier 1 artifacts when present in dev worktree (skips cleanly if unbundled)."""
    if not TIER1_LOCK_BUNDLE_PATH.is_file():
        pytest.skip("Private Tier 1 raw artifact directory not bundled in standalone public release")

    bundle, lock_rep = verify_tier1_lock_bundle(TIER1_LOCK_BUNDLE_PATH)
    assert lock_rep["passed"] is True
    assert lock_rep["mismatches"] == 0
    assert lock_rep["locked_files_verified"] >= 79
    assert bundle["approval_record"]["tier2_sealed"] is True
    assert bundle["tier1_feed_metadata_only_inventory"]["zero_price_or_return_columns_read"] is True
    assert bundle["tier1_feed_metadata_only_inventory"]["tier1_h5_origin_count"] == TIER1_EXPECTED_H5_ORIGINS

    parity = json.loads((TIER1_OUTPUT_DIR / "tier1_parity_audit.json").read_text(encoding="utf-8"))
    assert set(parity.keys()) == {"panel_512_fixed", "expanded_1500_asof"}
    parity_checks = [entry for u_dict in parity.values() for entry in u_dict.values()]
    assert len(parity_checks) == 13
    assert all(entry["passed"] is True for entry in parity_checks)

    adj = json.loads((TIER1_OUTPUT_DIR / "tier1_adjustment_audit.json").read_text(encoding="utf-8"))
    assert adj["single_consistent_feed_zero_splicing"] is True
    assert float(adj["unit_verification"]["max_abs_close_minus_raw_x_factor"]) == 0.0

    summary = pd.read_csv(TIER1_OUTPUT_DIR / "tier1_summary.csv")
    assert len(summary) == 26
    assert set(summary["universe"].unique()) == {"panel_512_fixed", "expanded_1500_asof"}
    # prev_close_flat must never emit fake RankIC
    flat_rows = summary[summary["model_name"] == "prev_close_flat"]
    assert len(flat_rows) == 2 and flat_rows["h5_close_rank_ic"].isna().all()
    # Every non-flat model has exact 49 valid H5 dates
    non_flat = summary[summary["model_name"] != "prev_close_flat"]
    assert (non_flat["valid_ic_dates"] == TIER1_EXPECTED_H5_ORIGINS).all()

    # Check every Tier 1 prediction Parquet stays strictly inside [20260928, 20261217]
    pqs = sorted(TIER1_OUTPUT_DIR.rglob("*.parquet"))
    assert len(pqs) == 60
    for pq_path in pqs:
        dates = pd.read_parquet(pq_path, columns=["stock_date"])["stock_date"].astype(int).to_numpy()
        assert int(dates.min()) == TIER1_START_DATE, f"Unexpected min date in {pq_path.name}"
        assert int(dates.max()) == TIER1_LAST_SESSION_DATE, f"Unexpected max date in {pq_path.name}"
        assert_tier2_sealed(dates)


# ---------------------------------------------------------------------------
# 8. Paper Double-Blind Anonymization & Protocol Spec Consistency
# ---------------------------------------------------------------------------
def _extract_pdf_text_streams(pdf_path: Path) -> str:
    raw = pdf_path.read_bytes()
    chunks = [raw.decode("latin-1", errors="ignore")]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        try:
            chunks.append(zlib.decompress(m.group(1)).decode("latin-1", errors="ignore"))
        except Exception:
            pass
    return "\n".join(chunks)


def test_live_paper_double_blind_and_spec_consistency() -> None:
    """Verify arXiv paper sources & compiled PDFs (double-blind clean, exact authors, spec-consistent)."""
    paper_dir = WORKTREE_ROOT / "paper_v3"
    if not paper_dir.is_dir():
        paper_dir = WORKTREE_ROOT / "paper"
    if not paper_dir.is_dir():
        pytest.skip("Paper directory not present")

    anon_tex = (paper_dir / "main_anonymous.tex").read_text(encoding="utf-8")
    named_tex = (paper_dir / "main_named.tex").read_text(encoding="utf-8")
    body_tex = (paper_dir / "main_body.tex").read_text(encoding="utf-8")
    bib_tex = (paper_dir / "references.bib").read_text(encoding="utf-8")

    # Approved author metadata MUST appear in main_named.tex
    for required_tok in ("VeryVale Hu", "Ge Husen", "Wang xiaolong", "FutuData Company", "iFLYTEK", "veryvale@gmail.com"):
        assert required_tok in named_tex, f"Missing approved author token {required_tok!r} in main_named.tex"

    # Double-blind checks: ZERO author/affiliation/email tokens in main_anonymous.tex, main_body.tex, references.bib
    blind_forbidden = ("VeryVale", "Husen", "xiaolong", "FutuData", "iFLYTEK", "veryvale@", "2431199848@", "wxl@outlook")
    for fname, content in (
        ("main_anonymous.tex", anon_tex),
        ("main_body.tex", body_tex),
        ("references.bib", bib_tex),
    ):
        for tok in blind_forbidden:
            assert tok.lower() not in content.lower(), f"Double-blind leak {tok!r} found in {fname}"

    # Spec consistency: MIN_STOCKS_PER_DAY == 30, exact fusion weight grid, and zero -0.0000 formatting bugs
    assert MIN_STOCKS_PER_DAY == 30
    assert r"\ge 20" not in body_tex, "main_body.tex must state >= 30 valid stocks (MIN_STOCKS_PER_DAY == 30)"
    assert r"\ge 30" in body_tex, "main_body.tex must state >= 30 valid stocks"
    assert r"\{0, 0.2, \dots, 1.0\}" not in body_tex, "main_body.tex must state exact fusion weight grid {0.0, 0.2, 0.3, ..., 0.8, 1.0}"
    for tf in sorted(paper_dir.rglob("*.tex")):
        assert "-0.0000" not in tf.read_text(encoding="utf-8"), f"-0.0000 found in {tf.name}"

    # Verify compiled PDFs exist and main_anonymous.pdf has zero author leaks in raw+FlateDecode streams
    anon_pdf = paper_dir / "main_anonymous.pdf"
    named_pdf = paper_dir / "main_named.pdf"
    assert anon_pdf.is_file() and anon_pdf.stat().st_size > 100_000
    assert named_pdf.is_file() and named_pdf.stat().st_size > 100_000
    anon_stream_text = _extract_pdf_text_streams(anon_pdf).lower()
    for tok in blind_forbidden:
        assert tok.lower() not in anon_stream_text, f"Double-blind leak {tok!r} in main_anonymous.pdf stream"


# ---------------------------------------------------------------------------
# 9. Staged Apache-2.0 Open-Source Release Integrity & Zero-Remote Hygiene
# ---------------------------------------------------------------------------
def test_live_staged_release_hygiene() -> None:
    """Verify the staged public Apache-2.0 release has valid SHA-256 manifest, zero leaks, and zero git remotes."""
    # Works both when run from dev worktree (checks sibling ../xtai-fm-v3-release) AND when run inside the release itself
    if (WORKTREE_ROOT / "RELEASE_SHA256.txt").is_file():
        release_dir = WORKTREE_ROOT
    else:
        release_dir = WORKTREE_ROOT.parent / "xtai-fm-v3-release"
    if not (release_dir / "RELEASE_SHA256.txt").is_file():
        pytest.skip("Staged release directory not present")

    # 1. Verify Apache-2.0 LICENSE
    lic = (release_dir / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic and "Version 2.0, January 2004" in lic

    # 2. Verify RELEASE_SHA256.txt matches every listed file on disk
    manifest_lines = [
        ln.strip()
        for ln in (release_dir / "RELEASE_SHA256.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(manifest_lines) >= 100
    for ln in manifest_lines:
        expected_hex, rel_path = re.split(r"\s+", ln, maxsplit=1)
        rel_path = rel_path.lstrip("*").replace("\\", "/")
        fp = release_dir / rel_path
        assert fp.is_file(), f"Missing release file listed in RELEASE_SHA256.txt: {rel_path}"
        assert sha256_file(fp) == expected_hex.lower(), f"SHA-256 mismatch in release for {rel_path}"

    # 3. Verify zero forbidden weight/raw-data extensions anywhere in release (excluding .git and tmp/)
    forbidden_exts = {".pt", ".pth", ".safetensors", ".parquet", ".npy", ".npz", ".ckpt", ".pkl", ".pickle", ".db", ".sqlite"}
    for item in release_dir.rglob("*"):
        if not item.is_file():
            continue
        if ".git" in item.parts or "tmp" in item.parts or ".pytest_cache" in item.parts:
            continue
        assert item.suffix.lower() not in forbidden_exts, f"Forbidden binary/data artifact in release: {item.name}"

    # 4. Verify any configured git remote only points to the public qai-rankssm repo
    if (release_dir / ".git").is_dir():
        rem = subprocess.run(["git", "-C", str(release_dir), "remote", "-v"], capture_output=True, text=True, check=False)
        for rline in rem.stdout.strip().splitlines():
            assert "qai-rankssm" in rline.lower(), f"Unexpected non-release git remote: {rline}"

    # 5. If running from dev worktree where package_release is available, run full hygiene scanner too
    if _package_release is not None and release_dir != WORKTREE_ROOT:
        rep = _package_release.audit_staged_release(release_dir)
        assert rep["passed"] is True
        assert rep["text_leaks"] == []
        assert rep["forbidden_binary_files"] == []
