"""Vintage store: immutability, hashing, and the require_vintage gate."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from data.ingestion.vintage import (
    MANIFEST_SCHEMA_VERSION,
    VintageError,
    VintageStore,
    canonical_frame_hash,
    load_manifest,
    normalize_raw_bars,
    raw_bars_hash,
    require_vintage,
    save_manifest,
    snapshot_digest,
    verify_panel_hash,
)


def _bars(n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-02", periods=n),
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": rng.integers(1_000, 2_000, n).astype(float),
        }
    )


def _manifest(store: VintageStore, vid: str, frames: dict[str, pd.DataFrame]) -> dict:
    recs = {t: store.write_raw_bars(vid, "1d", t, f) for t, f in frames.items()}
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "vintage_id": vid,
        "raw": {
            "1d": {
                "tickers": recs,
                "snapshot_sha256": snapshot_digest({t: r["sha256"] for t, r in recs.items()}),
            }
        },
        "blobs": {},
    }


def test_raw_hash_ignores_row_order_dtype_and_extra_columns():
    a = _bars()
    b = a.sample(frac=1.0, random_state=1).assign(ticker="X")
    b["volume"] = b["volume"].astype("float32").astype("float64")
    assert raw_bars_hash(a) == raw_bars_hash(b)


def test_raw_hash_changes_with_one_price_bit():
    a = _bars()
    b = a.copy()
    b.loc[5, "close"] = np.nextafter(b.loc[5, "close"], np.inf)
    assert raw_bars_hash(a) != raw_bars_hash(b)


def test_panel_hash_quantised_absorbs_last_bit_noise_but_not_real_change():
    df = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=50), "pair": "A|B", "z": np.linspace(-2, 2, 50)})
    noisy = df.copy()
    noisy["z"] = np.nextafter(noisy["z"], np.inf)
    assert canonical_frame_hash(df, sort_by=["pair", "date"], quantize=True) == canonical_frame_hash(
        noisy, sort_by=["pair", "date"], quantize=True
    )
    moved = df.copy()
    moved.loc[10, "z"] += 1e-6
    assert canonical_frame_hash(df, sort_by=["pair", "date"], quantize=True) != canonical_frame_hash(
        moved, sort_by=["pair", "date"], quantize=True
    )
    with pytest.raises(VintageError):
        verify_panel_hash(moved, canonical_frame_hash(df, sort_by=["pair", "date"], quantize=True), sort_by=["pair", "date"])


def test_write_is_idempotent_and_refuses_mutation(tmp_path):
    store = VintageStore(str(tmp_path))
    f = _bars()
    r1 = store.write_raw_bars("v1", "1d", "AAA", f)
    r2 = store.write_raw_bars("v1", "1d", "AAA", f)
    assert r1 == r2
    with pytest.raises(VintageError):
        store.write_raw_bars("v1", "1d", "AAA", _bars(seed=1))
    with pytest.raises(VintageError):
        store.write_raw_bars("v1", "1d", "EMPTY", f.iloc[0:0])


def test_require_vintage_passes_then_detects_corruption_and_missing(tmp_path):
    store = VintageStore(str(tmp_path))
    m = _manifest(store, "v1", {"AAA": _bars(), "BBB": _bars(seed=2)})
    path = os.path.join(str(tmp_path), "m.json")
    save_manifest(m, path)
    m = load_manifest(path)
    require_vintage(m, store, expected_id="v1", deep=True)
    with pytest.raises(VintageError):
        require_vintage(m, store, expected_id="other")

    os.replace(store.ticker_path("v1", "1d", "AAA"), store.ticker_path("v1", "1d", "AAA") + ".bak")
    with pytest.raises(VintageError, match="missing"):
        require_vintage(m, store)
    os.replace(store.ticker_path("v1", "1d", "AAA") + ".bak", store.ticker_path("v1", "1d", "AAA"))

    normalize_raw_bars(_bars(seed=9)).to_parquet(store.ticker_path("v1", "1d", "AAA"), index=False)
    require_vintage(m, store)  # shallow gate does not re-hash
    with pytest.raises(VintageError, match="hash mismatch"):
        require_vintage(m, store, deep=True)


def test_read_raw_bars_fails_hard_on_missing_requested_names(tmp_path):
    store = VintageStore(str(tmp_path))
    m = _manifest(store, "v1", {"AAA": _bars()})
    got = store.read_raw_bars("v1", "1d", ["AAA"], manifest=m)
    assert list(got) == ["AAA"]
    with pytest.raises(VintageError, match="not in snapshot"):
        store.read_raw_bars("v1", "1d", ["AAA", "ZZZ"], manifest=m)


def test_tampered_manifest_digest_is_rejected(tmp_path):
    store = VintageStore(str(tmp_path))
    m = _manifest(store, "v1", {"AAA": _bars()})
    m["raw"]["1d"]["tickers"]["AAA"]["sha256"] = "0" * 64
    with pytest.raises(VintageError, match="digest"):
        require_vintage(m, store)


def test_mirror_copies_vintage(tmp_path):
    src = VintageStore(os.path.join(str(tmp_path), "a"))
    src.write_raw_bars("v1", "1d", "AAA", _bars())
    dst_root = os.path.join(str(tmp_path), "b")
    assert src.mirror_to("v1", dst_root) == 1
    assert src.mirror_to("v1", dst_root) == 0
    assert os.path.isfile(VintageStore(dst_root).ticker_path("v1", "1d", "AAA"))


def test_parallel_pair_panel_matches_serial():
    import numpy as np
    import pandas as pd
    from itertools import combinations

    from backtest.s2_coint.vintage_build import build_pair_panel_parallel
    from data.processing.s2_coint_store import build_pair_panel

    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=400)
    ohlc = {}
    for t in "ABCDEF":
        c = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
        ohlc[t] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c}, index=idx)
    pairs = list(combinations(sorted(ohlc), 2))
    kw = dict(ols_window=60, z_window=20, hl_window=60, include_adf_pvalue=False)
    a = build_pair_panel(ohlc, pairs, **kw)
    b = build_pair_panel_parallel(ohlc, pairs, n_jobs=2, **kw)
    pd.testing.assert_frame_equal(a, b)
