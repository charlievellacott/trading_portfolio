"""Unit tests for the Yahoo-unavailable ticker registry (no live network)."""
from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import data.ingestion.equity_fetcher as equity_fetcher
from data.ingestion.equity_fetcher import (
    MAX_RETRIES,
    UNAVAILABLE_FILENAME,
    UNAVAILABLE_TTL_DAYS,
    fetch_ohlcv,
    is_yahoo_unavailable,
)

START = "2020-01-01"
END = "2020-06-01"


def _patch_download(monkeypatch: pytest.MonkeyPatch, fn) -> None:
    monkeypatch.setattr(equity_fetcher.yf, "download", fn)
    monkeypatch.setattr(equity_fetcher.time, "sleep", lambda *_args, **_kwargs: None)


def _empty_download(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"n": 0}

    def _download(*_args, **_kwargs) -> pd.DataFrame:
        calls["n"] += 1
        return pd.DataFrame()

    _patch_download(monkeypatch, _download)
    return calls


def _write_registry(cache_dir: str, ticker: str, *, age_days: int) -> None:
    recorded_at = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=age_days)
    frame = pd.DataFrame(
        {
            "ticker": [ticker],
            "recorded_at": [recorded_at],
            "reason": ["empty_download"],
        }
    )
    frame.to_parquet(os.path.join(cache_dir, UNAVAILABLE_FILENAME), index=False)


def _bars() -> pd.DataFrame:
    index = pd.to_datetime(["2020-01-02"])
    index.name = "Date"
    return pd.DataFrame(
        {
            "Open": [10.0],
            "High": [11.0],
            "Low": [9.0],
            "Close": [10.5],
            "Volume": [1000],
        },
        index=index,
    )


def test_empty_download_is_recorded_and_not_retried(tmp_path, monkeypatch) -> None:
    cache_dir = str(tmp_path)
    calls = _empty_download(monkeypatch)

    first = fetch_ohlcv("AABA", START, END, cache_dir=cache_dir)
    assert first.empty
    assert calls["n"] == 1
    assert is_yahoo_unavailable("AABA", cache_dir=cache_dir)

    second = fetch_ohlcv("aaba", START, END, cache_dir=cache_dir)
    assert second.empty
    assert calls["n"] == 1

    registry = pd.read_parquet(os.path.join(cache_dir, UNAVAILABLE_FILENAME))
    assert set(registry["ticker"]) == {"AABA"}
    assert set(registry["reason"]) == {"empty_download"}


def test_expired_unavailable_ticker_is_fetched_again(tmp_path, monkeypatch) -> None:
    cache_dir = str(tmp_path)
    _write_registry(cache_dir, "AABA", age_days=UNAVAILABLE_TTL_DAYS + 1)
    assert not is_yahoo_unavailable("AABA", cache_dir=cache_dir)

    calls = _empty_download(monkeypatch)
    panel = fetch_ohlcv("AABA", START, END, cache_dir=cache_dir)
    assert panel.empty
    assert calls["n"] == 1
    assert is_yahoo_unavailable("AABA", cache_dir=cache_dir)


def test_force_refresh_calls_yahoo_despite_registry(tmp_path, monkeypatch) -> None:
    cache_dir = str(tmp_path)
    calls = _empty_download(monkeypatch)

    fetch_ohlcv("AABA", START, END, cache_dir=cache_dir)
    assert calls["n"] == 1
    fetch_ohlcv("AABA", START, END, cache_dir=cache_dir)
    assert calls["n"] == 1

    panel = fetch_ohlcv(
        "AABA",
        START,
        END,
        cache_dir=cache_dir,
        force_refresh=True,
    )
    assert panel.empty
    assert calls["n"] == 2


def test_download_exception_retries_then_records(tmp_path, monkeypatch) -> None:
    cache_dir = str(tmp_path)
    calls = {"n": 0}

    def _download(*_args, **_kwargs):
        calls["n"] += 1
        raise RuntimeError("timeout")

    _patch_download(monkeypatch, _download)

    panel = fetch_ohlcv("AABA", START, END, cache_dir=cache_dir)
    assert panel.empty
    assert calls["n"] == MAX_RETRIES
    assert is_yahoo_unavailable("AABA", cache_dir=cache_dir)

    registry = pd.read_parquet(os.path.join(cache_dir, UNAVAILABLE_FILENAME))
    assert set(registry["reason"]) == {"download_error"}


def test_force_refresh_success_clears_registry(tmp_path, monkeypatch) -> None:
    cache_dir = str(tmp_path)
    _write_registry(cache_dir, "AAPL", age_days=1)
    assert is_yahoo_unavailable("AAPL", cache_dir=cache_dir)

    calls = {"n": 0}

    def _download(*_args, **_kwargs) -> pd.DataFrame:
        calls["n"] += 1
        return _bars()

    _patch_download(monkeypatch, _download)
    panel = fetch_ohlcv(
        "AAPL",
        START,
        END,
        cache_dir=cache_dir,
        force_refresh=True,
    )
    assert calls["n"] == 1
    assert not panel.empty
    assert panel["ticker"].iloc[0] == "AAPL"
    assert not is_yahoo_unavailable("AAPL", cache_dir=cache_dir)
    assert not os.path.isfile(os.path.join(cache_dir, UNAVAILABLE_FILENAME))
