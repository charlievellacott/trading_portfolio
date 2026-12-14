"""Download point-in-time top-N S&P 500 equities via yfinance."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from datetime import date, datetime

import numpy as np
import pandas as pd
import yfinance as yf

from data.ingestion.sp500_universe import constituents_on_or_before
from data.repo_paths import data_cache_dir

logger = logging.getLogger(__name__)

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
_YF_FIELDS = frozenset({"Open", "High", "Low", "Close", "Volume"})
CHUNK_SIZE = 50
MAX_RETRIES = 3
RETRY_DELAY_SEC = 3.0

# Symbol-level Yahoo misses (delisted / no timezone / empty download). Not a
# price history: it only stops re-asking Yahoo for names that returned nothing.
UNAVAILABLE_FILENAME = "yfinance_unavailable.parquet"
UNAVAILABLE_TTL_DAYS = 90

DEFAULT_CACHE_DIR = data_cache_dir()


def _to_timestamp(value: date | str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def _ranking_end(start_date: pd.Timestamp) -> pd.Timestamp:
    """Last business day on or before start_date (calendar approximation)."""
    ts = start_date
    while ts.weekday() >= 5:
        ts -= pd.Timedelta(days=1)
    return ts


VALID_OHLCV_INTERVALS = frozenset({"1d", "1h"})

# Yahoo 1h history is a 730 calendar-day wall (not 730 hourly bars).
YFINANCE_1H_MAX_CALENDAR_DAYS = 730


def yfinance_1h_min_start(
    end_date: date | str | pd.Timestamp | None = None,
) -> pd.Timestamp:
    """Earliest inclusive calendar start Yahoo accepts for ``interval='1h'``.

    Our download range is ``[start, end]`` inclusive; yfinance sends ``end`` as
    exclusive (``end + 1`` day). Yahoo then rejects a window of *exactly* 730
    days (the ``2024-08-20 → 2026-08-20`` request failed). Floor is therefore
    ``end - (730 - 2)``: −1 day for the exclusive end, −1 day for the strict
    inequality.
    """
    end = (
        _to_timestamp(end_date)
        if end_date is not None
        else _to_timestamp(datetime.now().date())
    )
    return end - pd.Timedelta(days=YFINANCE_1H_MAX_CALENDAR_DAYS - 2)


def ohlcv_dates_to_naive_utc(dates: pd.Series) -> pd.Series:
    """Convert OHLCV timestamps to naive UTC instants (one clock).

    Yahoo 1h stamps are exchange-local and tz-aware (``Asia/Hong_Kong`` vs
    ``Asia/Tokyo``). ``utc=True`` converts those zones to UTC; naive values are
    treated as already-UTC. Dropping tz stores UTC instants as tz-naive
    ``datetime64`` so a later concat of HK and Tokyo rows does not mix
    tz-aware Python datetimes. Daily bars do **not** use this helper:
    ``.dt.normalize()`` keeps calendar dates and must not be UTC-shifted.
    """
    as_utc = pd.to_datetime(dates, utc=True)
    if getattr(as_utc.dtype, "tz", None) is not None:
        return as_utc.dt.tz_localize(None)
    return as_utc


def _clamp_yfinance_1h_start(start: pd.Timestamp) -> pd.Timestamp:
    # Yahoo measures its 730-day wall from request time, not from the requested
    # end date, so anchor the floor to today.
    floor = yfinance_1h_min_start()
    if start < floor:
        logger.info(
            "clamping 1h start %s → %s (Yahoo %sd calendar wall)",
            start.date(),
            floor.date(),
            YFINANCE_1H_MAX_CALENDAR_DAYS,
        )
        return floor
    return start


def apply_split_factors(frame: pd.DataFrame, splits: pd.Series) -> pd.DataFrame:
    """Split-adjust OHLC. Dividends stay in the price.

    ``splits`` is indexed by ex-date with the split ratio (``2.0`` = 2-for-1).
    Prices strictly before an ex-date are divided by that ratio. Volume is
    multiplied by the same ratio so dollar volume is unchanged. A split on
    date D does not rescale the D print (Yahoo's raw print that day is already
    post-split).
    """
    out = frame.copy()
    if splits is None or len(splits) == 0 or out.empty:
        return out
    ratios = splits.astype(float)
    ratios = ratios[np.isfinite(ratios.to_numpy(dtype=float)) & (ratios.to_numpy(dtype=float) > 0)]
    if ratios.empty:
        return out
    split_dates = pd.DatetimeIndex(pd.to_datetime(ratios.index)).tz_localize(None)
    order = np.argsort(split_dates.asi8)
    split_ns = split_dates.asi8[order]
    ratio_v = ratios.to_numpy(dtype=float)[order]
    # cump[j] = product of ratios[j:] = every split at or after position j
    cump = np.cumprod(ratio_v[::-1])[::-1]
    dates = pd.to_datetime(out["date"])
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    date_ns = dates.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    # first split strictly after this date
    idx = np.searchsorted(split_ns, date_ns, side="right")
    factors = np.ones(len(out), dtype=float)
    has = idx < len(cump)
    factors[has] = cump[idx[has]]
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            out[col] = out[col].astype(float) / factors
    if "volume" in out.columns:
        out["volume"] = out["volume"].astype(float) * factors
    return out


def _cache_key(
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    label: str,
    *,
    interval: str = "1d",
    auto_adjust: bool = True,
    split_adjust: bool = False,
) -> str:
    if split_adjust:
        adj = "split"
    else:
        adj = "adj" if auto_adjust else "raw"
    payload = (
        f"{label}|{interval}|{adj}|{start.date()}|{end.date()}|{','.join(sorted(tickers))}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _read_cache(cache_dir: str, key: str) -> pd.DataFrame | None:
    path = os.path.join(cache_dir, f"{key}.parquet")
    if not os.path.exists(path):
        return None
    cached = pd.read_parquet(path)
    # Empty frames are usually transient Yahoo misses — do not keep poisoning.
    if cached.empty:
        try:
            os.remove(path)
        except OSError:
            pass
        return None
    logger.debug("Cache hit: %s", os.path.basename(path))
    return cached


def _write_cache(cache_dir: str, key: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{key}.parquet")
    df.to_parquet(path, index=False)


def _norm_ticker(ticker: str) -> str:
    return str(ticker).strip().upper()


def _unavailable_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, UNAVAILABLE_FILENAME)


def _empty_unavailable() -> pd.DataFrame:
    return pd.DataFrame(columns=["ticker", "recorded_at", "reason"])


def _load_unavailable(cache_dir: str) -> pd.DataFrame:
    """Read the Yahoo-unavailable registry. Missing or unreadable → empty."""
    path = _unavailable_path(cache_dir)
    if not os.path.isfile(path):
        return _empty_unavailable()
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("unavailable-ticker cache unreadable %s: %s", path, exc)
        return _empty_unavailable()
    if df.empty or "ticker" not in df.columns or "recorded_at" not in df.columns:
        return _empty_unavailable()
    out = df.copy()
    out["ticker"] = out["ticker"].map(_norm_ticker)
    out["recorded_at"] = pd.to_datetime(out["recorded_at"], utc=True)
    if "reason" not in out.columns:
        out["reason"] = "empty_download"
    out = out.dropna(subset=["ticker", "recorded_at"])
    out = out.loc[out["ticker"] != ""].copy()
    return out[["ticker", "recorded_at", "reason"]]


def _active_unavailable_tickers(
    cache_dir: str,
    *,
    now: pd.Timestamp | None = None,
) -> set[str]:
    """Tickers whose unavailable row is still inside ``UNAVAILABLE_TTL_DAYS``."""
    df = _load_unavailable(cache_dir)
    if df.empty:
        return set()
    now_ts = now if now is not None else pd.Timestamp.now(tz="UTC")
    age = now_ts - df["recorded_at"]
    active = df.loc[age < pd.Timedelta(days=UNAVAILABLE_TTL_DAYS), "ticker"]
    return set(active.astype(str))


def _write_unavailable(cache_dir: str, df: pd.DataFrame) -> None:
    path = _unavailable_path(cache_dir)
    if df.empty:
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass
        return
    os.makedirs(cache_dir, exist_ok=True)
    out = df[["ticker", "recorded_at", "reason"]].copy()
    out.to_parquet(path, index=False)


def _prune_unavailable(df: pd.DataFrame, *, now: pd.Timestamp) -> pd.DataFrame:
    if df.empty:
        return df
    age = now - df["recorded_at"]
    return df.loc[age < pd.Timedelta(days=UNAVAILABLE_TTL_DAYS)].copy()


def _record_unavailable(cache_dir: str, tickers: list[str], reason: str) -> None:
    """Remember tickers Yahoo did not return. Expired rows are dropped on write."""
    names = sorted({_norm_ticker(t) for t in tickers if _norm_ticker(t)})
    if not names:
        return
    now = pd.Timestamp.now(tz="UTC")
    df = _prune_unavailable(_load_unavailable(cache_dir), now=now)
    if not df.empty:
        df = df.loc[~df["ticker"].isin(names)].copy()
    new = pd.DataFrame(
        {"ticker": names, "recorded_at": now, "reason": reason}
    )
    if df.empty:
        out = new
    else:
        out = pd.concat([df, new], ignore_index=True)
    _write_unavailable(cache_dir, out)


def _clear_unavailable(cache_dir: str, tickers: list[str]) -> None:
    """Drop tickers that now have bars (e.g. after ``force_refresh``)."""
    names = {_norm_ticker(t) for t in tickers if _norm_ticker(t)}
    if not names or not os.path.isfile(_unavailable_path(cache_dir)):
        return
    now = pd.Timestamp.now(tz="UTC")
    df = _prune_unavailable(_load_unavailable(cache_dir), now=now)
    if df.empty:
        _write_unavailable(cache_dir, df)
        return
    _write_unavailable(cache_dir, df.loc[~df["ticker"].isin(names)].copy())


def is_yahoo_unavailable(
    ticker: str,
    *,
    cache_dir: str | None = DEFAULT_CACHE_DIR,
) -> bool:
    """True when ``ticker`` is inside the 90-day Yahoo-unavailable registry.

    This is vendor availability only. It does not mean the name was absent
    from a point-in-time universe while Yahoo still had bars.
    """
    if cache_dir is None:
        return False
    symbol = _norm_ticker(ticker)
    if not symbol:
        return False
    return symbol in _active_unavailable_tickers(cache_dir)


# Yahoo exchange suffixes that must keep their dot (international listings). US share-class
# lines such as BRK.B are NOT here: those take a hyphen on Yahoo (BRK-B).
_EXCHANGE_SUFFIXES = frozenset(
    {
        # Asia-Pacific
        ".HK",
        ".T",
        ".AX",
        ".NS",
        ".BO",
        ".SS",
        ".SZ",
        ".KS",
        ".KQ",
        ".TW",
        ".SI",
        ".JK",
        ".KL",
        ".BK",
        # Europe (S2 universe F: Madrid, Milan, Amsterdam, Xetra, Paris)
        ".L",
        ".MC",
        ".MI",
        ".AS",
        ".DE",
        ".PA",
        ".BR",
        ".LS",
        ".SW",
        ".VI",
        # North America ex-US
        ".TO",
    }
)

# Back-compat alias: the set is no longer Asia-only.
_ASIAN_EXCHANGE_SUFFIXES = _EXCHANGE_SUFFIXES


def _has_exchange_suffix(symbol: str) -> bool:
    upper = symbol.upper()
    return any(upper.endswith(suf) for suf in _EXCHANGE_SUFFIXES)


def _has_asian_exchange_suffix(symbol: str) -> bool:
    """Deprecated alias for ``_has_exchange_suffix`` (kept for existing callers)."""
    return _has_exchange_suffix(symbol)


def _canonical_to_yahoo(symbol: str, *, isAsian: bool = False) -> str:
    """Map project ticker form to Yahoo Finance symbol (e.g. ``BRK.B`` → ``BRK-B``).

    When ``isAsian=True``, known exchange suffixes are kept so ``0700.HK`` / ``8306.T`` /
    ``SAN.MC`` are not mangled into ``0700-HK`` / ``8306-T`` / ``SAN-MC``. The kwarg name
    predates European coverage; it means "exchange-suffixed names" (see
    ``_EXCHANGE_SUFFIXES``), not Asia specifically.
    """
    if isAsian and _has_exchange_suffix(symbol):
        return symbol
    return symbol.replace(".", "-")


def _yahoo_to_canonical(symbol: str, *, isAsian: bool = False) -> str:
    """Map Yahoo Finance symbol back to project ticker form (e.g. ``BRK-B`` → ``BRK.B``)."""
    if isAsian and _has_exchange_suffix(symbol):
        return symbol
    return symbol.replace("-", ".")


def _build_yahoo_ticker_maps(
    tickers: list[str],
    *,
    isAsian: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Return Yahoo download symbols and a Yahoo→canonical lookup."""
    yahoo_tickers = [_canonical_to_yahoo(t, isAsian=isAsian) for t in tickers]
    yahoo_to_canonical = {y: c for y, c in zip(yahoo_tickers, tickers)}
    return yahoo_tickers, yahoo_to_canonical


def _wide_to_long(
    raw: pd.DataFrame,
    tickers: list[str],
    *,
    yahoo_to_canonical: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Normalize yfinance output to long OHLCV format."""
    if raw.empty:
        return pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])

    if yahoo_to_canonical is None:
        yahoo_to_canonical = {t: t for t in tickers}

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        grouped_by_ticker = level0.isin(tickers).any()
        frames: list[pd.DataFrame] = []

        for ticker in tickers:
            canonical = yahoo_to_canonical.get(ticker, ticker)
            if grouped_by_ticker:
                if ticker not in level0:
                    continue
                sub = raw[ticker].copy()
            else:
                # group_by='column': (Open, AAPL), (High, AAPL), ...
                sub = pd.DataFrame(
                    {field: raw[(field, ticker)] for field in _YF_FIELDS if (field, ticker) in raw.columns}
                )
                if sub.empty:
                    continue

            sub = sub.reset_index()
            date_col = sub.columns[0]
            sub = sub.rename(
                columns={
                    date_col: "date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            sub["ticker"] = canonical
            frames.append(sub[["date", "ticker", *OHLCV_COLUMNS]])

        if not frames:
            return pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])
        out = pd.concat(frames, ignore_index=True)
        out.columns.name = None
        return out

    ticker = tickers[0]
    canonical = yahoo_to_canonical.get(ticker, ticker)
    flat = raw.reset_index()
    date_col = flat.columns[0]
    flat = flat.rename(
        columns={
            date_col: "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    flat["ticker"] = canonical
    out = flat[["date", "ticker", *OHLCV_COLUMNS]]
    out.columns.name = None
    return out


def _fetch_splits(yahoo_symbol: str) -> pd.Series:
    """Yahoo split ratios for one symbol. Empty series on failure."""
    try:
        splits = yf.Ticker(yahoo_symbol).splits
    except Exception as exc:
        logger.warning("split fetch failed for %s: %s", yahoo_symbol, exc)
        return pd.Series(dtype=float)
    if splits is None or len(splits) == 0:
        return pd.Series(dtype=float)
    out = splits.astype(float).copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx
    return out


def _apply_splits_long(
    result: pd.DataFrame,
    *,
    isAsian: bool,
) -> pd.DataFrame:
    """Split-adjust each ticker in a long OHLCV frame."""
    if result.empty:
        return result
    parts: list[pd.DataFrame] = []
    for ticker, group in result.groupby("ticker", sort=False):
        yahoo = _canonical_to_yahoo(str(ticker), isAsian=isAsian)
        parts.append(apply_split_factors(group, _fetch_splits(yahoo)))
    return pd.concat(parts, ignore_index=True)


def _download_ohlcv(
    tickers: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    cache_dir: str | None,
    cache_label: str,
    isAsian: bool = False,
    interval: str = "1d",
    auto_adjust: bool = True,
    split_adjust: bool = False,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Batch-download OHLCV for tickers in [start, end] at ``interval`` (``1d`` or ``1h``).

    Tickers in the 90-day Yahoo-unavailable registry are dropped before any
    download unless ``force_refresh`` is True. Empty vendor responses are not
    retried; exceptions still retry up to ``MAX_RETRIES``.
    """
    if interval not in VALID_OHLCV_INTERVALS:
        raise ValueError(
            f"interval must be one of {sorted(VALID_OHLCV_INTERVALS)}, got {interval!r}"
        )
    if interval == "1h":
        start = _clamp_yfinance_1h_start(start)
    if not tickers:
        return pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])

    live = list(tickers)
    if cache_dir is not None and not force_refresh:
        blocked = _active_unavailable_tickers(cache_dir)
        if blocked:
            live = [t for t in tickers if _norm_ticker(t) not in blocked]
            n_skipped = len(tickers) - len(live)
            if n_skipped:
                logger.info(
                    "skipping %d Yahoo-unavailable ticker(s) (ttl=%sd)",
                    n_skipped,
                    UNAVAILABLE_TTL_DAYS,
                )
    if not live:
        return pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])

    if cache_dir is not None:
        key = _cache_key(
            live,
            start,
            end,
            cache_label,
            interval=interval,
            auto_adjust=auto_adjust,
            split_adjust=split_adjust,
        )
        if not force_refresh:
            cached = _read_cache(cache_dir, key)
            if cached is not None:
                cached.columns.name = None
                if interval == "1h" and not cached.empty:
                    cached = cached.copy()
                    cached["date"] = ohlcv_dates_to_naive_utc(cached["date"])
                return cached

    yahoo_tickers, yahoo_to_canonical = _build_yahoo_ticker_maps(
        live, isAsian=isAsian
    )

    # yfinance end is exclusive
    end_exclusive = end + pd.Timedelta(days=1)
    frames: list[pd.DataFrame] = []
    # First reason wins so a later all-NaN pass does not overwrite download_error.
    failed_reason: dict[str, str] = {}

    def _note_failed(names: list[str], reason: str) -> None:
        for name in names:
            symbol = _norm_ticker(name)
            if symbol and symbol not in failed_reason:
                failed_reason[symbol] = reason

    for i in range(0, len(yahoo_tickers), CHUNK_SIZE):
        chunk = yahoo_tickers[i : i + CHUNK_SIZE]
        canonical_chunk = [yahoo_to_canonical.get(y, y) for y in chunk]
        raw: pd.DataFrame | None = None
        download_error = False

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                raw = yf.download(
                    chunk,
                    start=start.date(),
                    end=end_exclusive.date(),
                    interval=interval,
                    auto_adjust=False if split_adjust else auto_adjust,
                    group_by="ticker",
                    threads=True,
                    progress=False,
                )
            except Exception as exc:
                if attempt == MAX_RETRIES:
                    logger.warning("yfinance failed for chunk %s: %s", chunk[:3], exc)
                    raw = pd.DataFrame()
                    download_error = True
                    break
                time.sleep(RETRY_DELAY_SEC * attempt)
                continue

            if raw is not None and not raw.empty:
                break
            # Empty / delisted responses are not transient — do not retry.
            logger.info(
                "yfinance returned empty for chunk %s; recording unavailable",
                chunk[:3],
            )
            raw = pd.DataFrame()
            break

        if raw is None or raw.empty:
            _note_failed(
                canonical_chunk,
                "download_error" if download_error else "empty_download",
            )
            continue

        chunk_df = _wide_to_long(raw, chunk, yahoo_to_canonical=yahoo_to_canonical)
        got: set[str] = set()
        if not chunk_df.empty:
            frames.append(chunk_df)
            got = set(chunk_df["ticker"].map(_norm_ticker))
        missing = [t for t in canonical_chunk if _norm_ticker(t) not in got]
        if missing:
            _note_failed(missing, "empty_download")

    if not frames:
        result = pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])
    else:
        result = pd.concat(frames, ignore_index=True)
        # Date clock: 1h → naive UTC here (Yahoo tz is per-exchange). 1d →
        # naive calendar midnight; do not UTC-convert daily bars.
        if interval == "1h":
            result["date"] = ohlcv_dates_to_naive_utc(result["date"])
        else:
            result["date"] = pd.to_datetime(result["date"])
            result["date"] = result["date"].dt.normalize()
        result.columns.name = None
        ohlcv = list(OHLCV_COLUMNS)
        result = result.loc[~result[ohlcv].isna().all(axis=1)].copy()
        if split_adjust:
            result = _apply_splits_long(result, isAsian=isAsian)

    if cache_dir is not None:
        got_final: set[str] = set()
        if not result.empty and "ticker" in result.columns:
            got_final = set(result["ticker"].map(_norm_ticker))
            _clear_unavailable(cache_dir, list(got_final))
        vanished = [
            t
            for t in live
            if _norm_ticker(t) not in got_final and _norm_ticker(t) not in failed_reason
        ]
        if vanished:
            _note_failed(vanished, "empty_download")
        by_reason: dict[str, list[str]] = {}
        for symbol, reason in failed_reason.items():
            if symbol in got_final:
                continue
            by_reason.setdefault(reason, []).append(symbol)
        for reason, symbols in by_reason.items():
            _record_unavailable(cache_dir, symbols, reason)
        _write_cache(cache_dir, key, result)

    return result

## The ranking is done with 20 business days of data.
def _rank_by_dollar_volume(
    prices: pd.DataFrame,
    ranking_start: pd.Timestamp,
    ranking_end: pd.Timestamp,
    min_ranking_bars: int,
) -> pd.Series:
    """Average dollar volume per ticker over the ranking window."""
    window = prices[
        (prices["date"] >= ranking_start) & (prices["date"] <= ranking_end)
    ].copy()
    window["dollar_volume"] = window["close"] * window["volume"]

    stats = window.groupby("ticker").agg(
        avg_dollar_volume=("dollar_volume", "mean"),
        n_bars=("dollar_volume", "count"),
    )
    stats = stats[stats["n_bars"] >= min_ranking_bars]
    return stats["avg_dollar_volume"].sort_values(ascending=False)


def fetch_top_n_equities(
    n: int,
    start_date: str | date,
    *,
    lookback_days: int = 20,
    end_date: str | date | None = None,
    min_ranking_bars: int = 10,
    cache_dir: str | None = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Return long-format daily OHLCV for the top-n S&P 500 names by trailing
    dollar volume as of ``start_date``.

    Columns: date, ticker, open, high, low, close, volume

    Universe membership and ranking use only information on or before
    ``start_date`` (point-in-time S&P 500 snapshot + trailing volume window).

    ``force_refresh=True`` bypasses the 90-day Yahoo-unavailable registry
    (see ``fetch_ohlcv``). Successful OHLCV shards are still reused.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")
    if min_ranking_bars < 1:
        raise ValueError("min_ranking_bars must be >= 1")

    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date) if end_date is not None else _to_timestamp(datetime.now().date())

    if end_ts < start_ts:
        raise ValueError("end_date must be on or after start_date")

    universe_as_of, candidates = constituents_on_or_before(start_ts)
    logger.info(
        "PIT universe as of %s: %d candidates",
        universe_as_of.date(),
        len(candidates),
    )

    ranking_end = _ranking_end(start_ts)
    ranking_start = ranking_end - pd.offsets.BDay(lookback_days)

    ranking_prices = _download_ohlcv(
        candidates,
        ranking_start,
        ranking_end,
        cache_dir=cache_dir,
        cache_label="ranking",
        force_refresh=force_refresh,
    )

    dollar_volume = _rank_by_dollar_volume(
        ranking_prices,
        ranking_start,
        ranking_end,
        min_ranking_bars,
    )

    if dollar_volume.empty:
        raise ValueError(
            f"No tickers had at least {min_ranking_bars} ranking bars "
            f"between {ranking_start.date()} and {ranking_end.date()}."
        )

    top_tickers = dollar_volume.head(n).index.tolist()
    logger.info(
        "Selected top %d tickers by avg dollar volume (window %s to %s): %s",
        len(top_tickers),
        ranking_start.date(),
        ranking_end.date(),
        top_tickers,
    )

    panel = _download_ohlcv(
        top_tickers,
        start_ts,
        end_ts,
        cache_dir=cache_dir,
        cache_label="panel",
        force_refresh=force_refresh,
    )

    if panel.empty:
        return pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])

    ohlcv = list(OHLCV_COLUMNS)
    all_nan = panel[ohlcv].isna().all(axis=1)
    panel = panel.loc[~all_nan].copy()
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
    panel.columns.name = None
    return panel


def fetch_ohlcv(
    ticker: str,
    start_date: str | date,
    end_date: str | date | None = None,
    *,
    cache_dir: str | None = DEFAULT_CACHE_DIR,
    isAsian: bool = False,
    interval: str = "1d",
    auto_adjust: bool = True,
    split_adjust: bool = False,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Return long-format OHLCV for a single ticker over ``[start_date, end_date]``.

    Columns: date, ticker, open, high, low, close, volume

    Names Yahoo returns empty (delisted, no timezone, no price data) are
    recorded in ``yfinance_unavailable.parquet`` under ``cache_dir`` and skipped
    for ``UNAVAILABLE_TTL_DAYS`` (90). That registry is vendor availability
    only — it does not invent history. Pass ``force_refresh=True``, or delete
    the registry file, to ask Yahoo again.

    ``auto_adjust`` is passed to yfinance (default True for S1-style panels).
    S2 v2 panels pass ``auto_adjust=False`` and ``split_adjust=True``: splits are
    removed, dividends stay in the price. ``split_adjust`` downloads the raw
    print and rescales OHLC by later split ratios.

    ``interval`` is ``1d`` (default) or ``1h``. Hourly timestamps are **not**
    normalized to midnight; they are converted to **naive UTC** in
    ``_download_ohlcv`` via ``ohlcv_dates_to_naive_utc`` (Yahoo 1h tz is
    exchange-local). Daily bars stay naive calendar dates. This sleeve does
    not fetch 4-hour bars.
    For ``1h``, starts older than Yahoo's 730 calendar-day wall are clamped
    via ``yfinance_1h_min_start`` (vendor rejects; it does not truncate).

    Set ``isAsian=True`` for Yahoo exchange-suffixed names (``.HK``, ``.T``, ``.MC``,
    ``.MI``, ``.AS``, ``.DE``, ``.PA``, …) so the suffix dot is not treated as a US
    share-class separator. Leave it False for US names, including share classes such as
    ``BF.B``, which Yahoo expects as ``BF-B``.
    """
    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("ticker must be a non-empty string")

    start_ts = _to_timestamp(start_date)
    end_ts = _to_timestamp(end_date) if end_date is not None else _to_timestamp(datetime.now().date())

    if end_ts < start_ts:
        raise ValueError("end_date must be on or after start_date")

    panel = _download_ohlcv(
        [symbol],
        start_ts,
        end_ts,
        cache_dir=cache_dir,
        cache_label=f"single_{symbol}",
        isAsian=isAsian,
        interval=interval,
        auto_adjust=auto_adjust,
        split_adjust=split_adjust,
        force_refresh=force_refresh,
    )

    if panel.empty:
        return pd.DataFrame(columns=["date", "ticker", *OHLCV_COLUMNS])

    ohlcv = list(OHLCV_COLUMNS)
    all_nan = panel[ohlcv].isna().all(axis=1)
    panel = panel.loc[~all_nan].copy()
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
    panel.columns.name = None
    return panel
