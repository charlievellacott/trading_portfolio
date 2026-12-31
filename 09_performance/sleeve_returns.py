"""Exported sleeve return series: where each one lives, how to read it, and correlations.

Paths are registered per sleeve and version. Asking for a generation that never
exported returns raises, so a v2 caller cannot receive v1 returns by accident.
"""

from __future__ import annotations

import os

import pandas as pd

from data.repo_paths import repo_root as default_repo_root

_DATA = ("01_data", "data_files")
_CACHE = ("09_performance", "cache")

# First entry is where the sleeve's OOS notebook writes; the rest are older locations.
_PERIOD_RETURN_PATHS: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {
    ("s1_equities", "v1"): (
        (*_DATA, "s1_equities", "s1_period_returns.parquet"),
        ("04_backtest", "s1_equities", "artifacts", "s1_period_returns.parquet"),
        (*_CACHE, "s1_period_returns.parquet"),
    ),
    ("s2_coint", "v1"): (
        (*_DATA, "s2_coint", "v1", "s2_period_returns.parquet"),
        (*_CACHE, "s2_period_returns.parquet"),
    ),
    ("s3_trend", "v1"): ((*_DATA, "s3_trend", "s3_period_returns.parquet"),),
}


def period_returns_paths(
    sleeve: str, *, version: str = "v1", root: str | None = None
) -> list[str]:
    """Candidate files for a sleeve version, the current writer's path first."""
    key = (sleeve, version)
    if key not in _PERIOD_RETURN_PATHS:
        raise KeyError(
            f"no exported period returns for {sleeve} {version}; "
            f"registered: {sorted(_PERIOD_RETURN_PATHS)}"
        )
    base = root or default_repo_root()
    return [os.path.join(base, *parts) for parts in _PERIOD_RETURN_PATHS[key]]


def period_returns_path(
    sleeve: str, *, version: str = "v1", root: str | None = None
) -> str:
    """The file the sleeve's OOS notebook writes."""
    return period_returns_paths(sleeve, version=version, root=root)[0]


def read_period_returns(path: str | None, *, name: str) -> pd.Series:
    """One return series (column ``ret``, or the first column). Missing file → empty."""
    if not path or not os.path.isfile(path):
        return pd.Series(dtype=float, name=name)
    df = pd.read_parquet(path)
    s = pd.to_numeric(df["ret"] if "ret" in df.columns else df.iloc[:, 0], errors="coerce")
    s.index = pd.to_datetime(s.index)
    out = s.dropna().sort_index().astype(float)
    out.name = name
    return out


def find_period_returns(
    sleeve: str, *, version: str = "v1", path: str | None = None, name: str
) -> pd.Series:
    """First existing file among ``path`` and the registered candidates; none → empty."""
    for p in [path, *period_returns_paths(sleeve, version=version)]:
        if p and os.path.isfile(p):
            return read_period_returns(p, name=name)
    return pd.Series(dtype=float, name=name)


def _clean(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").dropna().astype(float)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def _missing(*series: pd.Series | None) -> bool:
    return any(s is None or s.empty for s in series)


def compound_to_s1_weeks(daily: pd.Series, s1_index: pd.DatetimeIndex) -> pd.Series:
    """Compound daily net returns over each S1 hold ``[T, T_next)`` (Mon–Mon)."""
    if _missing(daily) or len(s1_index) == 0:
        return pd.Series(dtype=float, name="week")
    s = _clean(daily)
    weeks = pd.DatetimeIndex(pd.to_datetime(s1_index)).sort_values().unique()
    out: dict[pd.Timestamp, float] = {}
    for i, t0 in enumerate(weeks):
        t1 = weeks[i + 1] if i + 1 < len(weeks) else t0 + pd.Timedelta(days=7)
        window = s.loc[(s.index >= t0) & (s.index < t1)]
        if not window.empty:
            out[t0] = float((1.0 + window).prod() - 1.0)
    return pd.Series(out, dtype=float, name="week")


def _pearson(a: pd.Series, b: pd.Series) -> float:
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(joined) < 3:
        return float("nan")
    return float(joined["a"].corr(joined["b"]))


def corr_to_s1(daily: pd.Series, s1_weekly: pd.Series | None) -> float:
    """Pearson corr of Mon–Mon compounds vs S1 weekly returns. Sparse → NaN."""
    if _missing(daily, s1_weekly):
        return float("nan")
    s1 = _clean(s1_weekly)
    return _pearson(compound_to_s1_weeks(daily, s1.index), s1)


def corr_to_s2(daily: pd.Series, s2_daily: pd.Series | None) -> float:
    """Pearson corr of daily returns vs S2 daily returns on shared dates. Sparse → NaN."""
    if _missing(daily, s2_daily):
        return float("nan")
    return _pearson(_clean(daily), _clean(s2_daily))
