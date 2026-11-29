"""Immutable data vintages: raw vendor snapshots + git-tracked manifests.

A *vintage* is one frozen pull of every external input a research ladder reads
(raw bars, membership list, classification labels). Raw data lives in a data store
outside git (``S2_DATA_STORE`` / ``DEFAULT_STORE_ROOT``); the small manifest that
pins it (hashes, row counts, vendor/library versions, frozen cuts) is committed.

Rules enforced here:

- A vintage directory is written once. Re-writing a ticker with different content
  raises; identical content is a no-op.
- Hashes are over canonical content (dtype-stable bytes), not parquet file bytes.
- Loaders call :func:`require_vintage` and fail hard on any mismatch. There is no
  silent rebuild and no silent dropping of requested names.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from data.repo_paths import repo_root

MANIFEST_SCHEMA_VERSION = 1
STORE_ENV_VAR = "S2_DATA_STORE"
RAW_COLUMNS: tuple[str, ...] = ("date", "open", "high", "low", "close", "volume")
_MANTISSA_BITS = 34  # ~1e-10 relative; absorbs last-bit numeric noise in derived panels

__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "STORE_ENV_VAR",
    "VintageError",
    "VintageStore",
    "canonical_frame_hash",
    "default_store_root",
    "environment_versions",
    "file_sha256",
    "load_manifest",
    "normalize_raw_bars",
    "raw_bars_hash",
    "require_vintage",
    "save_manifest",
    "snapshot_digest",
    "utc_now_iso",
    "verify_panel_hash",
]


class VintageError(RuntimeError):
    """Raised when stored data does not match its manifest (or a write would mutate)."""


def default_store_root() -> str:
    """``$S2_DATA_STORE`` or the gitignored ``01_data/data_store`` in the checkout."""
    env = os.environ.get(STORE_ENV_VAR, "").strip()
    if env:
        return os.path.abspath(env)
    return os.path.join(repo_root(), "01_data", "data_store")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def environment_versions() -> dict[str, str]:
    """Library / interpreter versions that can change a derived panel's bytes."""
    out = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    for mod in ("pyarrow", "statsmodels", "scipy", "yfinance"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "unavailable"
    return out


def file_sha256(path: str, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _quantize_float(values: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(values, dtype="<f8")
    mant, exp = np.frexp(x)
    scale = float(2**_MANTISSA_BITS)
    q = np.ldexp(np.round(mant * scale) / scale, exp)
    return np.where(np.isfinite(x), q, x)


def _hash_column(h: "hashlib._Hash", name: str, col: pd.Series, *, quantize: bool) -> None:
    h.update(name.encode("utf-8") + b"\x1f")
    if pd.api.types.is_datetime64_any_dtype(col):
        arr = pd.DatetimeIndex(col).tz_localize(None) if getattr(col.dt, "tz", None) is not None else pd.DatetimeIndex(col)
        h.update(arr.astype("datetime64[ns]").asi8.astype("<i8").tobytes())
    elif pd.api.types.is_bool_dtype(col):
        h.update(col.to_numpy(dtype="uint8").tobytes())
    elif pd.api.types.is_float_dtype(col):
        x = col.to_numpy(dtype="float64", na_value=np.nan)
        if quantize:
            x = _quantize_float(x)
        x = np.where(np.isnan(x), np.nan, x).astype("<f8")
        h.update(x.tobytes())
    elif pd.api.types.is_integer_dtype(col):
        h.update(col.to_numpy(dtype="int64").astype("<i8").tobytes())
    else:
        joined = "\x00".join("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in col)
        h.update(joined.encode("utf-8"))
    h.update(b"\x1e")


def canonical_frame_hash(
    df: pd.DataFrame,
    *,
    sort_by: Sequence[str] | None = None,
    quantize: bool = False,
) -> str:
    """sha256 over column names + column bytes of ``df`` (optionally sorted first).

    ``quantize=True`` rounds floats to ~34 mantissa bits so a rebuilt panel is not
    flagged by last-bit numeric noise; raw vendor bars use the exact form.
    """
    frame = df
    if sort_by:
        frame = frame.sort_values(list(sort_by), kind="mergesort")
    frame = frame.reset_index(drop=True)
    h = hashlib.sha256()
    h.update(f"rows={len(frame)}|cols={','.join(map(str, frame.columns))}".encode("utf-8"))
    for name in frame.columns:
        _hash_column(h, str(name), frame[name], quantize=quantize)
    return h.hexdigest()


def normalize_raw_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Canonical raw-bar frame: ``RAW_COLUMNS`` only, float64, sorted, unique by date.

    Accepts either a ``date`` column or a DatetimeIndex. No cleaning of values.
    """
    f = frame.copy()
    if "date" not in f.columns:
        f = f.reset_index().rename(columns={f.index.name or "index": "date"})
    missing = [c for c in RAW_COLUMNS if c not in f.columns]
    if missing:
        raise VintageError(f"raw bars missing columns {missing}")
    f = f.loc[:, list(RAW_COLUMNS)].copy()
    f["date"] = pd.to_datetime(f["date"])
    for c in RAW_COLUMNS[1:]:
        f[c] = f[c].astype("float64")
    f = f.sort_values("date", kind="mergesort").drop_duplicates("date", keep="last")
    return f.reset_index(drop=True)


def raw_bars_hash(frame: pd.DataFrame) -> str:
    return canonical_frame_hash(normalize_raw_bars(frame), quantize=False)


def snapshot_digest(ticker_hashes: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for t in sorted(ticker_hashes):
        h.update(f"{t}:{ticker_hashes[t]}\n".encode("utf-8"))
    return h.hexdigest()


def verify_panel_hash(
    panel: pd.DataFrame,
    expected: str,
    *,
    sort_by: Sequence[str],
    label: str = "panel",
) -> None:
    got = canonical_frame_hash(panel, sort_by=sort_by, quantize=True)
    if got != expected:
        raise VintageError(
            f"{label} hash mismatch: expected {expected[:16]}…, got {got[:16]}…. "
            "Rebuild the panel from the frozen raw snapshot; do not edit it by hand."
        )


def save_manifest(manifest: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True, default=str)
        f.write("\n")


def load_manifest(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing vintage manifest {path}")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if int(manifest.get("schema_version", -1)) != MANIFEST_SCHEMA_VERSION:
        raise VintageError(
            f"manifest schema {manifest.get('schema_version')!r} != {MANIFEST_SCHEMA_VERSION}"
        )
    return manifest


class VintageStore:
    """Local-filesystem store; ``root`` may be any mounted path (NFS, bucket mount, …)."""

    def __init__(self, root: str | None = None) -> None:
        self.root = os.path.abspath(root) if root else default_store_root()

    def vintage_dir(self, vintage_id: str) -> str:
        if not vintage_id or os.sep in vintage_id or vintage_id.startswith("."):
            raise ValueError(f"bad vintage id {vintage_id!r}")
        return os.path.join(self.root, vintage_id)

    def raw_dir(self, vintage_id: str, interval: str) -> str:
        return os.path.join(self.vintage_dir(vintage_id), f"raw_{interval}")

    def blob_dir(self, vintage_id: str) -> str:
        return os.path.join(self.vintage_dir(vintage_id), "blobs")

    @staticmethod
    def _safe(ticker: str) -> str:
        return str(ticker).replace("/", "_").replace("\\", "_")

    def ticker_path(self, vintage_id: str, interval: str, ticker: str) -> str:
        return os.path.join(self.raw_dir(vintage_id, interval), f"{self._safe(ticker)}.parquet")

    def write_raw_bars(
        self, vintage_id: str, interval: str, ticker: str, frame: pd.DataFrame
    ) -> dict:
        """Write one ticker once. Returns its manifest record.

        Identical content already on disk is a no-op; different content raises.
        """
        norm = normalize_raw_bars(frame)
        if norm.empty:
            raise VintageError(f"{ticker}: refusing to snapshot an empty frame")
        digest = canonical_frame_hash(norm)
        path = self.ticker_path(vintage_id, interval, ticker)
        if os.path.isfile(path):
            existing = raw_bars_hash(pd.read_parquet(path))
            if existing != digest:
                raise VintageError(
                    f"{vintage_id}/{interval}/{ticker} already frozen with different content"
                )
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            norm.to_parquet(tmp, index=False, compression="zstd")
            os.replace(tmp, path)
        return {
            "rows": int(len(norm)),
            "first": str(norm["date"].iloc[0]),
            "last": str(norm["date"].iloc[-1]),
            "sha256": digest,
        }

    def read_raw_bars(
        self,
        vintage_id: str,
        interval: str,
        tickers: Iterable[str] | None = None,
        *,
        manifest: dict | None = None,
        verify: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Load frames keyed by ticker. With ``manifest`` each file is hash-checked."""
        wanted = sorted({str(t) for t in tickers}) if tickers is not None else None
        recs = (manifest or {}).get("raw", {}).get(interval, {}).get("tickers", {})
        if wanted is None:
            wanted = sorted(recs) if recs else sorted(
                os.path.splitext(n)[0]
                for n in os.listdir(self.raw_dir(vintage_id, interval))
                if n.endswith(".parquet")
            )
        out: dict[str, pd.DataFrame] = {}
        missing: list[str] = []
        for t in wanted:
            path = self.ticker_path(vintage_id, interval, t)
            if not os.path.isfile(path):
                missing.append(t)
                continue
            frame = pd.read_parquet(path)
            if verify and recs:
                rec = recs.get(t)
                if rec is None:
                    raise VintageError(f"{t} not in manifest for {interval}")
                if raw_bars_hash(frame) != rec["sha256"]:
                    raise VintageError(f"{vintage_id}/{interval}/{t}: content hash mismatch")
            out[t] = frame
        if missing:
            raise VintageError(
                f"{vintage_id}/{interval}: {len(missing)} requested names not in snapshot "
                f"(first: {missing[:10]})"
            )
        return out

    def write_blob(self, vintage_id: str, name: str, src_path: str) -> dict:
        os.makedirs(self.blob_dir(vintage_id), exist_ok=True)
        dst = os.path.join(self.blob_dir(vintage_id), name)
        digest = file_sha256(src_path)
        if os.path.isfile(dst):
            if file_sha256(dst) != digest:
                raise VintageError(f"blob {name} already frozen with different content")
        else:
            shutil.copyfile(src_path, dst)
        return {"name": name, "sha256": digest, "bytes": os.path.getsize(dst)}

    def blob_path(self, vintage_id: str, name: str) -> str:
        return os.path.join(self.blob_dir(vintage_id), name)

    def mirror_to(self, vintage_id: str, dest_root: str) -> int:
        """Copy a vintage to another root (e.g. durable store); returns files copied."""
        src = self.vintage_dir(vintage_id)
        dst = os.path.join(os.path.abspath(dest_root), vintage_id)
        n = 0
        for dirpath, _dirs, files in os.walk(src):
            rel = os.path.relpath(dirpath, src)
            for fn in files:
                out_dir = os.path.join(dst, rel)
                os.makedirs(out_dir, exist_ok=True)
                s, d = os.path.join(dirpath, fn), os.path.join(out_dir, fn)
                if os.path.isfile(d) and os.path.getsize(d) == os.path.getsize(s):
                    continue
                shutil.copyfile(s, d)
                n += 1
        return n


def require_vintage(
    manifest: dict,
    store: VintageStore,
    *,
    expected_id: str | None = None,
    deep: bool = False,
) -> None:
    """Hard gate used by loaders and builders.

    Shallow check: vintage id, schema, every manifest ticker file exists, blobs match.
    ``deep=True`` re-hashes every raw file (minutes for the full universe).
    """
    vid = str(manifest.get("vintage_id", ""))
    if expected_id is not None and vid != expected_id:
        raise VintageError(f"vintage id {vid!r} != expected {expected_id!r}")
    for interval, block in (manifest.get("raw") or {}).items():
        recs = block.get("tickers", {})
        if snapshot_digest({t: r["sha256"] for t, r in recs.items()}) != block.get("snapshot_sha256"):
            raise VintageError(f"{vid}/{interval}: manifest snapshot digest does not match its records")
        absent = [t for t in recs if not os.path.isfile(store.ticker_path(vid, interval, t))]
        if absent:
            raise VintageError(f"{vid}/{interval}: {len(absent)} snapshot files missing (first: {absent[:5]})")
        if deep:
            store.read_raw_bars(vid, interval, manifest=manifest, verify=True)
    for blob in (manifest.get("blobs") or {}).values():
        path = store.blob_path(vid, blob["name"])
        if not os.path.isfile(path) or file_sha256(path) != blob["sha256"]:
            raise VintageError(f"{vid}: blob {blob['name']} missing or hash mismatch")
