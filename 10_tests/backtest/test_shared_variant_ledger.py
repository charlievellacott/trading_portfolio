"""Shared variant ledger: same counts for every sleeve, and v1/v2 files never mix."""

from __future__ import annotations

import json
import os

import pytest

from backtest.s1_equities import research as s1
from backtest.s2_coint import research as s2
from backtest.s3_trend import research as s3
from backtest.variant_ledger import VariantLedger

ORDER = ("H-001", "H-002", "H-003")


@pytest.fixture
def ledger(tmp_path):
    return VariantLedger(os.path.join(str(tmp_path), "sub", "ledger.json"), ORDER)


def test_register_counts_and_orders_entries(ledger):
    assert ledger.load() == {"entries": [], "cumulative_arms": 0}
    ledger.register("H-003", ["x"])
    out = ledger.register("h-001 ", ["a", "b"])
    assert [e["hyp_id"] for e in out["entries"]] == ["H-001", "H-003"]
    assert ledger.load()["cumulative_arms"] == 3
    assert ledger.trials_before("H-001") == 0
    assert ledger.trials_before("H-003") == 2
    assert ledger.trials_total() == 3
    assert ledger.trials_stack("H-003", {"x": None, "y": None}) == 4


def test_reregistering_needs_overwrite(ledger):
    ledger.register("H-002", ["a"])
    with pytest.raises(ValueError, match="overwrite=True"):
        ledger.register("H-002", ["b"])
    ledger.register("H-002", ["b", "c"], overwrite=True)
    assert ledger.trials_total() == 2


def test_unknown_hypothesis_raises(ledger):
    with pytest.raises(KeyError, match="unknown hyp_id"):
        ledger.register("H-099", ["a"])


def test_every_sleeve_version_has_its_own_file():
    paths = [
        s1.VARIANT_LEDGER_PATH,
        s2.variant_ledger_path(version="v1"),
        s2.variant_ledger_path(version="v2"),
        s3.variant_ledger_path("core", version="v1"),
        s3.variant_ledger_path("event", version="v1"),
        s3.variant_ledger_path("core", version="v2"),
    ]
    assert len(set(paths)) == len(paths)
    for p in paths:
        assert os.path.isfile(p), p


@pytest.mark.parametrize(
    ("load", "total", "path"),
    [
        (
            lambda: s2.load_variant_ledger(version="v2"),
            lambda: s2.n_trials_ledger_total(version="v2"),
            s2.variant_ledger_path(version="v2"),
        ),
        (
            lambda: s3.load_variant_ledger(version="v2"),
            lambda: s3.n_trials_ledger_total(version="v2"),
            s3.variant_ledger_path(version="v2"),
        ),
    ],
)
def test_version_argument_reads_the_v2_file(load, total, path):
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    assert load() == saved
    assert total() == saved["cumulative_arms"]


def test_default_version_stays_v1():
    assert s2.load_variant_ledger() == s2.load_variant_ledger(version="v1")
    assert s2.load_variant_ledger() != s2.load_variant_ledger(version="v2")
    assert s3.load_variant_ledger() != s3.load_variant_ledger(version="v2")


def test_s2_rejects_an_unknown_version():
    with pytest.raises(ValueError, match="version must be"):
        s2.load_variant_ledger(version="v3")
