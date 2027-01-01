"""Variant ledger shared by every sleeve: which arms were tried, and how many.

The ledger holds no defaults. Each sleeve's ``research.py`` supplies the file and
the hypothesis order for one sleeve and version, so v1 and v2 never mix.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass


def _n_arms(entry: dict) -> int:
    return int(entry.get("n_arms", len(entry.get("arms", []))))


def n_trials_local(configs: dict) -> int:
    """Arms in the current screen."""
    return len(configs)


@dataclass(frozen=True)
class VariantLedger:
    """One ledger file and the order its hypotheses were run in."""

    path: str
    hypothesis_order: tuple[str, ...]

    def normalize_hyp_id(self, hyp_id: str) -> str:
        key = str(hyp_id).strip().upper()
        if key not in self.hypothesis_order:
            raise KeyError(
                f"unknown hyp_id {hyp_id!r}; expected one of {self.hypothesis_order}"
            )
        return key

    def load(self) -> dict:
        if not os.path.isfile(self.path):
            return {"entries": [], "cumulative_arms": 0}
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def save(self, payload: dict) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        payload["cumulative_arms"] = sum(
            _n_arms(e) for e in payload.get("entries") or []
        )
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
            f.write("\n")

    def trials_before(self, hyp_id: str) -> int:
        """Registered arms for hypotheses strictly before ``hyp_id``."""
        idx = self.hypothesis_order.index(self.normalize_hyp_id(hyp_id))
        prior = set(self.hypothesis_order[:idx])
        return sum(
            _n_arms(e)
            for e in self.load().get("entries") or []
            if str(e.get("hyp_id", "")).strip().upper() in prior
        )

    def trials_total(self) -> int:
        """All registered arms (the final tearsheet's deflated-Sharpe N)."""
        return sum(_n_arms(e) for e in self.load().get("entries") or [])

    def trials_stack(self, hyp_id: str, configs: dict) -> int:
        """Arms before ``hyp_id`` plus the arms in this screen."""
        return self.trials_before(hyp_id) + n_trials_local(configs)

    def register(
        self, hyp_id: str, arm_names: Sequence[str], *, overwrite: bool = False
    ) -> dict:
        """Append or replace the entry for a hypothesis screen, then save."""
        key = self.normalize_hyp_id(hyp_id)
        arms = [str(a) for a in arm_names]
        ledger = self.load()
        entries: list[dict] = list(ledger.get("entries") or [])
        ids = [str(e.get("hyp_id", "")).strip().upper() for e in entries]
        row = {"hyp_id": key, "arms": arms, "n_arms": len(arms)}
        if key in ids:
            if not overwrite:
                raise ValueError(
                    f"{key} already in variant ledger; pass overwrite=True to replace"
                )
            entries[ids.index(key)] = row
        else:
            entries.append(row)
        entries.sort(
            key=lambda e: self.hypothesis_order.index(
                self.normalize_hyp_id(e["hyp_id"])
            )
        )
        ledger["entries"] = entries
        self.save(ledger)
        return ledger
