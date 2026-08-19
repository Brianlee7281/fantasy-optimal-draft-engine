"""Deterministic FPL 2026/27 scoring engine.

Pure functions. Rules load from config/scoring_2026_27.yaml. All numbers in
the config are [RULE] game constants.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from .contracts import Position


@dataclass(frozen=True)
class SimulatedPlayerMatch:
    """One player's outcome in one (real or simulated) match."""

    position: Position
    minutes: int
    goals: int = 0
    assists: int = 0
    clean_sheet: bool = False          # per clean-sheet minute logic upstream
    goals_conceded_on_pitch: int = 0
    saves: int = 0
    penalties_saved: int = 0
    penalties_missed: int = 0
    defensive_actions: int = 0         # CBIT for DEF, CBIRT for MID/FWD
    yellow_cards: int = 0
    red_cards: int = 0
    own_goals: int = 0
    bonus: int = 0


def load_scoring_rules(path: str | Path | None = None) -> dict:
    if path is None:
        path = Path(__file__).resolve().parents[3] / "config" / "scoring_2026_27.yaml"
    return _load_rules_cached(str(path))


@lru_cache(maxsize=4)
def _load_rules_cached(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def score_fpl_2627(m: SimulatedPlayerMatch, rules: dict) -> int:
    """Deterministic FPL points for one player-match under 2026/27 rules."""
    if m.minutes <= 0:
        return 0
    pos = m.position
    pts = 0

    app = rules["appearance"]
    pts += app["played_60_plus"] if m.minutes >= 60 else app["played_1_to_59"]

    pts += m.goals * rules["goals"][pos]
    pts += m.assists * rules["assists"]

    cs = rules["clean_sheet"]
    if m.clean_sheet and m.minutes >= cs["min_minutes"]:
        pts += cs[pos]

    gc = rules["goals_conceded"]
    if gc[pos] != 0:
        pts += (m.goals_conceded_on_pitch // gc["per_goals"]) * gc[pos]

    sv = rules["saves"]
    if pos == "GK":
        pts += (m.saves // sv["saves_per_block"]) * sv["points_per_block"]
        pts += m.penalties_saved * rules["penalty_save"]

    pts += m.penalties_missed * rules["penalty_miss"]

    dc = rules["defensive_contribution"]
    threshold = dc["threshold"].get(pos)  # GK has no DC scoring
    if threshold is not None and m.defensive_actions >= threshold:
        pts += min(dc["points"], dc["max_per_match"])

    pts += m.yellow_cards * rules["yellow_card"]
    pts += m.red_cards * rules["red_card"]
    pts += m.own_goals * rules["own_goal"]
    pts += m.bonus
    return pts
