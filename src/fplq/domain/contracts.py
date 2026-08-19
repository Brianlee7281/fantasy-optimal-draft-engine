"""Frozen public domain contracts for the FPL Draft quant engine.

These are versioned interfaces. Do not change casually after downstream
work begins (see docs/BLUEPRINT.md section 7).

Canonical player identity is ``player_code`` everywhere. Names are display
fields only and must never be join keys.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Mapping

Position = Literal["GK", "DEF", "MID", "FWD"]
POSITIONS: tuple[Position, ...] = ("GK", "DEF", "MID", "FWD")

# [RULE] complete roster composition per manager
ROSTER_COMPOSITION: Mapping[str, int] = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
ROSTER_SIZE = 15
LEAGUE_SIZE = 6
LEAGUE_MAX_OWNED = LEAGUE_SIZE * ROSTER_SIZE  # 90

DecisionType = Literal["DRAFT", "WAIVER", "FREE_AGENT", "LINEUP", "TRADE", "REDRAFT"]


@dataclass(frozen=True)
class DecisionContext:
    decision_type: DecisionType
    season: str
    gameweek: int | None
    cutoff_utc: datetime
    league_id: str | None = None
    state_version: int | None = None


@dataclass(frozen=True)
class PlayerRef:
    """Display/lookup record for a real player. player_code is canonical."""

    player_code: int
    web_name: str
    position: Position
    team: str
    fpl_element_id: int | None = None
    draft_element_id: int | None = None


DraftStatus = Literal["WAITING_FOR_ORDER", "READY", "IN_PROGRESS", "COMPLETE"]


@dataclass(frozen=True)
class ManagerState:
    manager_id: str
    display_name: str
    draft_seat: int | None  # None until the random draft order is revealed
    roster_player_codes: tuple[int, ...] = ()
    waiver_priority: int | None = None
    wins: int = 0
    draws: int = 0
    losses: int = 0


@dataclass(frozen=True)
class LeagueState:
    league_id: str
    mode: Literal["CLASSIC", "H2H"]
    managers: tuple[ManagerState, ...]
    ownership: Mapping[int, str]          # player_code -> manager_id
    free_agents: frozenset[int]           # player_codes not owned
    waiver_order: tuple[str, ...]
    current_gw: int
    scheduled_redrafts: tuple[int, ...]
    state_version: int

    def manager(self, manager_id: str) -> ManagerState:
        for m in self.managers:
            if m.manager_id == manager_id:
                return m
        raise KeyError(f"unknown manager_id {manager_id!r}")


@dataclass(frozen=True)
class LeagueEvent:
    """One event in the append-only league log."""

    event_id: str
    event_type: str          # DRAFT_PICKED, DRAFT_PICK_REVERTED, MANUAL_CORRECTION, ...
    created_at_utc: datetime
    payload: Mapping[str, object]
    source: str = "manual"   # manual | draft_api | system


@dataclass(frozen=True)
class DraftState:
    league_state: LeagueState
    draft_started: bool
    draft_completed: bool
    current_pick: int            # 1-based overall pick about to be made
    current_round: int
    current_manager_id: str      # "" while WAITING_FOR_ORDER
    our_manager_id: str
    our_seat: int | None         # None until the draft order is set
    available_player_codes: frozenset[int]
    status: DraftStatus = "READY"


@dataclass(frozen=True)
class PlayerFixtureProjection:
    player_code: int
    fixture_id: int
    gameweek: int

    p_start: float
    expected_starter_minutes: float
    p_sub_given_bench: float
    expected_sub_minutes: float
    expected_minutes: float
    p_60_plus: float

    team_goal_mean: float
    opponent_goal_mean: float
    goal_share: float
    assist_share: float
    p_fpl_assist_exists: float

    dc_count_mean: float
    dc_dispersion: float | None

    model_bundle_id: str
    feature_run_id: str
    cutoff_utc: datetime


@dataclass(frozen=True)
class ScenarioCubeRef:
    scenario_run_id: str
    projection_run_id: str
    player_index_path: str
    points_array_path: str
    minutes_array_path: str
    appearance_array_path: str
    n_sims: int
    gameweeks: tuple[int, ...]
    rng_seed: int
    calibrated: bool = False   # False => FALLBACK / uncalibrated cube; never claim xPts


@dataclass(frozen=True)
class RosterValueResult:
    expected_value: float
    weekly_expected_scores: tuple[float, ...]
    p10: float
    p50: float
    p90: float
    terminal_vor: float
    drop_costs: Mapping[int, float]
    scenario_run_id: str
    state_version: int
    valuation_config_hash: str


@dataclass(frozen=True)
class DraftCandidateEvaluation:
    player_code: int
    current_roster_delta: float
    expected_future_roster_value: float
    p_available_next_pick: float
    p_gone_next_pick: float
    p_available_two_own_picks_later: float
    p10: float
    p50: float
    p90: float
    position_scarcity: float
    official_draft_rank: float | None
    n_rollouts: int


@dataclass(frozen=True)
class Recommendation:
    recommendation_id: str
    kind: str
    created_at_utc: datetime
    decision_context: DecisionContext
    state_version: int
    projection_run_id: str
    scenario_run_id: str
    model_bundle_id: str
    config_hash: str
    git_sha: str
    selected_candidate_id: str
    candidates: tuple[DraftCandidateEvaluation, ...]
    explanation: Mapping[str, object] = field(default_factory=dict)

    def is_stale(self, current_state_version: int) -> bool:
        return current_state_version != self.state_version
