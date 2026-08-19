"""DraftState convenience queries (legal candidates, next picks, needs)."""
from __future__ import annotations

from collections import Counter
from typing import Mapping

from fplq.domain.contracts import DraftState, PlayerRef, ROSTER_COMPOSITION
from fplq.domain.snake import picks_for_seat
from fplq.state.reducer import N_ROUNDS


def is_our_turn(ds: DraftState) -> bool:
    return (ds.status in ("READY", "IN_PROGRESS")
            and not ds.draft_completed
            and ds.current_manager_id == ds.our_manager_id)


def remaining_position_slots(
    ds: DraftState, manager_id: str, pool: Mapping[int, PlayerRef]
) -> dict[str, int]:
    roster = ds.league_state.manager(manager_id).roster_player_codes
    counts = Counter(pool[c].position for c in roster if c in pool)
    return {p: lim - counts.get(p, 0) for p, lim in ROSTER_COMPOSITION.items()}


def legal_candidates(
    ds: DraftState, manager_id: str, pool: Mapping[int, PlayerRef]
) -> list[int]:
    """Available players the manager may legally draft now."""
    slots = remaining_position_slots(ds, manager_id, pool)
    return [
        c for c in ds.available_player_codes
        if c in pool and slots.get(pool[c].position, 0) > 0
    ]


def next_picks_for(ds: DraftState, manager_id: str, k: int = 2) -> list[int]:
    """Next k overall pick numbers belonging to `manager_id`, after now.
    Empty while the draft order is unknown."""
    seat = ds.league_state.manager(manager_id).draft_seat
    if seat is None:
        return []
    n = len(ds.league_state.managers)
    upcoming = [
        p for p in picks_for_seat(seat, N_ROUNDS, n) if p >= ds.current_pick
    ]
    return upcoming[:k]
