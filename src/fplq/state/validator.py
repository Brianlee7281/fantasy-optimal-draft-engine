"""Hard league-state invariant validation (BLUEPRINT 7.3)."""
from __future__ import annotations

from collections import Counter
from typing import Mapping

from fplq.domain.contracts import (
    LEAGUE_MAX_OWNED,
    LeagueState,
    PlayerRef,
    ROSTER_COMPOSITION,
    ROSTER_SIZE,
)


def validate_league_state(
    state: LeagueState, player_pool: Mapping[int, PlayerRef]
) -> list[str]:
    """Return a list of invariant violations (empty == valid)."""
    errors: list[str] = []

    owned_by_roster: dict[int, str] = {}
    for m in state.managers:
        if len(m.roster_player_codes) > ROSTER_SIZE:
            errors.append(f"{m.manager_id} roster size {len(m.roster_player_codes)} > {ROSTER_SIZE}")
        pos_counts = Counter(
            player_pool[c].position for c in m.roster_player_codes if c in player_pool
        )
        for pos, limit in ROSTER_COMPOSITION.items():
            if pos_counts.get(pos, 0) > limit:
                errors.append(f"{m.manager_id} has {pos_counts[pos]} {pos} (limit {limit})")
        for c in m.roster_player_codes:
            if c in owned_by_roster:
                errors.append(f"player {c} owned by both {owned_by_roster[c]} and {m.manager_id}")
            owned_by_roster[c] = m.manager_id
            if c not in player_pool:
                errors.append(f"player {c} not in player pool")

    if len(owned_by_roster) > LEAGUE_MAX_OWNED:
        errors.append(f"league owns {len(owned_by_roster)} > {LEAGUE_MAX_OWNED} players")

    if dict(state.ownership) != owned_by_roster:
        errors.append("ownership map inconsistent with manager rosters")

    for c in owned_by_roster:
        if c in state.free_agents:
            errors.append(f"player {c} both owned and free agent")

    return errors
