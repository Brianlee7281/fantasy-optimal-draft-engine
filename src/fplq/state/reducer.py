"""Deterministic event reducer: append-only LeagueEvent log -> DraftState.

The current state is never mutated directly; it is always the result of
replaying events. Duplicate event_ids are idempotent no-ops.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from fplq.domain.contracts import (
    DraftState,
    LeagueEvent,
    LeagueState,
    ManagerState,
    PlayerRef,
    ROSTER_COMPOSITION,
    ROSTER_SIZE,
)
from fplq.domain.snake import round_for_pick, seat_for_pick

N_ROUNDS = ROSTER_SIZE  # 15 rounds in a full draft


class StateError(ValueError):
    """Raised when an event would produce an illegal league state."""


def reduce_events(
    player_pool: Mapping[int, PlayerRef],
    events: Sequence[LeagueEvent],
    strict: bool = True,
) -> DraftState:
    """Replay events deterministically into a DraftState.

    Requires exactly one LEAGUE_INITIALIZED event first.
    """
    if not events or events[0].event_type != "LEAGUE_INITIALIZED":
        raise StateError("first event must be LEAGUE_INITIALIZED")

    init = events[0].payload
    league_id = str(init["league_id"])
    mode = str(init.get("mode", "CLASSIC"))
    our_manager_id = str(init["our_manager_id"])
    manager_specs = list(init["managers"])  # [{manager_id, display_name, draft_seat}]
    n_managers = len(manager_specs)

    rosters: dict[str, list[int]] = {m["manager_id"]: [] for m in manager_specs}
    seat_of: dict[str, int] = {m["manager_id"]: int(m["draft_seat"]) for m in manager_specs}
    manager_by_seat = {v: k for k, v in seat_of.items()}
    if len(manager_by_seat) != n_managers:
        raise StateError("draft seats must be unique")

    ownership: dict[int, str] = {}
    picks: list[tuple[int, str, int]] = []  # (pick_no, manager_id, player_code)
    seen_ids: set[str] = set()
    version = 1

    for ev in events[1:]:
        if ev.event_id in seen_ids:
            continue  # idempotent duplicate
        seen_ids.add(ev.event_id)

        if ev.event_type == "DRAFT_PICKED":
            code = int(ev.payload["player_code"])
            mid = str(ev.payload["manager_id"])
            if mid not in rosters:
                raise StateError(f"unknown manager {mid}")
            if code not in player_pool:
                raise StateError(f"unknown player_code {code}")
            if code in ownership:
                if strict:
                    raise StateError(
                        f"player {code} already owned by {ownership[code]}"
                    )
                continue
            if len(rosters[mid]) >= ROSTER_SIZE:
                raise StateError(f"manager {mid} roster already full")
            pos = player_pool[code].position
            pos_count = sum(1 for c in rosters[mid] if player_pool[c].position == pos)
            if pos_count >= ROSTER_COMPOSITION[pos]:
                raise StateError(
                    f"manager {mid} already has {pos_count} {pos}; "
                    f"limit {ROSTER_COMPOSITION[pos]}"
                )
            pick_no = len(picks) + 1
            expected_seat = seat_for_pick(pick_no, n_managers)
            if strict and seat_of[mid] != expected_seat:
                raise StateError(
                    f"pick {pick_no} belongs to seat {expected_seat}, "
                    f"not {mid} (seat {seat_of[mid]})"
                )
            ownership[code] = mid
            rosters[mid].append(code)
            picks.append((pick_no, mid, code))
            version += 1

        elif ev.event_type == "DRAFT_PICK_REVERTED":
            if not picks:
                raise StateError("no pick to revert")
            _, mid, code = picks.pop()
            rosters[mid].remove(code)
            del ownership[code]
            version += 1

        elif ev.event_type in ("MANUAL_CORRECTION", "ROSTER_SYNCED"):
            # full ownership replacement: payload["rosters"] = {manager_id: [codes]}
            new_rosters = {str(k): [int(c) for c in v]
                           for k, v in dict(ev.payload["rosters"]).items()}
            ownership = {}
            for mid, codes in new_rosters.items():
                if mid not in rosters:
                    raise StateError(f"unknown manager {mid}")
                for c in codes:
                    if c in ownership:
                        raise StateError(f"player {c} owned twice in correction")
                    ownership[c] = mid
            rosters = {mid: list(new_rosters.get(mid, [])) for mid in rosters}
            picks = picks[: sum(len(r) for r in rosters.values())]
            # rebuild picks count only; ordering history is lost on correction
            picks = [(i + 1, "?", 0) for i in range(sum(len(r) for r in rosters.values()))]
            version += 1

        else:
            # unknown event types are ignored (forward compatibility) but versioned
            version += 1

    n_picked = sum(len(r) for r in rosters.values())
    current_pick = n_picked + 1
    total_picks = n_managers * N_ROUNDS
    completed = n_picked >= total_picks
    if completed:
        current_manager_id = manager_by_seat[seat_for_pick(total_picks, n_managers)]
        current_round = N_ROUNDS
    else:
        current_manager_id = manager_by_seat[seat_for_pick(current_pick, n_managers)]
        current_round = round_for_pick(current_pick, n_managers)

    managers = tuple(
        ManagerState(
            manager_id=m["manager_id"],
            display_name=m.get("display_name", m["manager_id"]),
            draft_seat=int(m["draft_seat"]),
            roster_player_codes=tuple(rosters[m["manager_id"]]),
        )
        for m in manager_specs
    )
    league = LeagueState(
        league_id=league_id,
        mode=mode,  # type: ignore[arg-type]
        managers=managers,
        ownership=dict(ownership),
        free_agents=frozenset(set(player_pool) - set(ownership)),
        waiver_order=tuple(m["manager_id"] for m in manager_specs),
        current_gw=int(init.get("current_gw", 1)),
        scheduled_redrafts=tuple(init.get("scheduled_redrafts", ())),
        state_version=version,
    )
    return DraftState(
        league_state=league,
        draft_started=n_picked > 0,
        draft_completed=completed,
        current_pick=min(current_pick, total_picks),
        current_round=current_round,
        current_manager_id=current_manager_id,
        our_manager_id=our_manager_id,
        our_seat=seat_of[our_manager_id],
        available_player_codes=league.free_agents,
    )
