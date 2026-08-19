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
    picks: list[tuple[int, str, int]] = []  # revertible picks since last correction
    pick_cursor = 0                          # authoritative draft-clock position
    seen: dict[str, str] = {}                # event_id -> payload fingerprint
    version = 1

    for ev in events[1:]:
        fingerprint = repr(sorted(dict(ev.payload).items()))
        if ev.event_id in seen:
            if seen[ev.event_id] != fingerprint:
                raise StateError(
                    f"event_id {ev.event_id} redelivered with a DIFFERENT "
                    "payload; refusing silent data loss")
            continue  # idempotent identical duplicate
        seen[ev.event_id] = fingerprint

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
            pick_no = pick_cursor + 1
            expected_seat = seat_for_pick(pick_no, n_managers)
            if strict and seat_of[mid] != expected_seat:
                raise StateError(
                    f"pick {pick_no} belongs to seat {expected_seat}, "
                    f"not {mid} (seat {seat_of[mid]})"
                )
            ownership[code] = mid
            rosters[mid].append(code)
            picks.append((pick_no, mid, code))
            pick_cursor += 1
            version += 1

        elif ev.event_type == "DRAFT_PICK_REVERTED":
            if not picks:
                raise StateError(
                    "no revertible pick (nothing picked, or the pick history "
                    "was replaced by a manual correction/roster sync)")
            _, mid, code = picks.pop()
            rosters[mid].remove(code)
            del ownership[code]
            pick_cursor -= 1
            version += 1

        elif ev.event_type in ("MANUAL_CORRECTION", "ROSTER_SYNCED"):
            # full ownership replacement: payload["rosters"] = {manager_id: [codes]}
            new_rosters = {str(k): [int(c) for c in v]
                           for k, v in dict(ev.payload["rosters"]).items()}
            new_ownership: dict[int, str] = {}
            for mid, codes in new_rosters.items():
                if mid not in rosters:
                    raise StateError(f"unknown manager {mid}")
                if len(codes) > ROSTER_SIZE:
                    raise StateError(
                        f"correction gives {mid} {len(codes)} players "
                        f"(limit {ROSTER_SIZE})")
                pos_counts: dict[str, int] = {}
                for c in codes:
                    if c not in player_pool:
                        raise StateError(
                            f"correction references unknown player_code {c}")
                    if c in new_ownership:
                        raise StateError(f"player {c} owned twice in correction")
                    new_ownership[c] = mid
                    p = player_pool[c].position
                    pos_counts[p] = pos_counts.get(p, 0) + 1
                    if pos_counts[p] > ROSTER_COMPOSITION[p]:
                        raise StateError(
                            f"correction gives {mid} {pos_counts[p]} {p} "
                            f"(limit {ROSTER_COMPOSITION[p]})")
            ownership = new_ownership
            rosters = {mid: list(new_rosters.get(mid, [])) for mid in rosters}
            # ordering history is lost: nothing recorded before the correction
            # can be reverted, but the draft clock (pick_cursor) is unchanged.
            picks = []
            version += 1

        else:
            # unknown event types are ignored (forward compatibility) but versioned
            version += 1

    # draft clock is the pick cursor, NOT roster sizes: a shrinking manual
    # correction must not rewind the on-the-clock seat
    current_pick = pick_cursor + 1
    total_picks = n_managers * N_ROUNDS
    completed = pick_cursor >= total_picks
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
        draft_started=pick_cursor > 0 or bool(ownership),
        draft_completed=completed,
        current_pick=min(current_pick, total_picks),
        current_round=current_round,
        current_manager_id=current_manager_id,
        our_manager_id=our_manager_id,
        our_seat=seat_of[our_manager_id],
        available_player_codes=league.free_agents,
    )
