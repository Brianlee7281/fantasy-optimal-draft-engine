"""Adversarial audit regression tests for the event-sourced league state.

These tests document invariant violations found during audit of:
  src/fplq/state/reducer.py
  src/fplq/state/validator.py
  src/fplq/services/draft_service.py

Referenced invariants: AGENTS.md architectural invariants 8-11,
BLUEPRINT 5.3 (deterministic reducer), 7.3 (hard state invariants),
64.3 (state tests: duplicate idempotency, undo behavior, pick order,
position limits).

EXPECTED: several of these tests FAIL against the current code. They are
regression tests for confirmed bugs; do not "fix" the tests, fix the code.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from fplq.domain.contracts import LeagueEvent
from fplq.services.draft_service import DraftService
from fplq.state.reducer import StateError, reduce_events
from fplq.state.validator import validate_league_state

from tests.conftest import make_init_event, pick_event

TS = datetime(2026, 8, 1, tzinfo=timezone.utc)


def ev(event_id: str, event_type: str, payload: dict) -> LeagueEvent:
    return LeagueEvent(
        event_id=event_id, event_type=event_type,
        created_at_utc=TS, payload=payload,
    )


def first_three_picks(player_pool):
    """Legal picks 1-3 by seats 1,2,3 (m1,m2,m3), distinct GK/DEF codes."""
    codes = list(player_pool)
    return [
        pick_event(1, "m1", codes[0]),
        pick_event(2, "m2", codes[1]),
        pick_event(3, "m3", codes[2]),
    ]


# ---------------------------------------------------------------------------
# Issue 1: DRAFT_PICK_REVERTED after MANUAL_CORRECTION crashes with KeyError
# (picks list is rebuilt as placeholder tuples ("?", 0); revert pops one and
# does rosters["?"].remove(0) -> KeyError, not a StateError, and no revert).
# Violates BLUEPRINT 64.3 "undo behavior" and 5.3 (reducer must produce a
# state or a domain error for every legal event sequence).
# ---------------------------------------------------------------------------
def test_revert_after_manual_correction_must_not_crash(player_pool):
    codes = list(player_pool)
    events = [make_init_event(), *first_three_picks(player_pool)]
    # Correction that keeps the same rosters (a pure resync), then an undo.
    events.append(ev("ev-corr", "MANUAL_CORRECTION", {
        "rosters": {"m1": [codes[0]], "m2": [codes[1]], "m3": [codes[2]]},
    }))
    events.append(ev("ev-undo", "DRAFT_PICK_REVERTED", {}))
    try:
        state = reduce_events(player_pool, events)
    except StateError:
        # A clean domain error ("cannot revert across a correction") would
        # also be acceptable behavior.
        return
    # If it claims to succeed, the state must actually have 2 owned players.
    assert len(state.league_state.ownership) == 2


# ---------------------------------------------------------------------------
# Issue 2: seat/pick-order enforcement breaks after MANUAL_CORRECTION because
# pick count is inferred from roster sizes. A correction that removes a bogus
# player (shrinking total count) makes the reducer believe the draft is at an
# earlier overall pick, rejecting the legitimate on-clock manager.
# Violates BLUEPRINT 64.3 "snake pick order".
# ---------------------------------------------------------------------------
def test_seat_enforcement_after_shrinking_correction(player_pool):
    codes = list(player_pool)
    events = [make_init_event(), *first_three_picks(player_pool)]
    # Commissioner ruling: m2's pick 2 was invalid and is removed entirely.
    events.append(ev("ev-corr", "MANUAL_CORRECTION", {
        "rosters": {"m1": [codes[0]], "m3": [codes[2]]},
    }))
    # In the real league the draft clock is still at overall pick 4 => m4.
    # The reducer now thinks only 2 picks were made => pick 3 => seat 3,
    # and rejects m4's perfectly legal pick.
    events.append(pick_event(4, "m4", codes[3]))
    state = reduce_events(player_pool, events)  # currently raises StateError
    assert codes[3] in state.league_state.manager("m4").roster_player_codes


# ---------------------------------------------------------------------------
# Issue 3: duplicate event_id with a DIFFERENT payload is silently swallowed.
# Idempotency (BLUEPRINT 64.3 "duplicate event idempotency") is only sound
# for byte-identical redeliveries; a conflicting payload under a reused id is
# silent data loss and should be rejected.
# ---------------------------------------------------------------------------
def test_duplicate_event_id_with_conflicting_payload_rejected(player_pool):
    codes = list(player_pool)
    dup_a = pick_event(1, "m1", codes[0])
    dup_b = LeagueEvent(
        event_id=dup_a.event_id,  # same id
        event_type="DRAFT_PICKED",
        created_at_utc=TS,
        payload={"manager_id": "m1", "player_code": codes[5]},  # different!
    )
    with pytest.raises(StateError):
        reduce_events(player_pool, [make_init_event(), dup_a, dup_b])


# ---------------------------------------------------------------------------
# Issue 4a: MANUAL_CORRECTION bypasses position limits, roster size, and the
# player-pool membership check inside the reducer itself.
# Violates AGENTS.md invariants 10 (roster composition) and BLUEPRINT 7.3.
# ---------------------------------------------------------------------------
def test_manual_correction_position_limit_enforced_by_reducer(player_pool):
    gks = [c for c, p in player_pool.items() if p.position == "GK"]
    events = [make_init_event(), ev("ev-corr", "MANUAL_CORRECTION", {
        "rosters": {"m1": gks[:5]},  # 5 GKs; limit is 2
    })]
    with pytest.raises(StateError):
        reduce_events(player_pool, events)


def test_manual_correction_unknown_player_code_rejected(player_pool):
    events = [make_init_event(), ev("ev-corr", "MANUAL_CORRECTION", {
        "rosters": {"m1": [999999]},  # not in pool
    })]
    with pytest.raises(StateError):
        reduce_events(player_pool, events)


# Issue 4b: worse, a subsequent DRAFT_PICKED after an out-of-pool correction
# crashes with KeyError while counting positions (player_pool[c] lookup).
def test_pick_after_out_of_pool_correction_no_keyerror(player_pool):
    codes = list(player_pool)
    events = [
        make_init_event(),
        # Bad code lands on m2; count=1 so next pick is 2 => seat 2 => m2,
        # whose position-count loop then does player_pool[999999] -> KeyError.
        ev("ev-corr", "MANUAL_CORRECTION", {"rosters": {"m2": [999999]}}),
        pick_event(1, "m2", codes[0]),
    ]
    try:
        reduce_events(player_pool, events)
    except StateError:
        pass  # domain error acceptable
    # KeyError propagating out of the reducer is the bug.


# ---------------------------------------------------------------------------
# Issue 5: DraftService.load_journal replays via _append_replay, which skips
# validate_league_state. A journal containing an invalid MANUAL_CORRECTION
# loads without complaint, producing a state that violates BLUEPRINT 7.3
# hard invariants (the very ones _append enforces on the live path).
# ---------------------------------------------------------------------------
def test_load_journal_rejects_invalid_state(player_pool, tmp_path):
    gks = [c for c, p in player_pool.items() if p.position == "GK"]
    journal = tmp_path / "journal.jsonl"
    init = make_init_event()
    corr = ev("ev-corr", "MANUAL_CORRECTION", {"rosters": {"m1": gks[:6]}})
    with open(journal, "w") as f:
        for e in (init, corr):
            f.write(json.dumps({
                "event_id": e.event_id, "event_type": e.event_type,
                "created_at_utc": e.created_at_utc.isoformat(),
                "payload": dict(e.payload), "source": e.source,
            }) + "\n")
    svc = DraftService(player_pool, cube=None, demand_rank={})
    with pytest.raises(StateError):
        svc.load_journal(journal)
    # Proof the loaded state is invalid if no error was raised:
    # errors = validate_league_state(svc.state.league_state, player_pool)


# ---------------------------------------------------------------------------
# Cleared checks (should PASS): documenting audited non-issues.
# ---------------------------------------------------------------------------
def test_reducer_determinism(player_pool):
    events = [make_init_event(), *first_three_picks(player_pool)]
    s1 = reduce_events(player_pool, events)
    s2 = reduce_events(dict(reversed(list(player_pool.items()))), events)
    assert s1.league_state.ownership == s2.league_state.ownership
    assert s1.league_state.state_version == s2.league_state.state_version
    assert s1.current_pick == s2.current_pick


def test_identical_duplicate_is_idempotent(player_pool):
    codes = list(player_pool)
    p = pick_event(1, "m1", codes[0])
    s = reduce_events(player_pool, [make_init_event(), p, p])
    assert len(s.league_state.ownership) == 1
    assert s.current_pick == 2


def test_load_journal_does_not_double_write(player_pool, tmp_path):
    journal = tmp_path / "j.jsonl"
    svc = DraftService(player_pool, cube=None, demand_rank={},
                       journal_path=journal)
    mgrs = [{"manager_id": f"m{i}", "display_name": f"M{i}", "draft_seat": i}
            for i in range(1, 7)]
    svc.init_league("L1", mgrs, "m1")
    codes = list(player_pool)
    svc.record_pick("m1", codes[0])
    n_before = len(journal.read_text().splitlines())
    svc2 = DraftService(player_pool, cube=None, demand_rank={},
                        journal_path=journal)
    svc2.load_journal(journal)
    assert len(journal.read_text().splitlines()) == n_before


def test_free_agents_disjoint_from_ownership(player_pool):
    events = [make_init_event(), *first_three_picks(player_pool)]
    s = reduce_events(player_pool, events)
    ls = s.league_state
    assert not set(ls.ownership) & ls.free_agents
    assert set(ls.ownership) | ls.free_agents == set(player_pool)
    assert validate_league_state(ls, player_pool) == []


def test_undo_via_service_and_journal_roundtrip(player_pool, tmp_path):
    journal = tmp_path / "j.jsonl"
    svc = DraftService(player_pool, cube=None, demand_rank={},
                       journal_path=journal)
    mgrs = [{"manager_id": f"m{i}", "display_name": f"M{i}", "draft_seat": i}
            for i in range(1, 7)]
    svc.init_league("L1", mgrs, "m1")
    codes = list(player_pool)
    svc.record_pick("m1", codes[0])
    svc.undo_last_pick()
    svc2 = DraftService(player_pool, cube=None, demand_rank={})
    state = svc2.load_journal(journal)
    assert state.league_state.ownership == {}
    assert state.current_pick == 1
