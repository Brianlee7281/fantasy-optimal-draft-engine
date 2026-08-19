import pytest

from fplq.domain.snake import seat_for_pick
from fplq.state.reducer import StateError, reduce_events
from fplq.state.validator import validate_league_state
from fplq.state.draft import is_our_turn, legal_candidates, next_picks_for, remaining_position_slots

from tests.conftest import make_init_event, pick_event


def seat_manager(pick_no: int) -> str:
    return f"m{seat_for_pick(pick_no)}"


def test_init_only(player_pool):
    ds = reduce_events(player_pool, [make_init_event()])
    assert ds.current_pick == 1
    assert ds.current_manager_id == "m1"
    assert not ds.draft_started and not ds.draft_completed
    assert len(ds.available_player_codes) == len(player_pool)
    assert validate_league_state(ds.league_state, player_pool) == []


def test_pick_updates_state(player_pool):
    code = next(iter(sorted(player_pool)))
    events = [make_init_event(), pick_event(1, "m1", code)]
    ds = reduce_events(player_pool, events)
    assert ds.current_pick == 2
    assert ds.current_manager_id == "m2"
    assert code not in ds.available_player_codes
    assert code in ds.league_state.manager("m1").roster_player_codes
    assert ds.league_state.ownership[code] == "m1"
    assert ds.league_state.state_version == 2


def test_duplicate_event_id_idempotent(player_pool):
    code = next(iter(sorted(player_pool)))
    ev = pick_event(1, "m1", code)
    ds = reduce_events(player_pool, [make_init_event(), ev, ev])
    assert ds.current_pick == 2
    assert len(ds.league_state.manager("m1").roster_player_codes) == 1


def test_double_ownership_rejected(player_pool):
    codes = sorted(player_pool)
    events = [make_init_event(), pick_event(1, "m1", codes[0]),
              pick_event(2, "m2", codes[0])]
    with pytest.raises(StateError, match="already owned"):
        reduce_events(player_pool, events)


def test_wrong_seat_rejected(player_pool):
    codes = sorted(player_pool)
    with pytest.raises(StateError, match="belongs to seat"):
        reduce_events(player_pool, [make_init_event(), pick_event(1, "m3", codes[0])])


def test_position_limit_rejected(player_pool):
    gks = sorted(c for c, p in player_pool.items() if p.position == "GK")
    events = [make_init_event()]
    # snake round1 m1..m6, round2 m6..m1; give m1 picks 1,12,13 -> 3 GK attempt
    events.append(pick_event(1, "m1", gks[0]))
    n = 2
    for pick in range(2, 12):
        others = sorted(c for c, p in player_pool.items()
                        if p.position == "MID" and c not in
                        {e.payload.get("player_code") for e in events[1:]})
        events.append(pick_event(n, seat_manager(pick), others[0]))
        n += 1
    events.append(pick_event(n, "m1", gks[1]))  # pick 12 (m1): 2nd GK ok
    events.append(pick_event(n + 1, "m1", gks[2]))  # pick 13 (m1): 3rd GK illegal
    with pytest.raises(StateError, match="limit"):
        reduce_events(player_pool, events)


def test_revert_undoes_last_pick(player_pool):
    from datetime import datetime, timezone
    from fplq.domain.contracts import LeagueEvent
    codes = sorted(player_pool)
    revert = LeagueEvent("ev-rev", "DRAFT_PICK_REVERTED",
                         datetime(2026, 8, 1, tzinfo=timezone.utc), {})
    ds = reduce_events(player_pool, [make_init_event(), pick_event(1, "m1", codes[0]), revert])
    assert ds.current_pick == 1
    assert codes[0] in ds.available_player_codes
    assert ds.league_state.manager("m1").roster_player_codes == ()


def test_reducer_determinism(player_pool):
    codes = sorted(player_pool)
    events = [make_init_event()]
    for i in range(1, 13):
        events.append(pick_event(i, seat_manager(i), codes[i]))
    a = reduce_events(player_pool, events)
    b = reduce_events(player_pool, events)
    assert a == b


def test_helpers(player_pool):
    ds = reduce_events(player_pool, [make_init_event()])
    assert is_our_turn(ds)  # our_manager_id=m1, pick 1
    assert next_picks_for(ds, "m1") == [1, 12]
    assert next_picks_for(ds, "m6") == [6, 7]
    slots = remaining_position_slots(ds, "m1", player_pool)
    assert slots == {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
    assert len(legal_candidates(ds, "m1", player_pool)) == len(player_pool)
