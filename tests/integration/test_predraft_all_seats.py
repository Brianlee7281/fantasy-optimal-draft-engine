"""Pre-draft workflow: random draft order revealed late, all six seats.

For each seat 1..6: initialize WITHOUT a known seat, reveal a random order,
set our seat via DRAFT_ORDER_SET (no restart/recreation), run the full
90-pick snake draft with the real optimizer at every one of our turns, and
verify pick positions, roster legality, unique ownership, and staleness.
"""
from collections import Counter

import numpy as np
import pytest

from fplq.config import load_settings
from fplq.domain.snake import picks_for_seat, seat_for_pick
from fplq.optimize.opponent_model import demand_prior, sample_opponent_pick
from fplq.services.draft_service import DraftService
from fplq.services.precompute import load_precomputed, precompute_all_seats
from fplq.state.draft import is_our_turn, legal_candidates, next_picks_for
from fplq.state.reducer import StateError
from fplq.state.validator import validate_league_state

pytest_plugins = ["tests.simulation.conftest"]

NAMES = ["Ana", "Bo", "Cy", "Dee", "Ed", "Fay"]


def fast_settings():
    s = dict(load_settings())
    return {**s, "draft": {**s["draft"], "rollouts_per_candidate": 6,
                           "candidate_pool_size": 6, "exact_reval_top_k": 2}}


def specs_without_seats():
    return [{"manager_id": f"m{i+1}", "display_name": NAMES[i],
             "draft_seat": None} for i in range(6)]


def make_demand(player_pool, cube):
    return demand_prior(list(player_pool), {c: None for c in player_pool},
                        {c: cube.mean_points(c) for c in player_pool})


@pytest.mark.parametrize("our_seat", [1, 2, 3, 4, 5, 6])
def test_full_draft_from_random_seat(player_pool, cube, our_seat):
    demand = make_demand(player_pool, cube)
    svc = DraftService(player_pool, cube, demand, settings=fast_settings())

    # 1. initialize without a known seat
    our_id = "m3"  # we always know WHO we are, never WHERE we draft
    ds = svc.init_league(f"L-seat{our_seat}", specs_without_seats(), our_id)
    assert ds.status == "WAITING_FOR_ORDER"
    assert ds.our_seat is None
    assert not is_our_turn(ds)
    with pytest.raises(StateError, match="order not set"):
        svc.record_pick(our_id, sorted(player_pool)[0])

    # 2. reveal a random order that puts us at `our_seat`
    rng = np.random.default_rng(100 + our_seat)
    others = [m for m in ["m1", "m2", "m4", "m5", "m6"]]
    rng.shuffle(others)
    order = others[: our_seat - 1] + [our_id] + others[our_seat - 1:]
    ds = svc.set_draft_order(order, our_manager_id=our_id)
    assert ds.status == "READY"
    assert ds.our_seat == our_seat
    expected_picks = picks_for_seat(our_seat, 15)
    assert next_picks_for(ds, our_id, k=15) == expected_picks

    # 3. complete the full 90-pick snake draft
    our_pick_numbers = []
    while not svc.state.draft_completed:
        ds = svc.state
        mid = ds.current_manager_id
        if svc.is_our_turn():
            rec = svc.recommend()
            assert rec.state_version == ds.league_state.state_version
            our_pick_numbers.append(ds.current_pick)
            code = int(rec.selected_candidate_id)
        else:
            roster = list(ds.league_state.manager(mid).roster_player_codes)
            code = sample_opponent_pick(rng, list(ds.available_player_codes),
                                        roster, player_pool, demand)
        v = ds.league_state.state_version
        svc.record_current_pick(code)   # manager inferred from snake order
        assert svc.state.league_state.state_version > v
        # no stale recommendation survives any new pick
        assert svc.current_recommendation() is None
        assert code not in svc.state.available_player_codes

    final = svc.state.league_state
    # all 15 of our pick positions correct for this seat
    assert our_pick_numbers == expected_picks
    # every manager roster legal, exactly 90 unique owned players
    assert len(final.ownership) == 90
    for m in final.managers:
        assert len(m.roster_player_codes) == 15
        counts = Counter(player_pool[c].position for c in m.roster_player_codes)
        assert counts == Counter({"DEF": 5, "MID": 5, "GK": 2, "FWD": 3})
    assert validate_league_state(final, player_pool) == []
    assert svc.state.status == "COMPLETE"


def test_order_locked_after_first_pick(player_pool, cube):
    demand = make_demand(player_pool, cube)
    svc = DraftService(player_pool, cube, demand, settings=fast_settings())
    svc.init_league("L-lock", specs_without_seats(), "m1")
    svc.set_draft_order([f"m{i}" for i in range(1, 7)])
    first = svc.state.current_manager_id
    svc.record_current_pick(sorted(player_pool)[0])
    with pytest.raises(StateError, match="after picks"):
        svc.set_draft_order(list(reversed([f"m{i}" for i in range(1, 7)])))
    assert first == "m1"


def test_order_must_be_permutation(player_pool, cube):
    demand = make_demand(player_pool, cube)
    svc = DraftService(player_pool, cube, demand, settings=fast_settings())
    svc.init_league("L-perm", specs_without_seats(), "m1")
    with pytest.raises(StateError, match="permutation"):
        svc.set_draft_order(["m1", "m1", "m2", "m3", "m4", "m5"])


def test_precompute_all_seats_and_cache(player_pool, cube, tmp_path):
    demand = make_demand(player_pool, cube)
    payload = precompute_all_seats(player_pool, cube, demand,
                                   settings=fast_settings(),
                                   cache_dir=tmp_path)
    assert set(payload["seats"]) == {f"seat_{s}" for s in range(1, 7)}
    for s in range(1, 7):
        entry = load_precomputed(cube.ref.scenario_run_id, s, cache_dir=tmp_path)
        assert entry is not None
        assert entry["our_first_pick"] == s          # round 1: pick == seat
        assert entry["selected_player_code"] in player_pool
        assert len(entry["assumed_taken_before_us"]) == s - 1
        assert entry["candidates"]
    # a different cube id must never be served stale cache
    assert load_precomputed("other-cube", 1, cache_dir=tmp_path) is None
