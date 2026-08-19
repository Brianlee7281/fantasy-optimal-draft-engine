"""Full artificial six-manager 15-round snake draft (BLUEPRINT 64.6)."""
from collections import Counter

import numpy as np
import pytest

from fplq.config import load_settings
from fplq.domain.snake import seat_for_pick
from fplq.optimize.opponent_model import demand_prior, sample_opponent_pick
from fplq.services.draft_service import DraftService
from fplq.state.validator import validate_league_state

pytest_plugins = ["tests.simulation.conftest"]

MANAGERS = [{"manager_id": f"m{i}", "display_name": f"M{i}", "draft_seat": i}
            for i in range(1, 7)]


def test_full_artificial_draft(player_pool, cube):
    settings = dict(load_settings())
    settings = {**settings, "draft": {**settings["draft"],
                                      "rollouts_per_candidate": 8,
                                      "candidate_pool_size": 8,
                                      "exact_reval_top_k": 2}}
    demand = demand_prior(list(player_pool), {c: None for c in player_pool},
                          {c: cube.mean_points(c) for c in player_pool})
    svc = DraftService(player_pool, cube, demand, settings=settings)
    svc.init_league("L-integration", MANAGERS, our_manager_id="m3")

    rng = np.random.default_rng(99)
    versions = [svc.state.league_state.state_version]
    pick_log = []

    while not svc.state.draft_completed:
        ds = svc.state
        mid = ds.current_manager_id
        if svc.is_our_turn():
            rec = svc.recommend()                       # recompute from current state
            assert rec.state_version == ds.league_state.state_version
            code = int(rec.selected_candidate_id)
        else:
            roster = list(ds.league_state.manager(mid).roster_player_codes)
            code = sample_opponent_pick(
                rng, list(ds.available_player_codes), roster, player_pool, demand)
        pick_log.append((ds.current_pick, mid, code))
        svc.record_pick(mid, code)
        versions.append(svc.state.league_state.state_version)
        assert svc.current_recommendation() is None     # every pick invalidates

    final = svc.state.league_state

    # 90 unique players owned
    assert len(final.ownership) == 90
    assert len({c for _, _, c in pick_log}) == 90

    # each roster exactly 15 with 2/5/5/3
    for m in final.managers:
        assert len(m.roster_player_codes) == 15
        counts = Counter(player_pool[c].position for c in m.roster_player_codes)
        assert counts == Counter({"DEF": 5, "MID": 5, "GK": 2, "FWD": 3})

    # no duplicate ownership, validator clean
    assert validate_league_state(final, player_pool) == []

    # pick order correct snake
    for pick_no, mid, _ in pick_log:
        assert final.manager(mid).draft_seat == seat_for_pick(pick_no)

    # state versions strictly monotonic
    assert all(b > a for a, b in zip(versions, versions[1:]))
    assert svc.state.draft_completed
