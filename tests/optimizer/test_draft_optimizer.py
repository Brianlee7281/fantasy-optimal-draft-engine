import numpy as np
import pytest

from fplq.config import load_settings
from fplq.optimize.opponent_model import demand_prior, sample_opponent_pick
from fplq.services.draft_service import DraftService
from fplq.state.reducer import StateError

pytest_plugins = ["tests.simulation.conftest"]

MANAGERS = [{"manager_id": f"m{i}", "display_name": f"M{i}", "draft_seat": i}
            for i in range(1, 7)]


def fast_settings():
    s = dict(load_settings())
    s = {**s, "draft": {**s["draft"], "rollouts_per_candidate": 20,
                        "candidate_pool_size": 10, "exact_reval_top_k": 3}}
    return s


def make_service(player_pool, cube):
    demand = demand_prior(list(player_pool),
                          {c: None for c in player_pool},
                          {c: cube.mean_points(c) for c in player_pool})
    svc = DraftService(player_pool, cube, demand, settings=fast_settings())
    svc.init_league("L1", MANAGERS, our_manager_id="m1")
    return svc


def test_opponent_pick_is_legal(player_pool, cube):
    demand = demand_prior(list(player_pool), {c: None for c in player_pool},
                          {c: cube.mean_points(c) for c in player_pool})
    rng = np.random.default_rng(0)
    gks = [c for c in player_pool if player_pool[c].position == "GK"][:2]
    pick = sample_opponent_pick(rng, list(set(player_pool) - set(gks)),
                                gks, player_pool, demand)
    assert player_pool[pick].position != "GK"  # 2 GK already: illegal to add


def test_recommendation_lifecycle(player_pool, cube):
    svc = make_service(player_pool, cube)
    assert svc.is_our_turn()
    rec = svc.recommend()
    v0 = svc.state.league_state.state_version
    assert rec.state_version == v0
    assert rec.candidates and rec.selected_candidate_id
    sel = int(rec.selected_candidate_id)
    assert sel in svc.state.available_player_codes
    ev0 = rec.candidates[0]
    assert 0.0 <= ev0.p_gone_next_pick <= 1.0
    assert ev0.p_available_next_pick + ev0.p_gone_next_pick == pytest.approx(1.0)
    assert ev0.n_rollouts == 20
    # cached while state unchanged
    assert svc.recommend() is rec


def test_real_pick_invalidates_recommendation(player_pool, cube):
    svc = make_service(player_pool, cube)
    rec = svc.recommend()
    svc.record_pick("m1", int(rec.selected_candidate_id))
    assert svc.current_recommendation() is None            # stale
    assert rec.is_stale(svc.state.league_state.state_version)
    assert int(rec.selected_candidate_id) not in svc.state.available_player_codes


def test_not_our_turn_raises(player_pool, cube):
    svc = make_service(player_pool, cube)
    svc.record_pick("m1", int(svc.recommend().selected_candidate_id))
    assert not svc.is_our_turn()
    with pytest.raises(ValueError, match="not our turn"):
        svc.recommend()


def test_undo_restores_pool(player_pool, cube):
    svc = make_service(player_pool, cube)
    rec = svc.recommend()
    code = int(rec.selected_candidate_id)
    svc.record_pick("m1", code)
    svc.undo_last_pick()
    assert code in svc.state.available_player_codes
    assert svc.is_our_turn()


def test_illegal_pick_rejected(player_pool, cube):
    svc = make_service(player_pool, cube)
    some = sorted(player_pool)[0]
    with pytest.raises(StateError):
        svc.record_pick("m3", some)  # not m3's turn
