import numpy as np
import pytest

from fplq.valuation.roster_value import optimal_lineup_scores, replacement_levels, roster_value

pytest_plugins = ["tests.simulation.conftest"]


def pick_roster(pool, comp={"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}):
    roster = []
    used = {p: 0 for p in comp}
    for c in sorted(pool):
        pos = pool[c].position
        if used[pos] < comp[pos]:
            roster.append(c)
            used[pos] += 1
    return roster


def test_optimal_lineup_uses_11_starters_max(cube, player_pool):
    roster = pick_roster(player_pool)
    scores = optimal_lineup_scores(cube, roster, player_pool, 3)
    assert scores.shape == (3, 200)
    # XI score can never exceed sum of top 11 players ignoring formation
    pts = np.asarray(cube.points)[0]
    idx = [cube.player_index[c] for c in roster]
    top11 = np.sort(pts[:, idx], axis=1)[:, ::-1][:, :11].sum(axis=1)
    assert np.all(scores[0] <= top11 + 1e-6)


def test_roster_value_result_fields(cube, player_pool):
    roster = pick_roster(player_pool)
    fa = set(player_pool) - set(roster)
    rv = roster_value(roster, fa, cube, player_pool, horizon=4, gamma=0.97,
                      state_version=5, compute_drop_costs=True)
    assert rv.expected_value > 0
    assert len(rv.weekly_expected_scores) == 4
    assert rv.p10 <= rv.p50 <= rv.p90
    assert rv.state_version == 5
    assert rv.scenario_run_id == cube.ref.scenario_run_id
    assert set(rv.drop_costs) == set(roster)


def test_adding_better_player_increases_value(cube, player_pool):
    roster = pick_roster(player_pool, {"GK": 2, "DEF": 5, "MID": 4, "FWD": 3})
    fa = set(player_pool) - set(roster)
    mids = sorted((c for c in fa if player_pool[c].position == "MID"),
                  key=lambda c: -cube.mean_points(c))
    best, worst = mids[0], mids[-1]
    v_best = roster_value(roster + [best], fa - {best}, cube, player_pool).expected_value
    v_worst = roster_value(roster + [worst], fa - {worst}, cube, player_pool).expected_value
    assert v_best >= v_worst


def test_replacement_level_depends_on_league_state(cube, player_pool):
    all_fa = set(player_pool)
    mids = sorted((c for c in all_fa if player_pool[c].position == "MID"),
                  key=lambda c: -cube.mean_points(c))
    depleted = all_fa - set(mids[:10])   # someone drafted the 10 best MIDs
    r_full = replacement_levels(cube, all_fa, player_pool, 4)
    r_depleted = replacement_levels(cube, depleted, player_pool, 4)
    assert r_depleted["MID"] < r_full["MID"]


def test_determinism_and_cache(cube, player_pool):
    roster = pick_roster(player_pool)
    fa = set(player_pool) - set(roster)
    a = roster_value(roster, fa, cube, player_pool)
    b = roster_value(roster, fa, cube, player_pool)
    assert a == b
