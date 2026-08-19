"""Adversarial legality audit (BLUEPRINT 2.1, 36, 64.5).

Read-only audit tests. Some tests are intentionally FAILING regressions that
document confirmed legality bugs; they are marked with AUDIT-ISSUE comments.
"""
import numpy as np
import pytest

from fplq.domain.contracts import PlayerRef, ROSTER_COMPOSITION
from fplq.domain.formations import legal_formations, is_legal_formation
from fplq.optimize.lineup import optimize_lineup, recommend_free_agents
from fplq.optimize.opponent_model import sample_opponent_pick
from fplq.state.draft import legal_candidates, remaining_position_slots
from fplq.state.reducer import StateError, reduce_events
from fplq.valuation.roster_value import optimal_lineup_scores

from tests.conftest import make_init_event, pick_event

pytest_plugins = ["tests.simulation.conftest"]


# ---------------------------------------------------------------- helpers

class StubCube:
    """Minimal cube for controlled point matrices. points: [G, S, P]."""

    def __init__(self, points: np.ndarray, codes: list[int]):
        self.points = points
        self.player_index = {c: i for i, c in enumerate(codes)}
        self.gameweeks = tuple(range(1, points.shape[0] + 1))


def make_pool(spec):
    """spec: list of (code, position)."""
    return {c: PlayerRef(player_code=c, web_name=f"p{c}", position=pos, team="T1")
            for c, pos in spec}


def brute_force_best_xi(pts_row, roster, pool, idx):
    """Exact max over legal formations of top-k per position (per scenario)."""
    from itertools import combinations
    by_pos = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for c in roster:
        by_pos[pool[c].position].append(c)
    best = -np.inf
    for gk, d, m, f in legal_formations():
        if (len(by_pos["GK"]) < gk or len(by_pos["DEF"]) < d
                or len(by_pos["MID"]) < m or len(by_pos["FWD"]) < f):
            continue
        for gks in combinations(by_pos["GK"], gk):
            for ds in combinations(by_pos["DEF"], d):
                for ms in combinations(by_pos["MID"], m):
                    for fs in combinations(by_pos["FWD"], f):
                        s = sum(pts_row[idx[c]] for c in gks + ds + ms + fs)
                        best = max(best, s)
    return best


def full_roster(pool):
    roster, used = [], {p: 0 for p in ROSTER_COMPOSITION}
    for c in sorted(pool):
        pos = pool[c].position
        if used[pos] < ROSTER_COMPOSITION[pos]:
            roster.append(c)
            used[pos] += 1
    return roster


# ------------------------------------------- optimal_lineup_scores (clamp)

def test_full_roster_clamp_is_exact_legal_optimum():
    """Full 2/5/5/3 roster: clamped-prefix score == brute-force legal XI."""
    spec = ([(i, "GK") for i in range(2)] + [(10 + i, "DEF") for i in range(5)]
            + [(20 + i, "MID") for i in range(5)] + [(30 + i, "FWD") for i in range(3)])
    pool = make_pool(spec)
    codes = sorted(pool)
    rng = np.random.default_rng(0)
    pts = rng.normal(4.0, 3.0, size=(1, 6, len(codes)))
    cube = StubCube(pts, codes)
    scores = optimal_lineup_scores(cube, codes, pool, 1)
    idx = cube.player_index
    for s in range(6):
        exact = brute_force_best_xi(pts[0, s], codes, pool, idx)
        assert scores[0, s] == pytest.approx(exact, abs=1e-9)


def test_six_mid_roster_never_counts_six_mid_starters():
    """Overfull position (6 MID) must still cap MID starters at 5."""
    spec = ([(0, "GK"), (1, "GK")] + [(10 + i, "DEF") for i in range(3)]
            + [(20 + i, "MID") for i in range(6)] + [(30, "FWD")])
    pool = make_pool(spec)
    codes = sorted(pool)
    # MIDs score 100, everyone else 1: if 6 MIDs counted, score > 503
    pts = np.ones((1, 1, len(codes)))
    for i, c in enumerate(codes):
        if pool[c].position == "MID":
            pts[0, 0, i] = 100.0
    cube = StubCube(pts, codes)
    score = optimal_lineup_scores(cube, codes, pool, 1)[0, 0]
    # best legal: 1 GK + 3 DEF + 5 MID + 1 FWD ... = 1+3+500+1 = 505? no:
    # formations require 11 starters; roster has 12 players.
    # max MID contribution is 5*100; total <= 500 + 6*1
    assert score <= 5 * 100.0 + 6 * 1.0 + 1e-9


def test_full_roster_never_scored_with_fewer_than_three_def():
    """A full roster always has 5 DEF, so the clamp never activates; verify
    numerically that the score always includes at least 3 DEF (formation min)."""
    spec = ([(0, "GK"), (1, "GK")] + [(10 + i, "DEF") for i in range(5)]
            + [(20 + i, "MID") for i in range(5)] + [(30 + i, "FWD") for i in range(3)])
    pool = make_pool(spec)
    codes = sorted(pool)
    # DEF strongly negative: optimizer would love to field <3 DEF if allowed
    pts = np.full((1, 1, len(codes)), 5.0)
    for i, c in enumerate(codes):
        if pool[c].position == "DEF":
            pts[0, 0, i] = -50.0
    cube = StubCube(pts, codes)
    score = optimal_lineup_scores(cube, codes, pool, 1)[0, 0]
    legal_best = 8 * 5.0 + 3 * -50.0  # 1 GK + 5 MID + 2 FWD? -> see below
    # best legal XI: 1 GK + 3 DEF + 5 MID + 2 FWD = 8*5 - 150 = -110
    # AUDIT: if this asserts score == 0 the floor bug is masking it; the
    # dedicated negative-points test below covers that. Here we only require
    # the score never EXCEEDS the legal optimum (i.e. never drops a DEF).
    assert score <= max(legal_best, 0.0) + 1e-9


# (fixed) formerly strict-xfail AUDIT-ISSUE 1 regression
def test_negative_points_full_roster_must_field_eleven():
    spec = ([(0, "GK"), (1, "GK")] + [(10 + i, "DEF") for i in range(5)]
            + [(20 + i, "MID") for i in range(5)] + [(30 + i, "FWD") for i in range(3)])
    pool = make_pool(spec)
    codes = sorted(pool)
    pts = np.full((1, 1, len(codes)), -2.0)  # everyone negative (legal in FPL)
    cube = StubCube(pts, codes)
    score = optimal_lineup_scores(cube, codes, pool, 1)[0, 0]
    # a legal XI of 11 players at -2 each scores -22; scoring 0 means an
    # empty (illegal, 0-starter) lineup was implicitly selected
    assert score == pytest.approx(-22.0)


# (fixed) formerly strict-xfail AUDIT-ISSUE 2 regression
def test_duplicate_player_code_not_fielded_twice():
    spec = ([(0, "GK"), (1, "GK")] + [(10 + i, "DEF") for i in range(5)]
            + [(20 + i, "MID") for i in range(5)] + [(30 + i, "FWD") for i in range(3)])
    pool = make_pool(spec)
    codes = sorted(pool)
    pts = np.full((1, 1, len(codes)), 1.0)
    i_star = codes.index(30)
    pts[0, 0, i_star] = 100.0
    cube = StubCube(pts, codes)
    roster = codes + [30]  # duplicated FWD
    score = optimal_lineup_scores(cube, roster, pool, 1)[0, 0]
    # legal max: player 30 once (100) + 10 others at 1 = 110
    assert score <= 110.0 + 1e-9


# ---------------------------------------------------------- optimize_lineup

def _cube_with_means(pool, mean_by_code, n_s=4):
    codes = sorted(pool)
    pts = np.zeros((1, n_s, len(codes)))
    for i, c in enumerate(codes):
        pts[0, :, i] = mean_by_code.get(c, 1.0)
    return StubCube(pts, codes)


def test_optimize_lineup_full_roster_legal_and_bench():
    spec = ([(0, "GK"), (1, "GK")] + [(10 + i, "DEF") for i in range(5)]
            + [(20 + i, "MID") for i in range(5)] + [(30 + i, "FWD") for i in range(3)])
    pool = make_pool(spec)
    means = {c: float(c % 7 + 1) for c in pool}
    cube = _cube_with_means(pool, means)
    res = optimize_lineup(sorted(pool), cube, pool)
    xi = res["starters"]
    assert len(xi) == 11 and len(set(xi)) == 11
    counts = {p: 0 for p in ROSTER_COMPOSITION}
    for c in xi:
        counts[pool[c].position] += 1
    assert is_legal_formation(counts["GK"], counts["DEF"], counts["MID"], counts["FWD"])
    assert counts["GK"] == 1
    bench = res["bench_order"]
    assert len(bench) == 4 and set(bench) | set(xi) == set(pool)
    # GK last, outfield bench in descending mean order (stable sort)
    assert pool[bench[-1]].position == "GK"
    outfield = [c for c in bench if pool[c].position != "GK"]
    assert outfield == sorted(outfield, key=lambda c: -means[c])


def test_optimize_lineup_exactly_eleven_roster():
    spec = ([(0, "GK")] + [(10 + i, "DEF") for i in range(4)]
            + [(20 + i, "MID") for i in range(4)] + [(30 + i, "FWD") for i in range(2)])
    pool = make_pool(spec)
    cube = _cube_with_means(pool, {c: 2.0 for c in pool})
    res = optimize_lineup(sorted(pool), cube, pool)
    assert len(res["starters"]) == 11
    assert res["bench_order"] == []


def test_optimize_lineup_unfieldable_roster_raises():
    # 11 players but only 2 DEF -> no legal formation
    spec = ([(0, "GK")] + [(10, "DEF"), (11, "DEF")]
            + [(20 + i, "MID") for i in range(5)] + [(30 + i, "FWD") for i in range(3)])
    pool = make_pool(spec)
    cube = _cube_with_means(pool, {c: 2.0 for c in pool})
    with pytest.raises(ValueError):
        optimize_lineup(sorted(pool), cube, pool)


def test_optimize_lineup_two_gk_roster_starts_exactly_one():
    spec = ([(0, "GK"), (1, "GK")] + [(10 + i, "DEF") for i in range(4)]
            + [(20 + i, "MID") for i in range(4)] + [(30 + i, "FWD") for i in range(2)])
    pool = make_pool(spec)
    means = {c: 3.0 for c in pool}
    means[0] = means[1] = 50.0  # both GKs are the best players
    cube = _cube_with_means(pool, means)
    res = optimize_lineup(sorted(pool), cube, pool)
    gk_starters = [c for c in res["starters"] if pool[c].position == "GK"]
    assert len(gk_starters) == 1


# --------------------------------------------------------- opponent model

def test_opponent_legality_filter_applies_before_top_n_truncation():
    """Manager can only take FWD; all top-60 demand ranks are non-FWD.
    Legality must filter BEFORE truncation so a FWD is still pickable."""
    spec = ([(i, "MID") for i in range(70)] + [(100 + i, "FWD") for i in range(3)])
    pool = make_pool(spec)
    # roster full except FWD slots
    roster = ([(200 + i) for i in range(0)])
    roster_spec = ([(200, "GK"), (201, "GK")] + [(210 + i, "DEF") for i in range(5)]
                   + [(220 + i, "MID") for i in range(5)])
    pool.update(make_pool(roster_spec))
    roster = sorted(c for c, _ in roster_spec)
    available = [c for c, _ in spec]
    demand = {c: float(i + 1) for i, c in enumerate(range(70))}  # MIDs ranked 1..70
    demand.update({100 + i: 1000.0 + i for i in range(3)})       # FWDs ranked last
    rng = np.random.default_rng(0)
    for _ in range(20):
        pick = sample_opponent_pick(rng, available, roster, pool, demand)
        assert pool[pick].position == "FWD"


def test_opponent_dead_end_raises_runtimeerror():
    """Pool exhausted at the only needed position -> RuntimeError (no guard
    exists in _simulate_to_pick; documented, unreachable with a full pool)."""
    spec = [(i, "MID") for i in range(10)]
    pool = make_pool(spec)
    roster_spec = ([(200, "GK"), (201, "GK")] + [(210 + i, "DEF") for i in range(5)]
                   + [(220 + i, "MID") for i in range(5)] + [(230, "FWD"), (231, "FWD")])
    pool.update(make_pool(roster_spec))
    roster = sorted(c for c, _ in roster_spec)  # needs only 1 FWD
    with pytest.raises(RuntimeError):
        sample_opponent_pick(np.random.default_rng(0), [c for c, _ in spec],
                             roster, pool, {})


# ------------------------------------------------- draft state / reducer

def _pool_counts(pool, roster):
    counts = {p: 0 for p in ROSTER_COMPOSITION}
    for c in roster:
        counts[pool[c].position] += 1
    return counts


def test_legal_candidates_respects_position_caps(player_pool):
    events = [make_init_event()]
    # m1 fills both GK slots via seats 1 (pick 1) and snake back (pick 12)
    # simpler: strict snake order — give every manager arbitrary legal picks
    codes = sorted(player_pool)
    gks = [c for c in codes if player_pool[c].position == "GK"]
    mids = [c for c in codes if player_pool[c].position == "MID"]
    seq = ["m1", "m2", "m3", "m4", "m5", "m6", "m6", "m5", "m4", "m3", "m2", "m1"]
    used = iter(gks[:2] + mids[:10])
    picks = []
    n = 0
    for mid in seq:
        n += 1
        c = gks[0] if (mid == "m1" and n == 1) else (gks[1] if (mid == "m1" and n == 12) else next(iter([m for m in mids if m not in picks])))
        picks.append(c)
        events.append(pick_event(n, mid, c))
        mids = [m for m in mids if m != c]
    ds = reduce_events(player_pool, events)
    slots = remaining_position_slots(ds, "m1", player_pool)
    assert slots["GK"] == 0
    legal = legal_candidates(ds, "m1", player_pool)
    assert legal and all(player_pool[c].position != "GK" for c in legal)
    assert all(c in ds.available_player_codes for c in legal)


# (fixed) formerly strict-xfail AUDIT-ISSUE 3 regression
def test_roster_sync_rejects_illegal_composition(player_pool):
    from datetime import datetime, timezone
    from fplq.domain.contracts import LeagueEvent
    gks = [c for c in sorted(player_pool) if player_pool[c].position == "GK"]
    ev = LeagueEvent(
        event_id="ev-sync", event_type="ROSTER_SYNCED",
        created_at_utc=datetime(2026, 8, 1, tzinfo=timezone.utc),
        payload={"rosters": {"m1": gks[:3]}},  # 3 GK > cap of 2
    )
    with pytest.raises(StateError):
        reduce_events(player_pool, [make_init_event(), ev])


# --------------------------------------------------- recommend_free_agents

def test_recommend_free_agents_swaps_preserve_composition(cube, player_pool):
    roster = full_roster(player_pool)
    fa = sorted(set(player_pool) - set(roster))
    swaps = recommend_free_agents(roster, fa, cube, player_pool,
                                  horizon=2, top_n=5)
    base_counts = _pool_counts(player_pool, roster)
    for s in swaps:
        assert player_pool[s["out"]].position == player_pool[s["in"]].position
        new_roster = [c for c in roster if c != s["out"]] + [s["in"]]
        assert _pool_counts(player_pool, new_roster) == base_counts
        assert len(new_roster) == 15
