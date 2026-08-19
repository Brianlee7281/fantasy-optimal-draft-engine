"""Live recommendation latency benchmark.

The live path must answer within a draft clock without degrading the
optimizer to a static ranking: the benchmark runs the FULL production
configuration (rollouts, candidate pool, exact revaluation) on a
league-sized synthetic pool (~600 players, matching the real 2026/27 pool)
and asserts (a) the rollout machinery actually ran and (b) latency stays
inside the live budget.
"""
import time

import numpy as np
import pytest

from fplq.config import load_settings
from fplq.domain.contracts import PlayerRef
from fplq.optimize.opponent_model import demand_prior
from fplq.services.draft_service import DraftService
from fplq.simulation.scenario_cube import ScenarioCube, build_scenario_cube
from tests.simulation.conftest import make_projection_frame

LIVE_BUDGET_SECONDS = 20.0   # a snake-draft clock is typically 60-120s
POSITIONS_PER_TEAM = {"GK": 3, "DEF": 10, "MID": 10, "FWD": 7}  # 600 players


@pytest.fixture(scope="module")
def big_ctx(tmp_path_factory):
    pool: dict[int, PlayerRef] = {}
    code = 10000
    for t in range(20):
        for pos, n in POSITIONS_PER_TEAM.items():
            for i in range(n):
                pool[code] = PlayerRef(code, f"T{t+1}_{pos}{i}", pos, f"T{t+1}")
                code += 1
    frame = make_projection_frame(pool)
    ref = build_scenario_cube(frame, "bench-proj", n_sims=500, rng_seed=5,
                              out_dir=tmp_path_factory.mktemp("bench_cube"))
    cube = ScenarioCube(ref)
    demand = demand_prior(list(pool), {c: None for c in pool},
                          {c: cube.mean_points(c) for c in pool})
    return pool, cube, demand


def test_live_recommendation_latency(big_ctx):
    pool, cube, demand = big_ctx
    settings = load_settings()   # FULL production settings — no weakening
    svc = DraftService(pool, cube, demand, settings=settings)
    svc.init_league("bench", [
        {"manager_id": f"m{i}", "display_name": f"M{i}", "draft_seat": i}
        for i in range(1, 7)], our_manager_id="m1")

    # worst case: pick 1, maximal pool, 11 opponent picks to our next turn
    t0 = time.perf_counter()
    rec = svc.recommend()
    full_latency = time.perf_counter() - t0

    # the optimizer must be the real thing, not a static ranking
    assert rec.candidates[0].n_rollouts == settings["draft"]["rollouts_per_candidate"]
    assert len(rec.candidates) == settings["draft"]["candidate_pool_size"]
    assert any(0.0 < c.p_gone_next_pick < 1.0 for c in rec.candidates), \
        "survival probabilities are degenerate — rollouts did not run"
    assert full_latency < LIVE_BUDGET_SECONDS, \
        f"full recommendation took {full_latency:.1f}s > {LIVE_BUDGET_SECONDS}s"

    # the instant preview shown while the full rec computes must be fast
    t0 = time.perf_counter()
    fast = svc.fast_rankings(top_n=10)
    fast_latency = time.perf_counter() - t0
    assert fast and fast_latency < 1.0, \
        f"fast preview took {fast_latency:.2f}s (must be ~instant)"

    print(f"\nlatency: full recommendation {full_latency:.2f}s "
          f"({rec.candidates[0].n_rollouts} rollouts x "
          f"{len(rec.candidates)} candidates), fast preview {fast_latency*1000:.0f}ms")
