import numpy as np
import pandas as pd
import pytest

from fplq.simulation.scenario_cube import ScenarioCube, build_scenario_cube


def make_projection_frame(pool, gameweeks=(1, 2, 3, 4, 5, 6, 7, 8)) -> pd.DataFrame:
    """Synthetic projection frame for TESTS ONLY (never a production path)."""
    rng = np.random.default_rng(7)
    codes = sorted(pool)
    base = {c: max(0.5, 6.5 - 0.05 * i + rng.normal(0, 0.3))
            for i, c in enumerate(codes)}
    rows = []
    for gw in gameweeks:
        for c in codes:
            rows.append({
                "player_code": c, "gameweek": gw,
                "proj_mean": base[c], "p_play": 0.92,
                "expected_minutes": 80.0, "resid_sigma": 2.5,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def cube(player_pool, tmp_path) -> ScenarioCube:
    frame = make_projection_frame(player_pool)
    ref = build_scenario_cube(frame, "test-proj", n_sims=200,
                              rng_seed=123, out_dir=tmp_path / "cube")
    return ScenarioCube(ref)
