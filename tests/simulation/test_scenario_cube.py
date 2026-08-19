import numpy as np

from fplq.simulation.scenario_cube import ScenarioCube, build_scenario_cube, stable_seed
from tests.simulation.conftest import make_projection_frame


def test_shapes_and_index(cube, player_pool):
    G, S, P = cube.points.shape
    assert G == 8 and S == 200 and P == len(player_pool)
    assert cube.minutes.shape == (G, S, P)
    assert cube.appeared.shape == (G, S, P)
    assert set(cube.player_index) == set(player_pool)


def test_seed_reproducibility(player_pool, tmp_path):
    frame = make_projection_frame(player_pool, gameweeks=(1, 2))
    r1 = build_scenario_cube(frame, "p", n_sims=100, rng_seed=42,
                             out_dir=tmp_path / "a")
    r2 = build_scenario_cube(frame, "p", n_sims=100, rng_seed=42,
                             out_dir=tmp_path / "b")
    a, b = ScenarioCube(r1), ScenarioCube(r2)
    assert np.array_equal(np.asarray(a.points), np.asarray(b.points))
    assert r1.rng_seed == r2.rng_seed


def test_different_seed_differs(player_pool, tmp_path):
    frame = make_projection_frame(player_pool, gameweeks=(1,))
    a = ScenarioCube(build_scenario_cube(frame, "p", 100, 1, out_dir=tmp_path / "a"))
    b = ScenarioCube(build_scenario_cube(frame, "p", 100, 2, out_dir=tmp_path / "b"))
    assert not np.array_equal(np.asarray(a.points), np.asarray(b.points))


def test_no_points_without_appearance(cube):
    pts = np.asarray(cube.points)
    app = np.asarray(cube.appeared)
    assert np.all(pts[~app] == 0.0)


def test_mean_close_to_projection(cube, player_pool):
    # unconditional mean should approximate proj_mean (mc noise tolerance)
    frame = make_projection_frame(player_pool)
    c0 = sorted(player_pool)[0]
    target = frame[(frame.player_code == c0) & (frame.gameweek == 1)]["proj_mean"].iloc[0]
    i = cube.player_index[c0]
    got = float(np.asarray(cube.points)[0, :, i].mean())
    assert abs(got - target) < 1.0


def test_stable_seed_stable():
    assert stable_seed("a", 1) == stable_seed("a", 1)
    assert stable_seed("a", 1) != stable_seed("a", 2)


def test_calibrated_flag_defaults_false(cube):
    assert cube.ref.calibrated is False  # fallback cubes must not claim calibration
