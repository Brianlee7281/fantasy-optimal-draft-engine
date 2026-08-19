"""Adversarial audit regression tests (Monte Carlo reproducibility, BLUEPRINT 30/32).

These tests document CONFIRMED defects; they are expected to FAIL until the
production code is fixed. Do not delete on failure — fix src/ instead.
"""
import numpy as np
import pandas as pd
import pytest

from fplq.simulation.scenario_cube import ScenarioCube, build_scenario_cube
from fplq.valuation.roster_value import roster_value, _value_cache

pytest_plugins = ["tests.simulation.conftest"]


def _frame(mean=2.0, sigma=2.0, p_play=0.9, exp_min=80.0, gws=(1,), codes=(1,)):
    return pd.DataFrame([
        {"player_code": c, "gameweek": gw, "proj_mean": mean, "p_play": p_play,
         "expected_minutes": exp_min, "resid_sigma": sigma}
        for gw in gws for c in codes])


# --- Issue 1: run_id ignores inputs; same dir silently overwritten -----------

def test_run_id_collision_different_inputs_overwrites_arrays(tmp_path):
    """Two cubes with different projections but same projection_run_id + seed
    share one run_id/out_dir; the second build silently overwrites the first
    (append-only / reproducibility violation: an existing ScenarioCubeRef now
    points at different data)."""
    d = tmp_path / "cube"
    r1 = build_scenario_cube(_frame(mean=1.0), "projA", n_sims=100,
                             rng_seed=42, out_dir=d)
    a = np.load(r1.points_array_path).copy()
    r2 = build_scenario_cube(_frame(mean=9.0), "projA", n_sims=100,
                             rng_seed=42, out_dir=d)
    assert r1.scenario_run_id != r2.scenario_run_id, \
        "different inputs must not share a scenario_run_id"
    assert np.array_equal(np.load(r1.points_array_path), a), \
        "arrays behind an existing ScenarioCubeRef were overwritten"


def test_run_id_distinguishes_n_sims_when_seed_given(tmp_path):
    r1 = build_scenario_cube(_frame(), "projA", n_sims=100, rng_seed=42,
                             out_dir=tmp_path / "a")
    r2 = build_scenario_cube(_frame(), "projA", n_sims=50, rng_seed=42,
                             out_dir=tmp_path / "b")
    assert r1.scenario_run_id != r2.scenario_run_id


# --- Issue 2: minutes mean not preserved when exp_min / p_play > 90 ----------

def test_minutes_unconditional_mean_preserved(tmp_path):
    """cond_min = exp_min / p_play is clipped to 90, so E[minutes] collapses
    to p_play * 90 < expected_minutes. exp_min=80, p_play=0.8 -> E=72."""
    ref = build_scenario_cube(_frame(p_play=0.8, exp_min=80.0), "projM",
                              n_sims=200_000, rng_seed=3, out_dir=tmp_path / "m")
    cube = ScenarioCube(ref)
    emp = float(np.asarray(cube.minutes[0, :, 0]).mean())
    assert emp == pytest.approx(80.0, abs=1.0), \
        f"E[minutes]={emp:.1f}, expected_minutes=80 (bias {emp - 80:+.1f})"


# --- Issue 3: roster_value cache ignores free_agents -------------------------

def test_roster_value_cache_not_stale_across_free_agent_pools(cube, player_pool):
    _value_cache.clear()
    codes = sorted(player_pool)
    roster = codes[:5]
    v_rich = roster_value(roster, codes[5:], cube, player_pool, state_version=7)
    v_poor = roster_value(roster, codes[5:7], cube, player_pool, state_version=7)
    _value_cache.clear()
    v_poor_fresh = roster_value(roster, codes[5:7], cube, player_pool,
                                state_version=7)
    assert v_poor.terminal_vor == pytest.approx(v_poor_fresh.terminal_vor), \
        "cache returned a result computed against a different free-agent pool"


def test_roster_value_cache_not_stale_across_colliding_cubes(tmp_path, player_pool):
    """Consequence of Issue 1: two cubes with identical run_id but different
    data hit the same cache key."""
    _value_cache.clear()
    codes = sorted(player_pool)
    rA = build_scenario_cube(_frame(mean=2.0, gws=(1, 2), codes=codes), "projC",
                             n_sims=200, rng_seed=9, out_dir=tmp_path / "A")
    rB = build_scenario_cube(_frame(mean=8.0, gws=(1, 2), codes=codes), "projC",
                             n_sims=200, rng_seed=9, out_dir=tmp_path / "B")
    cA, cB = ScenarioCube(rA), ScenarioCube(rB)
    vA = roster_value(codes[:11], codes[11:], cA, player_pool, state_version=1)
    vB = roster_value(codes[:11], codes[11:], cB, player_pool, state_version=1)
    assert vB.expected_value != pytest.approx(vA.expected_value), \
        "different cube data returned identical (cached) valuation"


# --- Cleared behaviors (should PASS): documented as regression guards --------

def test_rebuild_same_inputs_same_seed_is_bitwise_identical(tmp_path):
    r1 = build_scenario_cube(_frame(gws=(1, 2)), "projR", n_sims=200,
                             rng_seed=11, out_dir=tmp_path / "r1")
    r2 = build_scenario_cube(_frame(gws=(1, 2)), "projR", n_sims=200,
                             rng_seed=11, out_dir=tmp_path / "r2")
    assert np.array_equal(np.load(r1.points_array_path),
                          np.load(r2.points_array_path))
    assert np.array_equal(np.load(r1.minutes_array_path),
                          np.load(r2.minutes_array_path))


def test_points_unconditional_mean_close_small_mean(tmp_path):
    """round+clip(-4) bias is immaterial at sigma=2 (analytic +0.0065 at
    proj_mean 0.5); guard that it stays small."""
    ref = build_scenario_cube(_frame(mean=0.5, sigma=2.0, p_play=0.9), "projP",
                              n_sims=400_000, rng_seed=1, out_dir=tmp_path / "p")
    cube = ScenarioCube(ref)
    emp = float(np.asarray(cube.points[0, :, 0], dtype=np.float64).mean())
    assert emp == pytest.approx(0.5, abs=0.03)
