"""Weekly lineup optimizer using the shared ScenarioCube."""
from __future__ import annotations

from itertools import combinations
from typing import Mapping, Sequence

import numpy as np

from fplq.domain.contracts import PlayerRef
from fplq.domain.formations import legal_formations
from fplq.simulation.scenario_cube import ScenarioCube


def optimize_lineup(
    roster_codes: Sequence[int],
    cube: ScenarioCube,
    pool: Mapping[int, PlayerRef],
    gameweek_index: int = 0,
) -> dict:
    """Best expected starting XI for one gameweek + ordered bench.

    Exact: enumerates formation x top-scorer selections on expected points
    (optimal for expectation since selection within position is by mean).
    """
    pts = np.asarray(cube.points[gameweek_index])  # [S, P]
    means = {c: float(pts[:, cube.player_index[c]].mean())
             for c in roster_codes if c in cube.player_index}
    by_pos: dict[str, list[int]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for c in roster_codes:
        if c in pool and c in means:
            by_pos[pool[c].position].append(c)
    for pos in by_pos:
        by_pos[pos].sort(key=lambda c: -means[c])

    best = None
    for gk, d, m, f in legal_formations():
        if (len(by_pos["GK"]) < gk or len(by_pos["DEF"]) < d
                or len(by_pos["MID"]) < m or len(by_pos["FWD"]) < f):
            continue
        xi = (by_pos["GK"][:gk] + by_pos["DEF"][:d]
              + by_pos["MID"][:m] + by_pos["FWD"][:f])
        ev = sum(means[c] for c in xi)
        if best is None or ev > best["expected_points"]:
            best = {"formation": f"{d}-{m}-{f}", "starters": xi,
                    "expected_points": ev}
    if best is None:
        raise ValueError("roster cannot field a legal XI")
    bench = sorted((c for c in roster_codes if c in means and c not in best["starters"]),
                   key=lambda c: -means[c])
    # bench GK last by convention
    bench.sort(key=lambda c: pool[c].position == "GK")
    best["bench_order"] = bench
    best["player_means"] = means
    return best


def recommend_free_agents(
    roster_codes: Sequence[int],
    free_agents: Sequence[int],
    cube: ScenarioCube,
    pool: Mapping[int, PlayerRef],
    *,
    horizon: int = 8,
    gamma: float = 0.97,
    top_n: int = 10,
    state_version: int = 0,
) -> list[dict]:
    """Same-position OUT->IN swaps ranked by shared roster_value delta."""
    from fplq.valuation.roster_value import roster_value

    base = roster_value(roster_codes, free_agents, cube, pool,
                        horizon=horizon, gamma=gamma,
                        state_version=state_version).expected_value
    swaps = []
    fa_by_pos: dict[str, list[int]] = {}
    for c in free_agents:
        if c in pool and c in cube.player_index:
            fa_by_pos.setdefault(pool[c].position, []).append(c)
    for pos in fa_by_pos:
        fa_by_pos[pos].sort(key=lambda c: -cube.mean_points(c, horizon))
        fa_by_pos[pos] = fa_by_pos[pos][:8]

    for out_c in roster_codes:
        if out_c not in pool:
            continue
        for in_c in fa_by_pos.get(pool[out_c].position, []):
            new_roster = [c for c in roster_codes if c != out_c] + [in_c]
            new_fa = [c for c in free_agents if c != in_c] + [out_c]
            ev = roster_value(new_roster, new_fa, cube, pool,
                              horizon=horizon, gamma=gamma,
                              state_version=state_version).expected_value
            delta = ev - base
            if delta > 0:
                swaps.append({"out": out_c, "in": in_c, "delta": delta,
                              "position": pool[out_c].position})
    swaps.sort(key=lambda s: -s["delta"])
    return swaps[:top_n]
