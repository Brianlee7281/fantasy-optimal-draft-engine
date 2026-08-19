"""Shared RosterValue — the single valuation core for every decision engine.

V_H(R) = sum_{h=1..H} gamma^(h-1) * E[OptimalLineupScore(R, h)]
         + gamma^H * TerminalVOR(R)

Optimal lineup per scenario is exact: for a fixed formation, the best XI is
the top-k scorers per position; we take the max over all legal formations.
Replacement level is dynamic — computed from the CURRENT free-agent pool,
never from fixed global position ranks.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Iterable, Mapping, Sequence

import numpy as np

from fplq.domain.contracts import PlayerRef, RosterValueResult
from fplq.domain.formations import legal_formations
from fplq.simulation.scenario_cube import ScenarioCube

_FORMATIONS = legal_formations()

_value_cache: dict[tuple, RosterValueResult] = {}


def _config_hash(horizon: int, gamma: float, mode: str) -> str:
    return hashlib.sha256(f"{horizon}|{gamma}|{mode}".encode()).hexdigest()[:12]


def optimal_lineup_scores(
    cube: ScenarioCube,
    roster_codes: Sequence[int],
    pool: Mapping[int, PlayerRef],
    n_gws: int,
) -> np.ndarray:
    """Per-scenario optimal-XI score. Returns array [n_gws, n_sims]."""
    by_pos: dict[str, list[int]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for c in dict.fromkeys(roster_codes):  # dedupe: a player fields at most once
        if c in pool and c in cube.player_index:
            by_pos[pool[c].position].append(cube.player_index[c])

    G = min(n_gws, len(cube.gameweeks))
    S = cube.points.shape[1]
    out = np.zeros((G, S), dtype=np.float64)

    for gi in range(G):
        pts = cube.points[gi]  # [S, P]
        prefix: dict[str, np.ndarray] = {}
        for pos, idxs in by_pos.items():
            if idxs:
                sub = np.sort(pts[:, idxs], axis=1)[:, ::-1]  # desc
                csum = np.cumsum(sub, axis=1)
                prefix[pos] = np.concatenate([np.zeros((S, 1)), csum], axis=1)
            else:
                prefix[pos] = np.zeros((S, 1))
        # partial rosters fill missing slots with zero (clamped prefix); a
        # full roster MUST field a legal XI even when every total is negative
        # (no zero-XI floor — BLUEPRINT 36 requires 11 starters)
        best = np.full(S, -np.inf)
        for gk, d, m, f in _FORMATIONS:
            total = (
                prefix["GK"][:, min(gk, prefix["GK"].shape[1] - 1)]
                + prefix["DEF"][:, min(d, prefix["DEF"].shape[1] - 1)]
                + prefix["MID"][:, min(m, prefix["MID"].shape[1] - 1)]
                + prefix["FWD"][:, min(f, prefix["FWD"].shape[1] - 1)]
            )
            best = np.maximum(best, total)
        out[gi] = best
    return out


def replacement_levels(
    cube: ScenarioCube,
    free_agents: Iterable[int],
    pool: Mapping[int, PlayerRef],
    n_gws: int,
    top_k: int = 3,
) -> dict[str, float]:
    """Dynamic replacement level: mean per-GW points of the best current free
    agents at each position (depends on live league state)."""
    means: dict[str, list[float]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
    for c in free_agents:
        if c in pool and c in cube.player_index:
            m = cube.mean_points(c, n_gws) / max(n_gws, 1)
            means[pool[c].position].append(m)
    out = {}
    for pos, vals in means.items():
        vals.sort(reverse=True)
        out[pos] = float(np.mean(vals[:top_k])) if vals else 0.0
    return out


def roster_value(
    roster_codes: Sequence[int],
    free_agents: Iterable[int],
    cube: ScenarioCube,
    pool: Mapping[int, PlayerRef],
    *,
    horizon: int = 8,
    gamma: float = 0.97,
    mode: str = "CLASSIC",
    state_version: int = 0,
    compute_drop_costs: bool = False,
) -> RosterValueResult:
    fa_set = frozenset(free_agents)
    key = (cube.ref.scenario_run_id, tuple(sorted(roster_codes)), fa_set,
           horizon, gamma, mode, state_version, compute_drop_costs)
    if key in _value_cache:
        return _value_cache[key]

    G = min(horizon, len(cube.gameweeks))
    scores = optimal_lineup_scores(cube, roster_codes, pool, G)  # [G, S]
    weights = np.array([gamma ** h for h in range(G)])
    per_sim_total = (scores * weights[:, None]).sum(axis=0)      # [S]

    repl = replacement_levels(cube, fa_set, pool, G)
    terminal = 0.0
    for c in roster_codes:
        if c in pool and c in cube.player_index:
            per_gw = cube.mean_points(c, G) / max(G, 1)
            terminal += max(0.0, per_gw - repl[pool[c].position])
    terminal *= gamma ** G

    total = per_sim_total + terminal
    weekly = tuple(float(x) for x in scores.mean(axis=1))

    drop_costs: dict[int, float] = {}
    if compute_drop_costs:
        base_ev = float(total.mean())
        fa_by_pos: dict[str, list[tuple[float, int]]] = {}
        for c in fa_set:
            if c in pool and c in cube.player_index:
                fa_by_pos.setdefault(pool[c].position, []).append(
                    (cube.mean_points(c, G), c))
        for c in list(roster_codes):
            if c not in pool:
                continue
            cands = sorted(fa_by_pos.get(pool[c].position, []), reverse=True)[:1]
            if not cands:
                drop_costs[c] = base_ev
                continue
            alt = [x for x in roster_codes if x != c] + [cands[0][1]]
            alt_scores = optimal_lineup_scores(cube, alt, pool, G)
            alt_ev = float(((alt_scores * weights[:, None]).sum(axis=0) + terminal).mean())
            drop_costs[c] = base_ev - alt_ev

    result = RosterValueResult(
        expected_value=float(total.mean()),
        weekly_expected_scores=weekly,
        p10=float(np.quantile(total, 0.10)),
        p50=float(np.quantile(total, 0.50)),
        p90=float(np.quantile(total, 0.90)),
        terminal_vor=float(terminal),
        drop_costs=drop_costs,
        scenario_run_id=cube.ref.scenario_run_id,
        state_version=state_version,
        valuation_config_hash=_config_hash(horizon, gamma, mode),
    )
    if len(_value_cache) > 20000:
        _value_cache.clear()
    _value_cache[key] = result
    return result
