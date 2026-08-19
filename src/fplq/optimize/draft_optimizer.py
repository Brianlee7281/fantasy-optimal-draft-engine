"""Live draft optimizer (BLUEPRINT 37): rollout lookahead + exact revaluation.

Stage A: ~20 legal candidates, Monte Carlo rollouts of opponent picks until
our next own pick (and follow-up pick), fast mean-based roster valuation.
Stage B: top-K candidates re-valued with the shared roster_value().
Common random numbers: rollout r uses the same RNG seed for every candidate.

The recommendation is NEVER simply the highest raw xPts player.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Sequence

import numpy as np

from fplq.domain.contracts import (
    DecisionContext,
    DraftCandidateEvaluation,
    DraftState,
    PlayerRef,
    Recommendation,
    ROSTER_COMPOSITION,
)
from fplq.domain.snake import seat_for_pick
from fplq.simulation.scenario_cube import ScenarioCube, stable_seed
from fplq.state.draft import legal_candidates, next_picks_for, remaining_position_slots
from fplq.state.reducer import N_ROUNDS
from fplq.optimize.opponent_model import sample_opponent_pick
from fplq.valuation.roster_value import roster_value


@dataclass
class FastValuer:
    """Deterministic mean-based roster value for cheap rollout evaluation."""

    mean_per_gw: dict[int, float]          # player_code -> per-GW mean points
    pool: Mapping[int, PlayerRef]
    horizon: int
    gamma: float

    @classmethod
    def from_cube(cls, cube: ScenarioCube, pool: Mapping[int, PlayerRef],
                  horizon: int, gamma: float) -> "FastValuer":
        g = min(horizon, len(cube.gameweeks))
        means = cube.points[:g].mean(axis=1).sum(axis=0) / max(g, 1)  # [P]
        mpg = {c: float(means[i]) for c, i in cube.player_index.items()}
        return cls(mpg, pool, horizon, gamma)

    def value(self, roster_codes: Sequence[int]) -> float:
        """Greedy expected optimal-lineup value on mean points (exact for
        means): best legal formation of top scorers per position."""
        from fplq.domain.formations import legal_formations
        by_pos: dict[str, list[float]] = {"GK": [], "DEF": [], "MID": [], "FWD": []}
        for c in dict.fromkeys(roster_codes):  # dedupe: field each player once
            p = self.pool.get(c)
            if p is not None:
                by_pos[p.position].append(self.mean_per_gw.get(c, 0.0))
        for v in by_pos.values():
            v.sort(reverse=True)
        # partial rosters are valued by filling missing XI slots with zeros
        # (list slicing clamps); no zero floor — a full roster must field a
        # legal XI even when its value is negative
        best = -float("inf")
        for gk, d, m, f in legal_formations():
            total = (sum(by_pos["GK"][:gk]) + sum(by_pos["DEF"][:d])
                     + sum(by_pos["MID"][:m]) + sum(by_pos["FWD"][:f]))
            best = max(best, total)
        # bench depth gets a small weight so 12th-15th players still matter
        all_means = sorted((self.mean_per_gw.get(c, 0.0) for c in roster_codes),
                           reverse=True)
        bench = sum(all_means[11:]) * 0.15
        weight = sum(self.gamma ** h for h in range(self.horizon))
        return (best + bench) * weight


def position_scarcity(
    available: Sequence[int], pool: Mapping[int, PlayerRef],
    fast: FastValuer, pos: str, top_k: int = 8,
) -> float:
    """Drop-off between best and k-th best available at a position."""
    vals = sorted((fast.mean_per_gw.get(c, 0.0) for c in available
                   if c in pool and pool[c].position == pos), reverse=True)
    if len(vals) < 2:
        return vals[0] if vals else 0.0
    k = min(top_k, len(vals) - 1)
    return vals[0] - vals[k]


def _simulate_to_pick(
    rng: np.random.Generator,
    available: set[int],
    rosters: dict[str, list[int]],
    manager_by_seat: dict[int, str],
    from_pick: int,
    to_pick: int,
    pool: Mapping[int, PlayerRef],
    demand_rank: Mapping[int, float],
    opp_cfg: dict,
    total_picks: int,
) -> None:
    """Simulate opponent picks for overall picks [from_pick, to_pick)."""
    n = len(manager_by_seat)
    for pk in range(from_pick, min(to_pick, total_picks + 1)):
        mid = manager_by_seat[seat_for_pick(pk, n)]
        choice = sample_opponent_pick(
            rng, list(available), rosters[mid], pool, demand_rank,
            temperature=opp_cfg["opponent_temperature"],
            position_need_bonus=opp_cfg["position_need_bonus"],
            roster_need_bonus=opp_cfg["roster_need_bonus"],
        )
        available.discard(choice)
        rosters[mid].append(choice)


def _best_greedy_pick(available: set[int], roster: list[int],
                      pool: Mapping[int, PlayerRef], fast: FastValuer) -> int | None:
    pos_counts: dict[str, int] = {}
    for c in roster:
        if c in pool:
            pos_counts[pool[c].position] = pos_counts.get(pool[c].position, 0) + 1
    best_c, best_v = None, -np.inf
    base = fast.value(roster)
    # cheap pre-rank then exact delta on top few
    cand = sorted(
        (c for c in available
         if c in pool and pos_counts.get(pool[c].position, 0) < ROSTER_COMPOSITION[pool[c].position]),
        key=lambda c: -fast.mean_per_gw.get(c, 0.0))[:12]
    for c in cand:
        v = fast.value(roster + [c]) - base
        if v > best_v:
            best_c, best_v = c, v
    return best_c


def fast_candidate_rankings(
    ds: DraftState,
    pool: Mapping[int, PlayerRef],
    cube: ScenarioCube,
    demand_rank: Mapping[int, float],
    settings: dict,
    top_n: int = 15,
) -> list[dict]:
    """Instant state-aware candidate preview (no rollouts).

    This is a PREVIEW shown while the full lookahead recommendation computes.
    It is still dynamic — fast marginal roster delta against the live roster
    and pool — but it carries no survival probabilities and must never be
    presented as the final recommendation.
    """
    val_cfg = settings["valuation"]
    fast = FastValuer.from_cube(cube, pool, val_cfg["horizon_gws"], val_cfg["gamma"])
    our_roster = list(ds.league_state.manager(ds.our_manager_id).roster_player_codes)
    base = fast.value(our_roster)
    legal = legal_candidates(ds, ds.our_manager_id, pool)
    rows = []
    for c in legal:
        rows.append({
            "player_code": c,
            "fast_roster_delta": fast.value(our_roster + [c]) - base,
            "mean_per_gw": fast.mean_per_gw.get(c, 0.0),
            "position": pool[c].position,
            "official_draft_rank": demand_rank.get(c),
        })
    rows.sort(key=lambda r: -r["fast_roster_delta"])
    rows = rows[:top_n]
    for r in rows:
        r["position_scarcity"] = position_scarcity(
            list(ds.available_player_codes), pool, fast, r["position"])
    return rows


def recommend_draft_pick(
    ds: DraftState,
    pool: Mapping[int, PlayerRef],
    cube: ScenarioCube,
    demand_rank: Mapping[int, float],
    settings: dict,
    *,
    projection_run_id: str = "",
    model_bundle_id: str = "fallback",
    config_hash: str = "",
    git_sha: str = "",
) -> Recommendation:
    if ds.current_manager_id != ds.our_manager_id:
        raise ValueError("not our turn; recommendation is only computed on our pick")

    draft_cfg = settings["draft"]
    val_cfg = settings["valuation"]
    horizon, gamma = val_cfg["horizon_gws"], val_cfg["gamma"]
    n_managers = len(ds.league_state.managers)
    total_picks = n_managers * N_ROUNDS
    manager_by_seat = {m.draft_seat: m.manager_id for m in ds.league_state.managers}

    fast = FastValuer.from_cube(cube, pool, horizon, gamma)
    our_roster = list(ds.league_state.manager(ds.our_manager_id).roster_player_codes)
    base_fast = fast.value(our_roster)

    # Stage A candidates: legal, ranked by fast marginal value
    legal = legal_candidates(ds, ds.our_manager_id, pool)
    legal.sort(key=lambda c: -(fast.value(our_roster + [c]) - base_fast))
    candidates = legal[: draft_cfg["candidate_pool_size"]]
    if not candidates:
        raise RuntimeError("no legal candidates available")

    our_picks = next_picks_for(ds, ds.our_manager_id, k=3)
    next_own = our_picks[1] if len(our_picks) > 1 else None
    second_own = our_picks[2] if len(our_picks) > 2 else None

    n_roll = draft_cfg["rollouts_per_candidate"]
    opp_cfg = draft_cfg
    base_seed = stable_seed(cube.ref.scenario_run_id, ds.league_state.state_version,
                            ds.current_pick)

    survive_next = {c: 0 for c in candidates}
    survive_second = {c: 0 for c in candidates}
    rollout_values: dict[int, list[float]] = {c: [] for c in candidates}

    for r in range(n_roll):
        # --- survival rollout (we don't pick candidate; what do opponents take?)
        rng = np.random.default_rng(base_seed + r)  # common random numbers
        avail0 = set(ds.available_player_codes)
        rosters0 = {m.manager_id: list(m.roster_player_codes)
                    for m in ds.league_state.managers}
        taken_before_next: set[int] = set()
        taken_before_second: set[int] = set()
        if next_own is not None:
            # simulate a generic pick for us (best greedy) then opponents;
            # OUR OWN simulated picks must NOT count as "gone" — survival is
            # an opponent-demand quantity (we could always have taken the
            # candidate ourselves)
            sim_avail = set(avail0)
            sim_rosters = {k: list(v) for k, v in rosters0.items()}
            our_sim_picks: set[int] = set()
            our_generic = _best_greedy_pick(sim_avail, sim_rosters[ds.our_manager_id], pool, fast)
            if our_generic is not None:
                sim_avail.discard(our_generic)
                sim_rosters[ds.our_manager_id].append(our_generic)
                our_sim_picks.add(our_generic)
            _simulate_to_pick(rng, sim_avail, sim_rosters, manager_by_seat,
                              ds.current_pick + 1, next_own, pool, demand_rank,
                              opp_cfg, total_picks)
            taken_before_next = (avail0 - sim_avail) - our_sim_picks
            if second_own is not None:
                follow = _best_greedy_pick(sim_avail, sim_rosters[ds.our_manager_id], pool, fast)
                if follow is not None:
                    sim_avail.discard(follow)
                    sim_rosters[ds.our_manager_id].append(follow)
                    our_sim_picks.add(follow)
                _simulate_to_pick(rng, sim_avail, sim_rosters, manager_by_seat,
                                  next_own + 1, second_own, pool, demand_rank,
                                  opp_cfg, total_picks)
                taken_before_second = (avail0 - sim_avail) - our_sim_picks

        for c in candidates:
            if c not in taken_before_next:
                survive_next[c] += 1
            if c not in taken_before_second:
                survive_second[c] += 1

        # --- candidate rollouts with the same random numbers
        for c in candidates:
            rng_c = np.random.default_rng(base_seed + r)  # CRN across candidates
            avail = set(avail0)
            rosters = {k: list(v) for k, v in rosters0.items()}
            avail.discard(c)
            rosters[ds.our_manager_id].append(c)
            if next_own is not None:
                _simulate_to_pick(rng_c, avail, rosters, manager_by_seat,
                                  ds.current_pick + 1, next_own, pool,
                                  demand_rank, opp_cfg, total_picks)
                follow = _best_greedy_pick(avail, rosters[ds.our_manager_id], pool, fast)
                if follow is not None:
                    avail.discard(follow)
                    rosters[ds.our_manager_id].append(follow)
            rollout_values[c].append(fast.value(rosters[ds.our_manager_id]))

    # Stage B: exact revaluation of the top-K by rollout mean
    order = sorted(candidates, key=lambda c: -float(np.mean(rollout_values[c])))
    top_k = order[: draft_cfg["exact_reval_top_k"]]
    exact_now: dict[int, float] = {}
    base_exact = roster_value(
        our_roster, ds.available_player_codes, cube, pool,
        horizon=horizon, gamma=gamma,
        state_version=ds.league_state.state_version).expected_value
    for c in top_k:
        rv = roster_value(
            our_roster + [c], ds.available_player_codes - {c}, cube, pool,
            horizon=horizon, gamma=gamma,
            state_version=ds.league_state.state_version)
        exact_now[c] = rv.expected_value

    evaluations = []
    for c in order:
        vals = np.array(rollout_values[c])
        # a survival probability for a pick that does not exist is undefined,
        # not a confident 1.0 — report NaN
        p_avail = survive_next[c] / n_roll if next_own is not None else float("nan")
        p_avail_two = (survive_second[c] / n_roll if second_own is not None
                       else float("nan"))
        evaluations.append(DraftCandidateEvaluation(
            player_code=c,
            current_roster_delta=float(
                exact_now[c] - base_exact if c in exact_now
                else fast.value(our_roster + [c]) - base_fast),
            expected_future_roster_value=float(vals.mean()),
            p_available_next_pick=p_avail,
            p_gone_next_pick=1.0 - p_avail,
            p_available_two_own_picks_later=p_avail_two,
            p10=float(np.quantile(vals, 0.10)),
            p50=float(np.quantile(vals, 0.50)),
            p90=float(np.quantile(vals, 0.90)),
            position_scarcity=position_scarcity(
                list(ds.available_player_codes), pool, fast, pool[c].position),
            official_draft_rank=demand_rank.get(c),
            n_rollouts=n_roll,
        ))

    # final choice: expected future roster value among exactly re-valued top-K,
    # broken toward exact current delta — never raw xPts alone
    def action_value(ev: DraftCandidateEvaluation) -> float:
        exact_bonus = (exact_now.get(ev.player_code, 0.0) - base_exact) * 0.25 \
            if ev.player_code in exact_now else 0.0
        return ev.expected_future_roster_value + exact_bonus

    selected = max((e for e in evaluations if e.player_code in exact_now),
                   key=action_value, default=evaluations[0])

    explanation = {
        "base_roster_fast_value": base_fast,
        "base_roster_exact_value": base_exact,
        "selected_expected_future_value": selected.expected_future_roster_value,
        "selected_current_delta": selected.current_roster_delta,
        "selected_p_gone_next_pick": selected.p_gone_next_pick,
        "selected_position_scarcity": selected.position_scarcity,
        "next_own_pick": next_own,
        "mode_calibrated": cube.ref.calibrated,
    }

    return Recommendation(
        recommendation_id=uuid.uuid4().hex[:12],
        kind="DRAFT_PICK",
        created_at_utc=datetime.now(timezone.utc),
        decision_context=DecisionContext(
            decision_type="DRAFT",
            season=settings["season"],
            gameweek=ds.league_state.current_gw,
            cutoff_utc=datetime.now(timezone.utc),
            league_id=ds.league_state.league_id,
            state_version=ds.league_state.state_version,
        ),
        state_version=ds.league_state.state_version,
        projection_run_id=projection_run_id,
        scenario_run_id=cube.ref.scenario_run_id,
        model_bundle_id=model_bundle_id,
        config_hash=config_hash,
        git_sha=git_sha,
        selected_candidate_id=str(selected.player_code),
        candidates=tuple(evaluations),
        explanation=explanation,
    )
