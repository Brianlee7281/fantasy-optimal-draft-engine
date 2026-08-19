"""Opponent draft model V1 (BLUEPRINT 37.2).

utility(j, i) = -rank_component_i + position_need_bonus + roster_need_bonus
               + Gumbel noise (temperature) — Gumbel-max sampling is exactly a
Plackett-Luce choice over exp(utility/T).
Temperature and bonuses are [DEFAULT] until fitted from observed picks.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from fplq.domain.contracts import PlayerRef, ROSTER_COMPOSITION


def demand_prior(
    player_codes: Sequence[int],
    draft_rank: Mapping[int, float | None],
    fallback_score: Mapping[int, float],
) -> dict[int, float]:
    """Rank-like demand score (lower = more demanded). Uses official
    draft_rank when present, otherwise rank of the fallback value score."""
    ranked = sorted(player_codes,
                    key=lambda c: -(fallback_score.get(c, 0.0)))
    fallback_rank = {c: i + 1.0 for i, c in enumerate(ranked)}
    out = {}
    for c in player_codes:
        dr = draft_rank.get(c)
        out[c] = float(dr) if dr is not None and not np.isnan(dr) else fallback_rank[c]
    return out


def sample_opponent_pick(
    rng: np.random.Generator,
    available: Sequence[int],
    roster_codes: Sequence[int],
    pool: Mapping[int, PlayerRef],
    demand_rank: Mapping[int, float],
    *,
    temperature: float = 6.0,
    position_need_bonus: float = 40.0,
    roster_need_bonus: float = 15.0,
    top_n: int = 60,
) -> int:
    """Sample one opponent pick via Gumbel-max over utility."""
    pos_counts: dict[str, int] = {}
    for c in roster_codes:
        if c in pool:
            pos_counts[pool[c].position] = pos_counts.get(pool[c].position, 0) + 1

    legal = []
    for c in available:
        p = pool.get(c)
        if p is None:
            continue
        if pos_counts.get(p.position, 0) < ROSTER_COMPOSITION[p.position]:
            legal.append(c)
    if not legal:
        raise RuntimeError("no legal pick available for opponent")

    legal.sort(key=lambda c: demand_rank.get(c, 1e9))
    legal = legal[:top_n]

    n_slots = {p: ROSTER_COMPOSITION[p] - pos_counts.get(p, 0)
               for p in ROSTER_COMPOSITION}
    total_left = sum(n_slots.values())

    util = np.empty(len(legal))
    for i, c in enumerate(legal):
        p = pool[c]
        need_frac = n_slots[p.position] / max(total_left, 1)
        util[i] = (
            -demand_rank.get(c, 1e9)
            + position_need_bonus * need_frac
            + roster_need_bonus * (1.0 if n_slots[p.position] == ROSTER_COMPOSITION[p.position] else 0.0)
        )
    gumbel = rng.gumbel(0.0, max(temperature, 1e-6), size=len(legal))
    return legal[int(np.argmax(util + gumbel))]
