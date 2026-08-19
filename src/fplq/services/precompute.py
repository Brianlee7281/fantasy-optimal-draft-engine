"""Pre-draft precomputation of initial candidate evaluations for all seats.

Because the draft order is random and unknown until just before the draft,
we can precompute — for each of the six possible seats — the recommendation
at OUR FIRST pick, assuming opponents before us take the highest-demand
legal players (the deterministic mode of the opponent model). Cached results
are keyed by the scenario cube's content-addressed run id, so a stale cache
can never be served against different projections.

The cache is an instant PREVIEW for the first pick; the live engine always
recomputes the full lookahead recommendation from the actual observed state.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Mapping

from fplq.config import DATA_DIR, load_settings
from fplq.domain.contracts import PlayerRef
from fplq.services.draft_service import DraftService
from fplq.simulation.scenario_cube import ScenarioCube

N_SEATS = 6


def _cache_path(cube_run_id: str, base: Path | None = None) -> Path:
    d = Path(base) if base else DATA_DIR / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"draft_precompute_{cube_run_id}.json"


def precompute_all_seats(
    pool: Mapping[int, PlayerRef],
    cube: ScenarioCube,
    demand_rank: Mapping[int, float],
    settings: dict | None = None,
    manager_names: list[str] | None = None,
    cache_dir: Path | None = None,
) -> dict:
    settings = settings or load_settings()
    names = manager_names or [f"Manager {i}" for i in range(1, N_SEATS + 1)]
    result: dict[str, dict] = {}

    for seat in range(1, N_SEATS + 1):
        svc = DraftService(pool, cube, demand_rank, settings=settings)
        specs = [{"manager_id": f"m{i}", "display_name": names[i - 1],
                  "draft_seat": None} for i in range(1, N_SEATS + 1)]
        svc.init_league(f"precompute-seat-{seat}", specs,
                        our_manager_id=f"m{seat}")
        svc.set_draft_order([f"m{i}" for i in range(1, N_SEATS + 1)],
                            our_manager_id=f"m{seat}")
        # opponents before our first pick take the top-demand legal player
        # (deterministic mode of the opponent model)
        while not svc.is_our_turn():
            ds = svc.state
            mid = ds.current_manager_id
            from fplq.state.draft import legal_candidates
            legal = legal_candidates(ds, mid, pool)
            choice = min(legal, key=lambda c: demand_rank.get(c, 1e9))
            svc.record_pick(mid, choice, source="precompute")
        rec = svc.recommend()
        result[f"seat_{seat}"] = {
            "our_first_pick": svc.state.current_pick,
            "assumed_taken_before_us": sorted(
                svc.state.league_state.ownership),
            "selected_player_code": int(rec.selected_candidate_id),
            "candidates": [dataclasses.asdict(c) for c in rec.candidates],
            "state_version": rec.state_version,
        }

    payload = {
        "scenario_run_id": cube.ref.scenario_run_id,
        "projection_run_id": cube.ref.projection_run_id,
        "calibrated": cube.ref.calibrated,
        "seats": result,
    }
    path = _cache_path(cube.ref.scenario_run_id, cache_dir)
    path.write_text(json.dumps(payload, indent=2, default=str))
    return payload


def load_precomputed(cube_run_id: str, seat: int,
                     cache_dir: Path | None = None) -> dict | None:
    """Return the cached seat entry, or None if absent/stale (wrong cube)."""
    path = _cache_path(cube_run_id, cache_dir)
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if payload.get("scenario_run_id") != cube_run_id:
        return None  # stale cache from different projections — never serve
    return payload["seats"].get(f"seat_{seat}")
