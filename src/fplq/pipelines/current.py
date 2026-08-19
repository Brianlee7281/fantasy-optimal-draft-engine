"""Current-season production pipeline: ingest -> silver -> projections -> cube.

Real data only. If the network/official API is unavailable, ingestion fails
explicitly. Projections are FALLBACK_RANKING (real official data, explicitly
uncalibrated) until models are trained on real history.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fplq.config import ARTIFACTS_DIR, DATA_DIR, load_settings
from fplq.domain.contracts import PlayerRef, ScenarioCubeRef
from fplq.ingest.fpl_api import DraftBootstrapAdapter, FetchError, FplAdapter
from fplq.ingest.snapshots import SnapshotStore
from fplq.models.projection import build_fallback_projections, persist_projection_run
from fplq.normalize.players import (
    load_player_table,
    merge_player_table,
    normalize_draft_bootstrap,
    normalize_fpl_bootstrap,
    player_pool_from_table,
    save_player_table,
)
from fplq.simulation.scenario_cube import ScenarioCube, build_scenario_cube


class IngestError(RuntimeError):
    pass


def ingest_current() -> Path:
    """Fetch real official data, snapshot it, build the silver player table."""
    store = SnapshotStore()
    fpl = FplAdapter(store)
    try:
        payload, info = fpl.fetch_bootstrap()
    except FetchError as exc:
        raise IngestError(
            f"official FPL bootstrap unreachable: {exc}. "
            "No fabricated data will be substituted."
        ) from exc
    if info["schema_drift"]:
        print("WARNING: fpl_bootstrap schema fingerprint changed (drift)")

    fpl_df = normalize_fpl_bootstrap(payload)

    draft_df = None
    try:
        d_payload, d_info = DraftBootstrapAdapter(store).fetch_bootstrap()
        draft_df = normalize_draft_bootstrap(d_payload)
        if d_info["schema_drift"]:
            print("WARNING: draft_bootstrap schema fingerprint changed (drift)")
    except FetchError as exc:
        print(f"WARNING: draft bootstrap unavailable ({exc}); "
              "continuing without official draft_rank")

    merged = merge_player_table(fpl_df, draft_df)
    lineage = {"fpl_snapshot": info["meta"].snapshot_id,
               "draft_snapshot": getattr(d_info["meta"], "snapshot_id", None)
               if draft_df is not None else None}
    return save_player_table(merged, lineage)


@dataclass
class ProductionContext:
    pool: dict[int, PlayerRef]
    player_table: pd.DataFrame
    demand_rank: dict[int, float]
    cube: ScenarioCube
    projection_run_id: str
    projection_mode: str


def build_production_context(gameweeks: tuple[int, ...] | None = None,
                             n_sims: int | None = None) -> ProductionContext:
    """Load silver table (must exist) and build fallback projections + cube."""
    settings = load_settings()
    table = load_player_table()
    pool = player_pool_from_table(table)

    gws = gameweeks or tuple(range(1, settings["valuation"]["horizon_gws"] + 1))
    proj = build_fallback_projections(table, gws)
    run = persist_projection_run(proj, "FALLBACK_RANKING", gws)
    ref = build_scenario_cube(
        proj, run.projection_run_id,
        n_sims=n_sims or settings["scenario"]["n_sims"],
        rng_seed=settings["scenario"]["rng_seed"],
        calibrated=False,
    )
    cube = ScenarioCube(ref)

    from fplq.optimize.opponent_model import demand_prior
    draft_rank = {}
    if "draft_rank" in table.columns:
        for r in table.itertuples():
            v = getattr(r, "draft_rank", None)
            draft_rank[int(r.player_code)] = float(v) if pd.notna(v) else None
    else:
        draft_rank = {c: None for c in pool}
    demand = demand_prior(list(pool), draft_rank,
                          {c: cube.mean_points(c) for c in pool})
    return ProductionContext(
        pool=pool, player_table=table, demand_rank=demand, cube=cube,
        projection_run_id=run.projection_run_id,
        projection_mode="FALLBACK_RANKING",
    )
