"""Player gameweek projections.

Two explicit modes — the mode is always carried in the output and downstream
artifacts. FALLBACK_RANKING is never labelled as calibrated xPts.

CALIBRATED        trained minutes models + direct xPts model + OOF residuals.
                  Requires real historical training artifacts.
FALLBACK_RANKING  built ONLY from real official current-season data
                  (points_per_game, minutes, status, draft_rank). It is a
                  demand/quality prior, not a calibrated points forecast.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from fplq.config import ARTIFACTS_DIR
from fplq.models.minutes import TrainingDataUnavailable

STATUS_PLAY_FACTOR = {"a": 1.0, "d": 0.6, "i": 0.0, "s": 0.0, "u": 0.0, "n": 0.4}


@dataclass(frozen=True)
class ProjectionRun:
    projection_run_id: str
    mode: str                  # "CALIBRATED" | "FALLBACK_RANKING"
    created_at_utc: str
    gameweeks: tuple[int, ...]
    frame_path: str
    model_bundle_id: str


def build_fallback_projections(player_table: pd.DataFrame,
                               gameweeks: tuple[int, ...]) -> pd.DataFrame:
    """Uncalibrated per-GW value prior from real official data only.

    proj_mean is a RANKING SCORE (per-GW scale), not calibrated xPts.
    """
    df = player_table.copy()

    ppg = df["points_per_game"].fillna(0.0).astype(float)
    total = df["total_points"].fillna(0).astype(float)
    minutes = df["minutes"].fillna(0).astype(float)

    # blend per-game rate with season volume (both real, both official)
    appearances = np.maximum(minutes / 90.0, 1.0)
    volume_rate = total / appearances
    base = np.where(ppg > 0, 0.7 * ppg + 0.3 * volume_rate, volume_rate)

    # if no scoring history at all, use draft_rank as a monotone prior
    if "draft_rank" in df.columns and df["draft_rank"].notna().any():
        dr = df["draft_rank"].astype(float)
        rank_score = np.where(dr.notna(), 6.0 * np.exp(-dr.fillna(9999) / 120.0), 0.0)
        base = np.where(base > 0, base, rank_score)

    status_factor = df["status"].map(STATUS_PLAY_FACTOR).fillna(0.5).astype(float)
    cop = df["chance_of_playing"].astype(float) / 100.0
    p_play = np.where(cop.notna(), np.minimum(status_factor, cop.fillna(1.0)),
                      status_factor)

    rows = []
    for gw in gameweeks:
        g = pd.DataFrame({
            "player_code": df["player_code"].astype(int),
            "gameweek": gw,
            "proj_mean": base * p_play,
            "p_play": p_play,
            "expected_minutes": np.minimum(90.0 * p_play, 90.0),
            # heuristic spread — explicitly uncalibrated
            "resid_sigma": np.maximum(2.0, 0.9 * np.sqrt(np.maximum(base, 0.5))),
        })
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    out["mode"] = "FALLBACK_RANKING"
    return out


def build_calibrated_projections(*args, **kwargs) -> pd.DataFrame:
    raise TrainingDataUnavailable(
        "calibrated projections require trained model artifacts "
        "(artifacts/models/minutes, artifacts/models/direct_xp) built from "
        "real historical data via `fplq ingest history` + `fplq models train`. "
        "None found — refusing to fabricate xPts."
    )


def persist_projection_run(frame: pd.DataFrame, mode: str,
                           gameweeks: tuple[int, ...],
                           out_dir: Path | None = None,
                           model_bundle_id: str = "none") -> ProjectionRun:
    """Content-addressed persistence: identical inputs reuse the existing run
    instead of writing a new artifact on every call (stable lineage ids, no
    unbounded disk growth from repeated context builds)."""
    import hashlib

    import numpy as np

    d = Path(out_dir) if out_dir else ARTIFACTS_DIR.parent / "data" / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    num_cols = [c for c in ("player_code", "gameweek", "proj_mean", "p_play",
                            "expected_minutes", "resid_sigma") if c in frame.columns]
    content = frame.sort_values(["gameweek", "player_code"])[num_cols].to_numpy(
        dtype=np.float64)
    digest = hashlib.sha256(
        content.tobytes() + f"|{mode}|{sorted(gameweeks)}|{model_bundle_id}".encode()
    ).hexdigest()[:12]
    run_id = f"proj-{digest}"
    manifest_path = d / f"{run_id}.manifest.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        man["gameweeks"] = tuple(man["gameweeks"])
        return ProjectionRun(**man)
    path = d / f"{run_id}.parquet"
    frame.to_parquet(path, index=False)
    run = ProjectionRun(
        projection_run_id=run_id, mode=mode,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        gameweeks=gameweeks, frame_path=str(path),
        model_bundle_id=model_bundle_id,
    )
    manifest_path.write_text(json.dumps(
        {**run.__dict__, "gameweeks": list(gameweeks)}, indent=2, default=str))
    return run
