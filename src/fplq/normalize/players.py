"""Normalize official bootstrap snapshots into the canonical player table.

Canonical identity is `player_code` (FPL `code` field, stable across seasons).
Season-local ids (fpl element id, draft element id) are carried separately.
Names are display-only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fplq.config import DATA_DIR
from fplq.domain.contracts import PlayerRef

ELEMENT_TYPE_TO_POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def normalize_fpl_bootstrap(payload: dict) -> pd.DataFrame:
    teams = {t["id"]: t["short_name"] for t in payload["teams"]}
    rows = []
    for e in payload["elements"]:
        pos = ELEMENT_TYPE_TO_POS.get(e["element_type"])
        if pos is None:
            continue
        rows.append({
            "player_code": int(e["code"]),
            "fpl_element_id": int(e["id"]),
            "web_name": e["web_name"],
            "position": pos,
            "team": teams.get(e["team"], str(e["team"])),
            "team_id": e["team"],
            "status": e.get("status", "a"),
            "chance_of_playing": e.get("chance_of_playing_next_round"),
            "total_points": e.get("total_points", 0),
            "points_per_game": float(e.get("points_per_game") or 0.0),
            "minutes": e.get("minutes", 0),
            "goals_scored": e.get("goals_scored", 0),
            "assists": e.get("assists", 0),
            "clean_sheets": e.get("clean_sheets", 0),
            "selected_by_percent": float(e.get("selected_by_percent") or 0.0),
            "now_cost": e.get("now_cost"),
        })
    df = pd.DataFrame(rows)
    if df["player_code"].duplicated().any():
        raise ValueError("player_code not unique in bootstrap snapshot")
    return df


def normalize_draft_bootstrap(payload: dict) -> pd.DataFrame:
    """Extract draft_rank keyed by canonical player_code."""
    rows = []
    for e in payload["elements"]:
        rows.append({
            "player_code": int(e["code"]),
            "draft_element_id": int(e["id"]),
            "draft_rank": e.get("draft_rank"),
        })
    return pd.DataFrame(rows)


def merge_player_table(fpl_df: pd.DataFrame,
                       draft_df: pd.DataFrame | None) -> pd.DataFrame:
    """Join on canonical player_code ONLY (never names)."""
    if draft_df is not None and not draft_df.empty:
        return fpl_df.merge(
            draft_df[["player_code", "draft_element_id", "draft_rank"]],
            on="player_code", how="left")
    out = fpl_df.copy()
    out["draft_element_id"] = None
    out["draft_rank"] = None
    return out


def save_player_table(df: pd.DataFrame, lineage: dict,
                      silver_dir: Path | None = None) -> Path:
    d = Path(silver_dir) if silver_dir else DATA_DIR / "silver"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "players.parquet"
    try:
        df.to_parquet(path, index=False)
    except (ImportError, ValueError):
        path = d / "players.json"
        df.to_json(path, orient="records")
    (d / "players.lineage.json").write_text(json.dumps(lineage, indent=2, default=str))
    return path


def load_player_table(silver_dir: Path | None = None) -> pd.DataFrame:
    d = Path(silver_dir) if silver_dir else DATA_DIR / "silver"
    pq, js = d / "players.parquet", d / "players.json"
    if pq.exists():
        return pd.read_parquet(pq)
    if js.exists():
        return pd.read_json(js)
    raise FileNotFoundError(
        "no silver player table; run `fplq ingest current` first")


def player_pool_from_table(df: pd.DataFrame) -> dict[int, PlayerRef]:
    pool = {}
    for r in df.itertuples():
        pool[int(r.player_code)] = PlayerRef(
            player_code=int(r.player_code),
            web_name=str(r.web_name),
            position=str(r.position),  # type: ignore[arg-type]
            team=str(r.team),
            fpl_element_id=int(r.fpl_element_id),
            draft_element_id=int(r.draft_element_id) if pd.notna(getattr(r, "draft_element_id", None)) else None,
        )
    return pool
