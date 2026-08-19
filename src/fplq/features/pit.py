"""Point-in-time feature factory.

Target row = (player_code, fixture_id, gameweek, decision_type, decision_cutoff).
Hard rule enforced here: every contributing source row must satisfy
    available_at_utc < decision_cutoff
and every historical match must satisfy
    kickoff_time < target fixture kickoff_time.

Three history semantics (BLUEPRINT 12.5) are kept explicit:
- appearance histories  (player rate features; rows where minutes > 0)
- squad-fixture histories (availability/minutes features; includes 0-minute rows)
- team histories          (team form)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

ROLLING_WINDOWS = (1, 3, 5, 10)
EWM_HALF_LIVES = (3, 6, 12)


class LeakageError(ValueError):
    """A feature source violated the point-in-time availability rule."""


@dataclass(frozen=True)
class TargetRow:
    player_code: int
    fixture_id: int
    gameweek: int
    decision_type: str
    decision_cutoff: datetime


def _utc_ts(dt: datetime) -> pd.Timestamp:
    """Deterministic cutoff normalization: naive datetimes are read as UTC."""
    ts = pd.Timestamp(dt)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _provable_utc(col: pd.Series) -> pd.Series:
    """Parse timestamps keeping only tz-aware values; naive/unparseable/null
    become NaT (an unprovable availability can never pass a PIT check)."""

    def conv(v: object) -> pd.Timestamp:
        try:
            ts = pd.Timestamp(v)
        except (ValueError, TypeError):
            return pd.NaT
        if pd.isna(ts) or ts.tzinfo is None:
            return pd.NaT
        return ts.tz_convert("UTC")

    # re-coerce so an all-NaT result carries an aware dtype (comparisons with
    # an aware cutoff must never TypeError)
    return pd.to_datetime(col.map(conv), utc=True)


def filter_point_in_time(history: pd.DataFrame, cutoff: datetime,
                         target_kickoff: datetime | None = None) -> pd.DataFrame:
    """Keep only rows PROVABLY usable at `cutoff`.

    history requires an `available_at_utc` column. Rows with naive or null
    availability are excluded (unprovable). When `target_kickoff` is given
    the frame MUST carry `kickoff_time`; otherwise the kickoff rule cannot be
    proven and we refuse to certify the history.
    """
    if "available_at_utc" not in history.columns:
        raise LeakageError("history frame lacks available_at_utc; cannot prove PIT safety")
    avail = _provable_utc(history["available_at_utc"])
    mask = avail < _utc_ts(cutoff)
    if target_kickoff is not None:
        if "kickoff_time" not in history.columns:
            if len(history):
                raise LeakageError(
                    "target_kickoff filtering requested but history lacks "
                    "kickoff_time; cannot prove match-history safety")
            return history  # empty frame is trivially safe
        ko = _provable_utc(history["kickoff_time"])
        mask &= ko < _utc_ts(target_kickoff)
    return history.loc[mask.fillna(False)]


def assert_point_in_time(history: pd.DataFrame, cutoff: datetime) -> None:
    """Hard guard used at feature-build boundaries."""
    if "available_at_utc" not in history.columns:
        raise LeakageError("history frame lacks available_at_utc; cannot prove PIT safety")
    avail = _provable_utc(history["available_at_utc"])
    unprovable = int(avail.isna().sum())
    if unprovable:
        raise LeakageError(
            f"{unprovable} source rows have naive/null available_at_utc "
            "(unprovable availability)")
    bad = int((avail >= _utc_ts(cutoff)).sum())
    if bad:
        raise LeakageError(f"{bad} source rows have available_at >= decision_cutoff")


def ewm_alpha(half_life: float) -> float:
    return 1.0 - 0.5 ** (1.0 / half_life)


def rolling_features(values: list[float], prefix: str) -> dict[str, float | None]:
    """last_1 / mean_3 / mean_5 / mean_10 / season_mean / ewm_hl_{3,6,12}.

    `values` must be ordered oldest -> newest and already PIT-filtered.
    """
    out: dict[str, float | None] = {}
    n = len(values)
    out[f"{prefix}_last_1"] = values[-1] if n else None
    for w in (3, 5, 10):
        out[f"{prefix}_mean_{w}"] = (sum(values[-w:]) / min(n, w)) if n else None
    out[f"{prefix}_season_mean"] = (sum(values) / n) if n else None
    for hl in EWM_HALF_LIVES:
        if not n:
            out[f"{prefix}_ewm_hl_{hl}"] = None
            continue
        a = ewm_alpha(hl)
        num = den = 0.0
        for i, v in enumerate(values):  # oldest first
            w = (1 - a) ** (n - 1 - i)
            num += w * v
            den += w
        out[f"{prefix}_ewm_hl_{hl}"] = num / den
    return out


def bayesian_shrunk_rate(observed_minutes: float, observed_rate: float,
                         prior_minutes: float, prior_rate: float) -> float:
    """BLUEPRINT 13 shrinkage. prior_minutes strength is [FIT] (OOS-selected)."""
    denom = observed_minutes + prior_minutes
    if denom <= 0:
        return prior_rate
    return (observed_minutes * observed_rate + prior_minutes * prior_rate) / denom


def build_player_features(
    target: TargetRow,
    appearance_history: pd.DataFrame,   # rows: player matches with minutes>0
    squad_history: pd.DataFrame,        # rows: all squad fixtures incl. DNP
    team_history: pd.DataFrame,         # rows: team fixtures
    target_kickoff: datetime | None = None,
    prior: dict | None = None,
) -> dict[str, float | None]:
    """Build one PIT-correct feature row for one target."""
    prior = prior or {"minutes": 900.0, "xg90": 0.10, "xa90": 0.08}
    cutoff = target.decision_cutoff

    app = filter_point_in_time(appearance_history, cutoff, target_kickoff)
    app = app.sort_values("kickoff_time") if "kickoff_time" in app.columns else app
    squad = filter_point_in_time(squad_history, cutoff, target_kickoff)
    squad = squad.sort_values("kickoff_time") if "kickoff_time" in squad.columns else squad
    team = filter_point_in_time(team_history, cutoff, target_kickoff)
    team = team.sort_values("kickoff_time") if "kickoff_time" in team.columns else team

    feats: dict[str, float | None] = {
        "player_code": target.player_code,
        "fixture_id": target.fixture_id,
        "gameweek": target.gameweek,
    }

    # appearance-based rates
    for col in ("xg", "xa", "shots", "points"):
        if col in app.columns and "minutes" in app.columns:
            per90 = [
                float(v) / max(float(m), 1.0) * 90.0
                for v, m in zip(app[col], app["minutes"])
            ]
            feats.update(rolling_features(per90, f"{col}90"))

    # shrinkage on headline rates
    total_min = float(app["minutes"].sum()) if "minutes" in app.columns and len(app) else 0.0
    for col, prior_rate in (("xg", prior["xg90"]), ("xa", prior["xa90"])):
        if col in app.columns and total_min > 0:
            raw = float(app[col].sum()) / total_min * 90.0
            feats[f"{col}90_shrunk"] = bayesian_shrunk_rate(
                total_min, raw, prior["minutes"], prior_rate)
        else:
            feats[f"{col}90_shrunk"] = prior_rate

    # squad-fixture availability features (0-minute rows meaningful)
    if len(squad) and "started" in squad.columns:
        starts = [float(s) for s in squad["started"]]
        feats.update(rolling_features(starts, "start_rate"))
        mins = [float(m) for m in squad["minutes"]]
        feats.update(rolling_features(mins, "minutes"))

    # team form
    if len(team) and "team_xg" in team.columns:
        feats.update(rolling_features([float(v) for v in team["team_xg"]], "team_xg"))
    if len(team) and "team_xga" in team.columns:
        feats.update(rolling_features([float(v) for v in team["team_xga"]], "team_xga"))

    # status must come from the latest pre-cutoff snapshot only
    if "status" in squad.columns and len(squad):
        feats["status_latest"] = squad.iloc[-1]["status"]

    return feats
