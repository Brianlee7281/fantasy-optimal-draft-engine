"""Minutes model subsystem: four-part mixture (BLUEPRINT 15).

M1  P(start)              — CatBoostClassifier
M2  minutes | start       — CatBoostRegressor (clipped to [45, 90])
M3  P(appear | bench)     — CatBoostClassifier
M4  minutes | sub         — CatBoostRegressor (clipped to [1, 45])

Training REQUIRES real historical point-in-time feature data. If it is not
available (or CatBoost is not installed for this Python version) training
fails explicitly. Nothing here fabricates projections.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fplq.config import ARTIFACTS_DIR


class TrainingDataUnavailable(RuntimeError):
    """Raised when real historical training data cannot be found."""


class TrainerUnavailable(RuntimeError):
    """Raised when the ML backend (CatBoost) is not installed."""


REQUIRED_COLUMNS = {
    "player_code", "fixture_id", "gameweek", "decision_cutoff",
    "started", "minutes", "appeared",
}


@dataclass(frozen=True)
class MinutesModelBundle:
    bundle_dir: Path
    model_bundle_id: str


def _require_catboost():
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor  # noqa: F401
        return True
    except ImportError as exc:
        raise TrainerUnavailable(
            "CatBoost is not installed in this environment (no wheel for this "
            "Python). Install the [ml] extra on a supported Python to train. "
            "Projections remain in explicit FALLBACK_RANKING mode until then."
        ) from exc


def load_training_frame(features_dir: Path | None = None) -> pd.DataFrame:
    d = features_dir or (ARTIFACTS_DIR.parent / "data" / "features")
    candidates = list(Path(d).glob("minutes_training*.parquet"))
    if not candidates:
        raise TrainingDataUnavailable(
            f"no minutes training data found in {d}. Run `fplq ingest history` "
            "and `fplq features build` against real historical sources first. "
            "The engine will NOT fabricate training data."
        )
    df = pd.read_parquet(sorted(candidates)[-1])
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise TrainingDataUnavailable(f"training frame missing columns: {missing}")
    return df


def train_minutes_models(features_dir: Path | None = None,
                         out_dir: Path | None = None) -> MinutesModelBundle:
    """Train M1-M4 on real PIT features. Fails explicitly without data/backend."""
    df = load_training_frame(features_dir)     # raises if absent
    _require_catboost()                        # raises if backend absent
    from catboost import CatBoostClassifier, CatBoostRegressor

    feature_cols = [c for c in df.columns if c not in REQUIRED_COLUMNS]
    X = df[feature_cols]
    out = Path(out_dir) if out_dir else ARTIFACTS_DIR / "models" / "minutes"
    out.mkdir(parents=True, exist_ok=True)

    m1 = CatBoostClassifier(iterations=500, verbose=False)
    m1.fit(X, df["started"])
    m1.save_model(str(out / "start.cbm"))

    starters = df[df["started"] == 1]
    m2 = CatBoostRegressor(iterations=500, verbose=False)
    m2.fit(starters[feature_cols], starters["minutes"].clip(45, 90))
    m2.save_model(str(out / "starter_minutes.cbm"))

    bench = df[df["started"] == 0]
    m3 = CatBoostClassifier(iterations=300, verbose=False)
    m3.fit(bench[feature_cols], bench["appeared"])
    m3.save_model(str(out / "sub_appearance.cbm"))

    subs = bench[bench["appeared"] == 1]
    m4 = CatBoostRegressor(iterations=300, verbose=False)
    m4.fit(subs[feature_cols], subs["minutes"].clip(1, 45))
    m4.save_model(str(out / "sub_minutes.cbm"))

    bundle_id = f"minutes-{pd.Timestamp.utcnow():%Y%m%dT%H%M%S}"
    (out / "manifest.json").write_text(json.dumps({
        "model_bundle_id": bundle_id,
        "feature_columns": feature_cols,
        "n_rows": len(df),
    }, indent=2))
    return MinutesModelBundle(out, bundle_id)


def expected_minutes(p_start: float, starter_minutes: float,
                     p_sub: float, sub_minutes: float) -> float:
    """Mixture expectation (BLUEPRINT 15.5)."""
    return p_start * starter_minutes + (1.0 - p_start) * p_sub * sub_minutes
