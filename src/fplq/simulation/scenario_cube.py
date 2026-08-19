"""ScenarioCube: joint player-score scenarios behind a stable interface.

Logical arrays (BLUEPRINT 31):
    points[gw_index, sim_index, player_index]
    minutes[gw_index, sim_index, player_index]
    appeared[gw_index, sim_index, player_index]

V0 implementation samples from projection means + residual sigma (an
intentional temporary simulator). The public interface — ScenarioCubeRef +
ScenarioCube — must not change when the full component simulator replaces it.

Arrays are stored on disk (npy) outside any graph state. Seeds are stable so
same inputs => same cube. `calibrated=False` cubes are fallback quality and
must never be presented as calibrated xPts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fplq.config import ARTIFACTS_DIR
from fplq.domain.contracts import ScenarioCubeRef


def stable_seed(*parts: object) -> int:
    blob = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(blob.encode()).hexdigest()[:8], 16)


def build_scenario_cube(
    projections: pd.DataFrame,     # player_code, gameweek, proj_mean, p_play, resid_sigma, expected_minutes
    projection_run_id: str,
    n_sims: int = 500,
    rng_seed: int | None = None,
    calibrated: bool = False,
    out_dir: Path | None = None,
) -> ScenarioCubeRef:
    gameweeks = tuple(sorted(projections["gameweek"].unique().tolist()))
    players = sorted(projections["player_code"].unique().tolist())
    p_index = {c: i for i, c in enumerate(players)}
    G, S, P = len(gameweeks), n_sims, len(players)

    # content digest: the run identity must change whenever the INPUTS change
    # (BLUEPRINT 30/32); id collisions across different data are forbidden
    content = projections.sort_values(["gameweek", "player_code"])[
        ["player_code", "gameweek", "proj_mean", "p_play",
         "expected_minutes", "resid_sigma"]
    ].to_numpy(dtype=np.float64)
    digest = hashlib.sha256(content.tobytes()).hexdigest()[:10]

    seed = rng_seed if rng_seed is not None else stable_seed(
        projection_run_id, digest, n_sims, G, P)
    rng = np.random.default_rng(seed)

    points = np.zeros((G, S, P), dtype=np.float32)
    minutes = np.zeros((G, S, P), dtype=np.float32)
    appeared = np.zeros((G, S, P), dtype=bool)

    for gi, gw in enumerate(gameweeks):
        sub = projections[projections["gameweek"] == gw]
        idx = np.array([p_index[c] for c in sub["player_code"]], dtype=int)
        mean = sub["proj_mean"].to_numpy(dtype=np.float64)
        sigma = sub["resid_sigma"].to_numpy(dtype=np.float64)
        p_play = np.clip(sub["p_play"].to_numpy(dtype=np.float64), 0.0, 1.0)
        exp_min = sub["expected_minutes"].to_numpy(dtype=np.float64)

        # expected_minutes > 90*p_play is infeasible under Bernoulli(p_play)
        # appearance with <=90 minutes; expected minutes is the more reliable
        # statistic, so lift the effective appearance probability to keep both
        # unconditional means exact.
        p_eff = np.clip(np.maximum(p_play, exp_min / 90.0), 0.0, 1.0)

        played = rng.random((S, len(idx))) < p_eff[None, :]
        # conditional mean given appearance keeps the unconditional mean correct
        cond_mean = np.divide(mean, np.maximum(p_eff, 1e-9),
                              out=np.zeros_like(mean), where=p_eff > 1e-9)
        draw = cond_mean[None, :] + sigma[None, :] * rng.standard_normal((S, len(idx)))
        draw = np.round(np.clip(draw, -4.0, None))
        points[gi][:, idx] = np.where(played, draw, 0.0).astype(np.float32)
        cond_min = np.divide(exp_min, np.maximum(p_eff, 1e-9),
                             out=np.zeros_like(exp_min), where=p_eff > 1e-9)
        minutes[gi][:, idx] = np.where(played, np.clip(cond_min, 0, 90), 0.0)
        appeared[gi][:, idx] = played

    run_id = f"cube-{projection_run_id}-{digest}-n{n_sims}-s{seed}"
    base = Path(out_dir) if out_dir else ARTIFACTS_DIR / "simulations"
    d = base / run_id
    manifest_path = d / "manifest.json"
    if manifest_path.exists():
        # content-addressed: an existing manifest is the SAME cube — reuse it
        # instead of overwriting a published artifact (append-only store)
        man = json.loads(manifest_path.read_text())
        man["gameweeks"] = tuple(man["gameweeks"])
        return ScenarioCubeRef(**man)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "points.npy", points)
    np.save(d / "minutes.npy", minutes)
    np.save(d / "appearance.npy", appeared)
    pd.DataFrame({"player_code": players,
                  "player_index": range(P)}).to_parquet(d / "player_index.parquet")
    ref = ScenarioCubeRef(
        scenario_run_id=run_id,
        projection_run_id=projection_run_id,
        player_index_path=str(d / "player_index.parquet"),
        points_array_path=str(d / "points.npy"),
        minutes_array_path=str(d / "minutes.npy"),
        appearance_array_path=str(d / "appearance.npy"),
        n_sims=n_sims, gameweeks=gameweeks, rng_seed=seed,
        calibrated=calibrated,
    )
    (d / "manifest.json").write_text(json.dumps({
        **ref.__dict__, "gameweeks": list(gameweeks)}, indent=2, default=str))
    return ref


class ScenarioCube:
    """Loaded, memory-mapped view of a scenario cube."""

    def __init__(self, ref: ScenarioCubeRef):
        self.ref = ref
        self.points = np.load(ref.points_array_path, mmap_mode="r")
        self.minutes = np.load(ref.minutes_array_path, mmap_mode="r")
        self.appeared = np.load(ref.appearance_array_path, mmap_mode="r")
        pidx = pd.read_parquet(ref.player_index_path)
        self.player_index: dict[int, int] = dict(
            zip(pidx["player_code"].astype(int), pidx["player_index"].astype(int)))
        self.gameweeks = tuple(ref.gameweeks)

    @classmethod
    def load(cls, run_dir: str | Path) -> "ScenarioCube":
        man = json.loads((Path(run_dir) / "manifest.json").read_text())
        man["gameweeks"] = tuple(man["gameweeks"])
        return cls(ScenarioCubeRef(**man))

    def indices_for(self, player_codes) -> np.ndarray:
        return np.array([self.player_index[c] for c in player_codes
                         if c in self.player_index], dtype=int)

    def mean_points(self, player_code: int, n_gws: int | None = None) -> float:
        if player_code not in self.player_index:
            return 0.0
        i = self.player_index[player_code]
        g = len(self.gameweeks) if n_gws is None else min(n_gws, len(self.gameweeks))
        return float(self.points[:g, :, i].mean(axis=1).sum())
