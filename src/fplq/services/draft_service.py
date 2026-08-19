"""Live draft service: event journal + state reduction + recommendation loop.

This is the production live path:
  observe pick -> append event -> replay reducer -> new state_version
  -> previous recommendation stale -> recompute when it's our turn.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from fplq.config import DATA_DIR, config_hash, load_settings
from fplq.domain.contracts import DraftState, LeagueEvent, PlayerRef, Recommendation
from fplq.optimize.draft_optimizer import recommend_draft_pick
from fplq.simulation.scenario_cube import ScenarioCube
from fplq.state.draft import is_our_turn
from fplq.state.reducer import StateError, reduce_events
from fplq.state.validator import validate_league_state


class DraftService:
    def __init__(
        self,
        player_pool: Mapping[int, PlayerRef],
        cube: ScenarioCube,
        demand_rank: Mapping[int, float],
        settings: dict | None = None,
        journal_path: Path | None = None,
        projection_run_id: str = "",
        projection_mode: str = "FALLBACK_RANKING",
    ):
        self.pool = dict(player_pool)
        self.cube = cube
        self.demand_rank = dict(demand_rank)
        self.settings = settings or load_settings()
        self.journal_path = journal_path
        self.projection_run_id = projection_run_id
        self.projection_mode = projection_mode
        self.events: list[LeagueEvent] = []
        self._state: DraftState | None = None
        self._recommendation: Recommendation | None = None

    # ---- event log -------------------------------------------------
    def _append(self, event: LeagueEvent) -> DraftState:
        candidate_events = self.events + [event]
        state = reduce_events(self.pool, candidate_events)  # raises StateError if illegal
        errors = validate_league_state(state.league_state, self.pool)
        if errors:
            raise StateError("; ".join(errors))
        self.events = candidate_events
        self._state = state
        self._recommendation = None  # any real state change invalidates it
        if self.journal_path:
            with open(self.journal_path, "a") as f:
                f.write(json.dumps({
                    "event_id": event.event_id,
                    "event_type": event.event_type,
                    "created_at_utc": event.created_at_utc.isoformat(),
                    "payload": dict(event.payload),
                    "source": event.source,
                }) + "\n")
        return state

    def init_league(self, league_id: str, managers: list[dict],
                    our_manager_id: str, mode: str = "CLASSIC") -> DraftState:
        ev = LeagueEvent(
            event_id=f"init-{uuid.uuid4().hex[:8]}",
            event_type="LEAGUE_INITIALIZED",
            created_at_utc=datetime.now(timezone.utc),
            payload={"league_id": league_id, "mode": mode,
                     "our_manager_id": our_manager_id, "managers": managers},
        )
        return self._append(ev)

    def set_draft_order(self, ordered_manager_ids: list[str],
                        our_manager_id: str | None = None) -> DraftState:
        """Assign the (randomly revealed) draft order. Seat i = position i in
        the list. Infers our seat and all snake pick numbers. No restart or
        league recreation needed — this is just another event."""
        ev = LeagueEvent(
            event_id=f"order-{uuid.uuid4().hex[:8]}",
            event_type="DRAFT_ORDER_SET",
            created_at_utc=datetime.now(timezone.utc),
            payload={"ordered_manager_ids": list(ordered_manager_ids),
                     **({"our_manager_id": our_manager_id}
                        if our_manager_id else {})},
        )
        return self._append(ev)

    def record_current_pick(self, player_code: int,
                            source: str = "manual") -> DraftState:
        """Record a pick for whoever the snake order puts on the clock —
        the user only chooses the PLAYER."""
        ds = self.state
        if ds.status == "WAITING_FOR_ORDER":
            raise StateError("draft order not set; set it before recording picks")
        if ds.draft_completed:
            raise StateError("draft already complete")
        return self.record_pick(ds.current_manager_id, player_code, source)

    def fast_rankings(self, top_n: int = 15) -> list[dict]:
        """Instant candidate preview for our turn (no rollouts)."""
        from fplq.optimize.draft_optimizer import fast_candidate_rankings
        return fast_candidate_rankings(self.state, self.pool, self.cube,
                                       self.demand_rank, self.settings, top_n)

    def record_pick(self, manager_id: str, player_code: int,
                    source: str = "manual") -> DraftState:
        ev = LeagueEvent(
            event_id=f"pick-{uuid.uuid4().hex[:8]}",
            event_type="DRAFT_PICKED",
            created_at_utc=datetime.now(timezone.utc),
            payload={"manager_id": manager_id, "player_code": int(player_code)},
            source=source,
        )
        return self._append(ev)

    def undo_last_pick(self) -> DraftState:
        ev = LeagueEvent(
            event_id=f"revert-{uuid.uuid4().hex[:8]}",
            event_type="DRAFT_PICK_REVERTED",
            created_at_utc=datetime.now(timezone.utc),
            payload={},
        )
        return self._append(ev)

    def load_journal(self, path: Path) -> DraftState:
        events = []
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            events.append(LeagueEvent(
                event_id=d["event_id"], event_type=d["event_type"],
                created_at_utc=datetime.fromisoformat(d["created_at_utc"]),
                payload=d["payload"], source=d.get("source", "manual")))
        self.events = []
        state = None
        for ev in events:
            state = self._append_replay(ev)
        if state is None:
            raise StateError("journal empty")
        return state

    def _append_replay(self, event: LeagueEvent) -> DraftState:
        # replay applies the SAME invariants as the live path, minus the
        # journal write (the events are already on disk)
        self.events.append(event)
        state = reduce_events(self.pool, self.events)
        errors = validate_league_state(state.league_state, self.pool)
        if errors:
            raise StateError("; ".join(errors))
        self._state = state
        self._recommendation = None
        return self._state

    # ---- queries ---------------------------------------------------
    @property
    def state(self) -> DraftState:
        if self._state is None:
            raise StateError("league not initialized")
        return self._state

    def is_our_turn(self) -> bool:
        return is_our_turn(self.state)

    def current_recommendation(self) -> Recommendation | None:
        """Return the cached rec only if still fresh for the current state."""
        rec = self._recommendation
        if rec and not rec.is_stale(self.state.league_state.state_version):
            return rec
        return None

    def recommend(self) -> Recommendation:
        rec = self.current_recommendation()
        if rec is not None:
            return rec
        rec = recommend_draft_pick(
            self.state, self.pool, self.cube, self.demand_rank, self.settings,
            projection_run_id=self.projection_run_id,
            model_bundle_id=self.projection_mode,
            config_hash=config_hash(self.settings),
        )
        self._recommendation = rec
        return rec
