import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fplq.domain.contracts import LeagueEvent, PlayerRef  # noqa: E402

# Synthetic player pool for tests only. Never used in production paths.
POSITIONS_PER_TEAM = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}


@pytest.fixture
def player_pool() -> dict[int, PlayerRef]:
    """120 synthetic players: 8 teams x (2 GK, 5 DEF, 5 MID, 3 FWD)."""
    pool: dict[int, PlayerRef] = {}
    code = 1000
    for t in range(8):
        team = f"T{t+1}"
        for pos, n in POSITIONS_PER_TEAM.items():
            for i in range(n):
                pool[code] = PlayerRef(
                    player_code=code,
                    web_name=f"{team}_{pos}{i+1}",
                    position=pos,  # type: ignore[arg-type]
                    team=team,
                )
                code += 1
    return pool


def make_init_event(our_id: str = "m1") -> LeagueEvent:
    return LeagueEvent(
        event_id="ev-init",
        event_type="LEAGUE_INITIALIZED",
        created_at_utc=datetime(2026, 8, 1, tzinfo=timezone.utc),
        payload={
            "league_id": "L1",
            "mode": "CLASSIC",
            "our_manager_id": our_id,
            "managers": [
                {"manager_id": f"m{i}", "display_name": f"Manager {i}", "draft_seat": i}
                for i in range(1, 7)
            ],
        },
    )


def pick_event(n: int, manager_id: str, player_code: int) -> LeagueEvent:
    return LeagueEvent(
        event_id=f"ev-pick-{n}",
        event_type="DRAFT_PICKED",
        created_at_utc=datetime(2026, 8, 1, tzinfo=timezone.utc),
        payload={"manager_id": manager_id, "player_code": player_code},
    )
