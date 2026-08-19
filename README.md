# FPL Draft Quant Engine

Stateful quantitative decision engine for a six-manager FPL Draft league
(2026/27). See `docs/BLUEPRINT.md` for the full specification and
`AGENTS.md` for engineering rules.

## Quick start

```bash
make setup                 # venv + editable install
make test                  # full test suite
.venv/bin/python -m fplq.cli.main ingest current    # real official data (required)
```

### Live draft (Streamlit)

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

Set manager names + your seat, initialize, then record every real pick as it
happens. Each pick appends an event, replays the deterministic reducer, bumps
`state_version`, invalidates the previous recommendation, and recomputes when
it's your turn.

### Live draft (CLI)

```bash
fplq league init --managers "A,B,C,D,E,F" --our-seat 3
fplq league draft-pick Haaland      # record any manager's actual pick
fplq recommend draft                # rollout-based recommendation on our turn
fplq league undo                    # revert a mis-entry
fplq recommend lineup / fa
```

## Projection modes — read this

- **FALLBACK_RANKING** (current): built ONLY from real official data
  (points-per-game, minutes, status, official draft rank). It is an
  explicitly *uncalibrated* value prior — never presented as calibrated xPts.
- **CALIBRATED**: requires training minutes/xPts models on real historical
  point-in-time data (`fplq ingest history` + `fplq models train`). Training
  fails explicitly if real data or the CatBoost backend is unavailable;
  nothing is fabricated.

## Architecture

Event-sourced league state → deterministic reducer → `DraftState` →
opponent Plackett–Luce/Gumbel model → rollout lookahead with common random
numbers → shared `roster_value()` over a `ScenarioCube` (points/minutes/
appearance arrays stored outside any graph state). LLMs (LangGraph plane,
future wave) may only orchestrate and explain — never invent numbers.
