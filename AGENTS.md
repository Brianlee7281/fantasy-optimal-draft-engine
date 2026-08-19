# FPL Draft Quant Engine — Engineering Constitution

## Mission

Build a production-quality 2026/27 six-manager FPL Draft quantitative
decision engine from docs/BLUEPRINT.md.

The engine must support:

- live snake draft
- dynamic available-player pool
- opponent draft simulation
- lineup optimization
- free agency
- waivers
- trades
- redrafts
- point-in-time projections
- Monte Carlo scenario simulation

The same quantitative core must power every decision.

---

## Most Important Rule

LLMs must NEVER invent or calculate fantasy values.

LLMs may:
- route workflows
- explain deterministic results
- diagnose failures
- structure unstructured role/news information

All numerical recommendations must come from deterministic Python
models, simulations, and optimizers.

---

## Architectural invariants

1. canonical player identity is `player_code`.
2. Never use player names as join keys.
3. Raw snapshots are append-only.
4. Every feature must satisfy:

       available_at < decision_cutoff

5. All historical training must be point-in-time correct.
6. Draft, lineup, FA, waiver and trade must use the same `RosterValue`.
7. All decision engines must consume the same versioned `ScenarioCube`.
8. League state must be event-sourced.
9. No player may be owned by more than one manager.
10. Complete roster:
       GK=2 DEF=5 MID=5 FWD=3
11. Six-manager league owns at most 90 players.
12. Recommendation output must include:
       state_version
       projection_run_id
       scenario_run_id
       model_bundle_id
       config_hash
13. No model is promoted solely because training metrics improve.
14. Model selection must use walk-forward OOS evaluation.
15. Production scoring must be deterministic and separately tested.
16. Never silently substitute fabricated/mock football data for live data.

---

## Development policy

Implement working vertical slices.

Do not create hundreds of empty files containing TODOs.

A module is complete only if:
- implementation exists
- unit tests exist
- integration tests exist where applicable
- tests pass
- interfaces are typed
- invariants are validated

Use Pydantic/dataclasses for public contracts.

Use:
- Python
- DuckDB
- Parquet
- Polars/PyArrow
- NumPy
- CatBoost
- LightGBM
- scikit-learn
- scipy
- LangGraph
- LangChain
- FastAPI
- Streamlit
- pytest
- Hypothesis

Prefer pure deterministic functions for quantitative logic.

---

## Required implementation order

WAVE 0
Architecture, contracts, configuration, scoring, league state.

WAVE 1
Current data ingestion and immutable snapshot store.

WAVE 2
Point-in-time historical warehouse and features.

WAVE 3
Runnable projection V0:
- minutes model
- direct xPts model
- calibrated residual scenario generator

WAVE 4
RosterValue and live Draft optimizer.

WAVE 5
Live Draft Streamlit application.

At this point there MUST be an end-to-end usable Draft assistant.

WAVE 6
Full component model:
- team goals
- scorer allocation
- assists
- clean sheets
- defensive contribution
- goalkeeper
- BPS
- exact scoring

WAVE 7
Full coherent ScenarioCube.

WAVE 8
Lineup, FA, waiver, trade, redraft engines.

WAVE 9
LangGraph control plane and specialist LangChain agents.

WAVE 10
Walk-forward backtests and adversarial validation.

---

## Testing requirements

At minimum test:

- scoring boundaries
- 59 vs 60 minutes
- clean-sheet substitution timing
- DC thresholds
- GK saves
- snake pick numbering
- position constraints
- duplicate league events
- ownership uniqueness
- event reducer determinism
- PIT leakage
- future injury news exclusion
- simulation seed reproducibility
- exactly 11 starters
- scorer/team-goal consistency
- assister != scorer
- active-player event assignment
- stale recommendation rejection
- optimizer legality
- autosub legality

Use property-based tests where appropriate.

---

## Codex behavior

For large independent tasks, delegate analysis/tests to subagents.

Avoid multiple agents simultaneously modifying the same files.

The main agent owns integration.

Before every major wave:
1. inspect existing implementation
2. state the acceptance criteria internally
3. implement
4. run tests
5. fix failures
6. commit only conceptually complete code

Do not stop after merely proposing code.

Continue implementing until the requested wave is actually runnable,
unless blocked by credentials, inaccessible external data, or an
unresolvable external dependency.

If blocked:
- preserve completed work
- clearly identify the exact blocker
- implement everything that does not depend on it
- never fabricate the missing result.