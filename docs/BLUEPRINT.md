# FPL Draft Quant Engine — Technical Blueprint

**Document:** `docs/BLUEPRINT.md`  
**Version:** 1.0  
**Target Season:** 2026/27  
**League Format:** 6-manager FPL Draft  
**Primary Goal:** Build a stateful, point-in-time-correct quantitative decision engine for live drafting and weekly roster management.

---

## 1. Executive Summary

This project is not a static player-ranking model.

It is a **stateful sequential decision engine** for a six-manager Fantasy Premier League Draft league. The system must repeatedly choose the best action available under the current league state, while accounting for:

- current player ownership,
- remaining free-agent inventory,
- roster constraints,
- future fixture value,
- opponent drafting behavior,
- probability that a player survives until the next pick,
- dynamic replacement level,
- lineup optimization,
- waiver behavior,
- free agency,
- trades,
- and scheduled redrafts.

The central system spine is:

```text
Point-in-Time Data
    ↓
Feature Factory
    ↓
Projection Distributions
    ↓
ScenarioCube
    ↓
Shared RosterValue
    ↓
Draft / Lineup / FA / Waiver / Trade / Redraft Optimizers
```

The system must be built so that the quantitative core is deterministic and reproducible.

LLMs may orchestrate workflows, explain results, diagnose failures, and structure unstructured football information, but **must never invent or directly calculate fantasy values, probabilities, player rankings, or draft recommendations**.

The authoritative numerical path is always:

```text
data → models → simulation → valuation → optimizer
```

---

# 2. Game Definition

## 2.1 League size

The target league has exactly six managers.

Each manager owns:

```text
2 GK
5 DEF
5 MID
3 FWD
```

for a total roster size of:

```text
15 players
```

Therefore a complete six-manager league owns:

```text
6 × 15 = 90 players
```

Position totals across the league are:

```text
GK  = 12
DEF = 30
MID = 30
FWD = 18
```

There is no budget.

A real Premier League player may be owned by at most one manager.

The engine must not enforce the standard-FPL three-players-per-club rule if Draft rules do not require it.

---

## 2.2 Snake draft

The draft is snake order.

For `N = 6` managers and seat `s ∈ {1,...,6}`:

### Odd round

```text
Pick(r, s) = 6(r - 1) + s
```

### Even round

```text
Pick(r, s) = 6r - s + 1
```

Example for seat 6:

```text
6, 7, 18, 19, 30, 31, ...
```

Example for seat 1:

```text
1, 12, 13, 24, 25, 36, ...
```

The optimizer must know:

- current overall pick,
- current round,
- current manager on the clock,
- our next pick,
- our next two future picks,
- and all position requirements that remain.

---

## 2.3 Draft is a sequential decision problem

At every one of our turns, the correct action is not:

```text
pick the highest-ranked remaining player
```

Instead, for each legal candidate `a`, the engine must estimate:

```text
Q(S_t, a)
=
expected future roster value
conditional on taking action a in state S_t
```

Then choose:

```text
a* = argmax_a Q(S_t, a)
```

where `S_t` contains:

```text
our roster
other five rosters
available player pool
current pick
future pick positions
position needs
league rules
projection state
waiver/redraft state where applicable
```

Every real pick changes `S_t`.

Therefore every real pick invalidates the previous recommendation and requires a new calculation.

---

# 3. System Objectives

## 3.1 Classic objective

For a Classic league, the long-run objective is approximately:

```text
maximize expected total starting-XI points
```

over the remaining season.

At weekly level:

```text
maximize E[weekly lineup score]
```

---

## 3.2 H2H objective

For H2H, weekly utility is:

```text
3 × P(our score > opponent score)
+
1 × P(our score = opponent score)
```

This means the highest expected-point lineup is not guaranteed to be optimal.

Variance and score correlation may matter.

The system must therefore support:

```text
league_mode = CLASSIC | H2H
```

and preserve joint scenario correlation so that H2H optimization can be performed correctly.

---

# 4. Three Types of Numbers

All numerical constants in this project must be classified as one of:

## `[RULE]`

A game-defined constant or hard system invariant.

Examples:

```text
roster composition
formation legality
scoring rules
same-player uniqueness
```

## `[DEFAULT]`

An engineering starting value that may later be changed by validation.

Examples:

```text
20,000 fixture simulations
8-GW valuation horizon
gamma = 0.97
candidate pool size = 20
```

## `[FIT]`

A value that must be estimated from historical data.

Examples:

```text
Negative Binomial dispersion
ensemble weights
temporal decay half-life
Bayesian shrinkage strength
opponent draft temperature
```

Do not silently convert `[DEFAULT]` values into claimed fitted parameters.

---

# 5. Architectural Principles

## 5.1 Deterministic quant core

The following must be ordinary deterministic Python modules, not LLM agents:

```text
score_fpl_2627()
build_point_in_time_features()
fit_minutes_models()
predict_minutes()
predict_team_goal_distribution()
simulate_fixture()
build_scenario_cube()
roster_value()
recommend_draft_pick()
optimize_lineup()
recommend_free_agents()
optimize_waiver_order()
scan_trades()
```

LLM output must never be authoritative for any quantitative recommendation.

---

## 5.2 Shared valuation core

Draft, lineup, free agency, waivers, trades, and redrafts must all use the same:

```text
ScenarioCube
RosterValue()
```

The engine must never have separate incompatible player-value systems for different decisions.

---

## 5.3 Event-sourced league state

League state must not be treated as a mutable JSON blob.

All real and manual state changes are events.

Examples:

```text
DRAFT_PICKED
DRAFT_PICK_REVERTED
ROSTER_SYNCED
WAIVER_SUBMITTED
WAIVER_PROCESSED
FA_ADDED_DROPPED
TRADE_PROPOSED
TRADE_ACCEPTED
TRADE_REJECTED
TRADE_VETOED
REDRAFT_SCHEDULED
REDRAFT_STARTED
MANUAL_CORRECTION
```

The current state is produced by replaying events through a deterministic reducer.

---

## 5.4 Point-in-time correctness

For every target decision with cutoff time `T`:

```text
feature.available_at < T
```

must hold.

This rule is mandatory for:

```text
Draft
Waiver
Free Agency
Starting XI
Trade analysis
Historical training rows
Backtests
```

No future status, injury news, form value, finalized fantasy score, or post-deadline statistic may leak into an earlier decision.

---

# 6. Repository Structure

```text
fpl_draft_quant/
│
├── AGENTS.md
├── README.md
├── pyproject.toml
├── Makefile
├── .env.example
│
├── docs/
│   ├── BLUEPRINT.md
│   ├── ARCHITECTURE.md
│   ├── CONTRACTS.md
│   ├── DATA_MODEL.md
│   ├── INVARIANTS.md
│   ├── TEST_STRATEGY.md
│   └── adr/
│
├── config/
│   ├── settings.yaml
│   ├── scoring_2026_27.yaml
│   ├── sources.yaml
│   ├── feature_sets.yaml
│   └── current_role_overrides.csv
│
├── data/
│   ├── raw/
│   ├── bronze/
│   ├── silver/
│   ├── features/
│   └── predictions/
│
├── artifacts/
│   ├── models/
│   ├── simulations/
│   ├── backtests/
│   └── reports/
│
├── src/fplq/
│   ├── domain/
│   ├── ingest/
│   ├── normalize/
│   ├── storage/
│   ├── state/
│   ├── features/
│   ├── models/
│   ├── simulation/
│   ├── valuation/
│   ├── optimize/
│   ├── backtest/
│   ├── pipelines/
│   ├── services/
│   ├── graphs/
│   ├── agents/
│   ├── api/
│   └── cli/
│
├── app/
│   └── streamlit_app.py
│
└── tests/
    ├── unit/
    ├── integration/
    ├── leakage/
    ├── simulation/
    ├── optimizer/
    └── golden/
```

---

# 7. Core Domain Contracts

Public contracts must be defined before downstream implementation.

They should be versioned and treated as frozen interfaces unless explicitly changed through an architecture decision.

---

## 7.1 DecisionContext

```python
@dataclass(frozen=True)
class DecisionContext:
    decision_type: Literal[
        "DRAFT",
        "WAIVER",
        "FREE_AGENT",
        "LINEUP",
        "TRADE",
        "REDRAFT",
    ]

    season: str
    gameweek: int | None
    cutoff_utc: datetime

    league_id: str | None
    state_version: int | None
```

No feature build or recommendation may occur without a decision cutoff.

---

## 7.2 ManagerState

```python
@dataclass(frozen=True)
class ManagerState:
    manager_id: str
    display_name: str
    draft_seat: int

    roster_player_codes: tuple[int, ...]
    waiver_priority: int | None

    wins: int = 0
    draws: int = 0
    losses: int = 0
```

---

## 7.3 LeagueState

```python
@dataclass(frozen=True)
class LeagueState:
    league_id: str
    mode: Literal["CLASSIC", "H2H"]

    managers: tuple[ManagerState, ...]

    ownership: Mapping[int, str]
    free_agents: frozenset[int]

    waiver_order: tuple[str, ...]

    current_gw: int
    scheduled_redrafts: tuple[int, ...]

    state_version: int
```

Hard invariants:

```text
one player owned by at most one manager
roster size <= 15
complete roster exactly 2/5/5/3
league owned count <= 90
```

---

## 7.4 DraftState

```python
@dataclass(frozen=True)
class DraftState:
    league_state: LeagueState

    draft_started: bool
    draft_completed: bool

    current_pick: int
    current_round: int
    current_manager_id: str

    our_manager_id: str
    our_seat: int

    available_player_codes: frozenset[int]
```

Convenience methods:

```text
is_our_turn()
next_pick_for(manager_id)
next_two_picks_for(manager_id)
remaining_position_slots(manager_id)
legal_candidates(manager_id)
```

---

## 7.5 PlayerFixtureProjection

```python
@dataclass(frozen=True)
class PlayerFixtureProjection:
    player_code: int
    fixture_id: int
    gameweek: int

    p_start: float
    expected_starter_minutes: float

    p_sub_given_bench: float
    expected_sub_minutes: float

    expected_minutes: float
    p_60_plus: float

    team_goal_mean: float
    opponent_goal_mean: float

    goal_share: float
    assist_share: float
    p_fpl_assist_exists: float

    dc_count_mean: float
    dc_dispersion: float | None

    model_bundle_id: str
    feature_run_id: str
    cutoff_utc: datetime
```

The object must contain simulation parameters, not just one expected-points number.

---

## 7.6 ScenarioCubeRef

```python
@dataclass(frozen=True)
class ScenarioCubeRef:
    scenario_run_id: str
    projection_run_id: str

    player_index_path: str
    points_array_path: str
    minutes_array_path: str
    appearance_array_path: str

    n_sims: int
    gameweeks: tuple[int, ...]
    rng_seed: int
```

Logical arrays:

```text
points[gameweek, simulation, player]
minutes[gameweek, simulation, player]
appeared[gameweek, simulation, player]
```

Large arrays must be stored outside graph state.

---

## 7.7 RosterValueResult

```python
@dataclass(frozen=True)
class RosterValueResult:
    expected_value: float

    weekly_expected_scores: tuple[float, ...]

    p10: float
    p50: float
    p90: float

    terminal_vor: float

    drop_costs: Mapping[int, float]

    scenario_run_id: str
    state_version: int
    valuation_config_hash: str
```

---

## 7.8 DraftCandidateEvaluation

```python
@dataclass(frozen=True)
class DraftCandidateEvaluation:
    player_code: int

    current_roster_delta: float
    expected_future_roster_value: float

    p_available_next_pick: float
    p_gone_next_pick: float
    p_available_two_own_picks_later: float

    p10: float
    p50: float
    p90: float

    position_scarcity: float
    official_draft_rank: float | None

    n_rollouts: int
```

---

## 7.9 Recommendation

```python
@dataclass(frozen=True)
class Recommendation:
    recommendation_id: str
    kind: str

    created_at_utc: datetime
    decision_context: DecisionContext

    state_version: int

    projection_run_id: str
    scenario_run_id: str
    model_bundle_id: str

    config_hash: str
    git_sha: str

    selected_candidate_id: str
    candidates: tuple[DraftCandidateEvaluation, ...]

    explanation: Mapping[str, object]
```

A recommendation must become stale if league state changes.

---

# 8. Data Source Architecture

## 8.1 Current-season source of truth

The implementation should support adapters for:

```text
Official FPL bootstrap data
Official FPL fixtures
Official FPL element summaries
Official GW live data
Official FPL Draft bootstrap
League-specific Draft state where available
Manual state fallback
```

The exact external endpoint implementation must remain replaceable.

Undocumented endpoints must never become deeply coupled to the application.

---

## 8.2 Historical detailed sources

Historical ingestion should support football-level player-match and team-match data sufficient to construct:

```text
minutes
starts
goals
assists
xG
xA
shots
shots on target
box touches
chances created
crosses
tackles
interceptions
recoveries
blocks
clearances
saves
goals conceded
xGOT faced
BPS
bonus
final FPL points
team xG
team xGA
team possession
team shots
team SOT
team Elo / strength proxy
```

The implementation must preserve source metadata and must not mislabel manually curated detailed data as an official Opta feed.

---

# 9. Immutable Snapshot Store

Every external response must be stored before transformation.

Raw payloads are append-only.

Never overwrite a prior snapshot.

Recommended path:

```text
data/raw/{source}/{season}/{date}/{snapshot_id}.json
```

Common metadata:

```sql
snapshot_id
source
endpoint
fetched_at_utc
available_at_utc
effective_at_utc
season
gameweek
http_status
sha256
schema_fingerprint
payload_path
parser_version
ingest_run_id
parse_status
```

Time semantics:

```text
fetched_at
    when the system received the response

available_at
    when the information became usable by the engine

effective_at
    when the real-world status applies
```

Historical replay must use `available_at`.

---

# 10. Bronze and Silver Data Layers

## 10.1 Bronze

Bronze preserves source-local schema as much as possible.

Examples:

```text
bronze_fpl_elements
bronze_fpl_fixtures
bronze_draft_elements
bronze_draft_league_details
bronze_player_match_detail
bronze_team_match_detail
bronze_manual_role_override
```

Do not perform broad source reconciliation here.

---

## 10.2 Silver

Silver is the canonical analytical warehouse.

Required logical tables:

```text
dim_player_scd
dim_team_scd
dim_fixture_scd

fact_player_match
fact_team_match
fact_fpl_score

player_status_scd
player_role_scd

league_event
league_state_snapshot
```

---

# 11. Canonical Player Identity

The canonical player identifier is:

```text
player_code
```

not:

```text
player name
fpl element id
draft element id
```

Season-local IDs must be stored separately:

```text
canonical_player_id = player_code
fpl_element_id
draft_element_id
```

Names are display fields only.

No production join may rely on fuzzy player-name matching when a canonical ID exists.

---

# 12. Point-in-Time Feature Factory

## 12.1 Target rows

A target row is:

```text
player_code
fixture_id
gameweek
decision_type
decision_cutoff
```

Example:

```text
player 12345
fixture 678
GW1
DRAFT
2026-08-18T20:00:00Z
```

---

## 12.2 Availability rule

Every feature source must satisfy:

```text
source.available_at_utc < target.decision_cutoff
```

Historical match statistics must also satisfy:

```text
historical_match.kickoff_time < target_fixture.kickoff_time
```

No post-target information is allowed.

---

## 12.3 Feature groups

At minimum:

```text
player_attack_v1
player_minutes_v1
player_defense_v1
goalkeeper_v1
team_strength_v1
fixture_context_v1
workload_v1
role_override_v1
```

---

## 12.4 Rolling windows

For each appropriate metric:

```text
last_1
mean_3
mean_5
mean_10
season_mean

ewm_hl_3
ewm_hl_6
ewm_hl_12
```

EWMA:

```text
alpha = 1 - 0.5^(1 / half_life)
```

---

## 12.5 History semantics

Do not use one universal rolling-row definition.

Use different observation sets depending on feature type.

### Player rate features

Use actual appearances.

Examples:

```text
xG/90
xA/90
shots/90
CBIT/90
```

### Availability/minutes features

Use squad fixtures.

A non-appearance may be meaningful:

```text
started = 0
minutes = 0
```

### Team form

Use all team fixtures.

These three definitions must remain explicit.

---

# 13. Bayesian Shrinkage

Small samples must not dominate raw per-90 rates.

General form:

```text
shrunk_rate
=
(observed_minutes × observed_rate
 + prior_minutes × prior_rate)
/
(observed_minutes + prior_minutes)
```

Initial defaults may use different prior-minute strengths for:

```text
underlying attack
finishing
rare negative events
goalkeeper save rate
```

The final prior strength must be selected out of sample.

Fold-specific priors must be estimated using training data only.

---

# 14. Feature Sets

## 14.1 Attacking player

Examples:

```text
xg90_shrunk
npxg90_shrunk
xa90_shrunk

shots90
sot90
box_touches90
chances_created90
crosses90

xg_per_shot
sot_per_shot
xa_per_chance

penalty_share
corner_order
freekick_order
```

computed across rolling and exponentially weighted windows.

---

## 14.2 Minutes and role

Minutes modeling is a dedicated subsystem.

Features include:

```text
started_last_match

start_rate_3
start_rate_6
start_rate_10

minutes_mean_3
minutes_mean_6
minutes_mean_10

starter_minutes_mean_6

sub_appearance_rate_6
sub_minutes_mean_6

all_comp_minutes_7d
all_comp_minutes_14d
all_comp_minutes_21d

matches_team_played_7d
matches_team_played_14d

days_since_last_match

preseason_starts
preseason_minutes

status
chance_of_playing
injury_news

predicted_xi
competition_for_position
manager_rotation_note
```

---

## 14.3 Team strength

Examples:

```text
npxG_for_EWMA3/6/12
npxG_against_EWMA3/6/12

xG_set_piece_for
xG_set_piece_against

shots
SOT
big_chances
box_touches

possession

team_strength_rating
home
days_rest
fixture_congestion
```

---

# 15. Minutes Model

Do not model minutes with one regression.

Use a four-part mixture.

---

## 15.1 M1 — Start probability

Target:

```text
P(Start)
```

Recommended V1 model:

```text
CatBoostClassifier
```

Primary metrics:

```text
Brier Score
LogLoss
```

---

## 15.2 M2 — Minutes if starter

Target:

```text
minutes | Start
```

Recommended V1 model:

```text
CatBoostRegressor
```

Output must be constrained to a sensible interval.

---

## 15.3 M3 — Substitute appearance probability

Target:

```text
P(Appear | not Start)
```

Classifier.

---

## 15.4 M4 — Minutes if substitute

Target:

```text
minutes | substitute appearance
```

Regressor.

---

## 15.5 Expected minutes

Derived from the mixture:

```text
E[M]
=
P(start) × E[M | start]
+
(1 - P(start))
× P(sub | bench)
× E[M | sub]
```

The engine must retain all mixture components for simulation.

---

# 16. Team Goal Model

Predict team scoring environment before player goals.

Outputs:

```text
home_goal_mean
away_goal_mean

home_goal_dispersion
away_goal_dispersion

home_sot_mean
away_sot_mean
```

V1 may use:

```text
LightGBM
CatBoost
```

for mean outcome prediction.

Goal counts should be modeled as:

```text
Negative Binomial
```

when residual overdispersion is supported.

Otherwise:

```text
Poisson fallback
```

Dispersion is `[FIT]`.

---

# 17. Goal Allocation

Do not independently simulate each player’s goals.

That can violate team totals.

Correct process:

```text
1. simulate team goal count
2. simulate goal times
3. identify active players at each goal time
4. allocate exactly one scorer
```

Player scoring weight may depend on:

```text
npxG90
shots90
boxTouches90
penalty role
expected role
opponent
```

At event time `t`:

```text
P(scorer = i | team goal at t)
∝
I(player i active at t) × scoring_weight_i
```

Normalize across active players.

---

# 18. Assist Allocation

For each simulated goal:

```text
1. simulate whether an FPL assist exists
2. if yes, allocate exactly one assister
```

Assister candidates:

```text
active players
excluding the scorer
```

Weights may depend on:

```text
xA90
chances created
crosses
set-piece role
general role
```

The simulation must enforce:

```text
assister != scorer
```

---

# 19. Defensive Contribution Model

The engine must model threshold probability, not just average actions.

For defenders:

```text
CBIT = clearances + blocks + interceptions + tackles
```

For midfielders/forwards:

```text
CBIRT = clearances + blocks + interceptions + tackles + recoveries
```

Model action count as a distribution, for example:

```text
Negative Binomial(mean, dispersion)
```

Then derive:

```text
P(CBIT >= defender threshold)
P(CBIRT >= midfielder/forward threshold)
```

Expected fantasy contribution:

```text
2 × threshold_probability
```

where the exact threshold comes from the scoring configuration.

---

# 20. Clean Sheet Modeling

Goal times must exist in the scenario.

A player receives clean-sheet points only if:

```text
minutes >= 60
```

and:

```text
opponent scored zero goals while that player was on the pitch
```

Example:

```text
DEF leaves at 65'
opponent scores at 80'
```

The defender may still earn clean-sheet points.

Therefore clean sheets cannot be simulated using only full-time score.

---

# 21. Goalkeeper Model

Dedicated goalkeeper logic should include:

```text
shots on target faced
xGOT faced
save-rate posterior
penalties faced
penalties saved
box saves
big-chance saves
```

Consistency invariant:

```text
saves + goals_conceded = shots_on_target_faced
```

Goalkeeper quality should be shrinkage-adjusted toward a league prior when sample size is small.

---

# 22. BPS Model

Use two layers.

## 22.1 Structural BPS

Compute the BPS components available from simulated events.

Examples:

```text
minutes
goals
assists
clean sheets
saves
CBI
recoveries
tackles
cards
shots
passing
```

## 22.2 Residual calibrator

Some detailed Opta-style events may not exist in the public source.

Therefore:

```text
final_simulated_BPS
=
structural_BPS
+
ResidualModel(features)
```

Then rank all players within the simulated fixture and assign fantasy bonus points using the configured season rules.

Bonus must be determined jointly within a fixture.

Do not predict bonus independently per player.

---

# 23. Deterministic Scoring Engine

Create a pure function:

```python
score_fpl_2627(simulated_player_match, scoring_rules) -> int
```

The scoring rules must live in:

```text
config/scoring_2026_27.yaml
```

The scoring engine must support:

```text
appearance points
position-specific goals
assists
clean sheets
goalkeeper saves
penalty saves
defensive contribution
penalty misses
bonus
goals conceded penalties
yellow cards
red cards
own goals
```

The function must be deterministic and extensively unit tested.

Historical total fantasy points should not be the only modeling target because scoring rules may change between seasons.

The main component path predicts football outcomes and applies the current scoring function.

---

# 24. Direct xPts Challenger

Maintain a direct expected-points model as a challenger and fallback component.

Recommended structure:

```text
position-specific CatBoost / LightGBM
```

Outputs may include:

```text
mean
quantile_10
quantile_50
quantile_90
```

The direct model must not replace the component architecture by default.

It is useful for:

```text
benchmarking
ensemble
early vertical-slice implementation
residual ScenarioCube V0
```

---

# 25. Ensemble

Combine:

```text
component forecast
direct forecast
```

using out-of-fold predictions only.

For example:

```text
final forecast
=
w_component × component forecast
+
w_direct × direct forecast
```

subject to:

```text
weights >= 0
sum(weights) = 1
```

Weights are `[FIT]`.

Never choose arbitrary production ensemble weights without validation.

---

# 26. Cold Starts

## 26.1 Promoted players

Priority order:

```text
1. prior Premier League history
2. current preseason
3. current expected XI / role
4. team strength
5. position/role league prior
```

A player with no Premier League sample must not be treated as having zero skill.

Use stronger prior shrinkage and higher epistemic uncertainty.

---

## 26.2 New signings

When comparable history is weak:

```text
posterior variance must increase
```

Draft value may depend on upside distribution, not only mean points.

Late-round draft decisions may rationally prefer a higher-variance player with similar mean value.

---

# 27. Match Simulator

Default:

```text
N_SIM = 20,000 per fixture
```

subject to performance validation.

One coherent fixture simulation must include:

```text
1. coherent starting XI
2. substitutions / minutes
3. team goal counts
4. goal times
5. scorers
6. assists
7. defensive actions
8. cards / negative events
9. goalkeeper events
10. BPS
11. fantasy scoring
```

The simulation must preserve within-match correlation.

---

# 28. Coherent Team-Sheet Sampler

Independent Bernoulli start draws are not acceptable because they can create impossible starting-XI counts.

Each team scenario must have exactly:

```text
1 GK
10 outfield
11 total starters
```

Suggested process:

```text
1. draw or infer formation template
2. sample exactly one goalkeeper
3. sample outfield slots without replacement
4. apply predicted-XI and injury modifiers
5. generate substitute appearances/minutes
6. calibrate marginal start rates against predicted P(start)
```

---

# 29. Active Intervals

Every player scenario should contain:

```text
start_minute
finish_minute
```

Every event must be allocated only to a player active at that event time.

Conceptually:

```text
active
=
player.start_minute <= event_minute < player.finish_minute
```

This is required for:

```text
scorers
assists
clean sheets
cards
defensive actions if event-timed
```

---

# 30. Simulation Invariants

Every published simulation batch must pass:

```text
exactly 11 starters per team

team scorer count == team goals

each goal has exactly one scorer

assister != scorer

event player active at event time

saves + goals conceded == shots on target faced

clean-sheet rules respect 60-minute threshold

defensive contribution threshold applied correctly

fantasy score equals deterministic scoring function

same seed + same inputs => same output
```

If an invariant fails, the simulation run must not be published.

---

# 31. ScenarioCube

Fixture-level scenarios are combined into a multi-gameweek player score cube.

Logical representation:

```text
points[gw_index, sim_index, player_index]

minutes[gw_index, sim_index, player_index]

appeared[gw_index, sim_index, player_index]
```

Recommended artifact layout:

```text
artifacts/simulations/{scenario_run_id}/
├── manifest.json
├── player_index.parquet
├── gameweek_index.parquet
├── points.npy
├── minutes.npy
├── appearance.npy
└── fixture_results.parquet
```

Dense optimizer-facing arrays may use memory-mapped NumPy or Zarr.

Tabular metadata should use Parquet.

---

# 32. Reproducibility

Scenario seeds must be stable.

Example:

```text
seed
=
stable_hash(
    model_bundle_id,
    projection_run_id,
    fixture_id,
    scenario_batch_id
)
```

Candidate comparisons should use **common random numbers** whenever possible.

This reduces Monte Carlo noise when comparing two draft choices.

---

# 33. Shared RosterValue

This is the central valuation function.

```python
roster_value(
    roster,
    league_state,
    scenario_cube,
    valuation_config,
) -> RosterValueResult
```

All decision engines must call this same function.

---

# 34. Multi-Week Roster Objective

For horizon `H`:

```text
V_H(R)
=
Σ(h=1..H)
gamma^(h-1)
× E[OptimalLineupScore(R, h)]

+
gamma^H × TerminalValue(R)
```

Initial defaults:

```text
H = 8 gameweeks
gamma = 0.97
```

These values must remain configurable and subject to backtesting.

---

# 35. Dynamic Replacement Level

Replacement value is not a fixed global positional rank.

It depends on:

```text
currently owned players
current free agents
other five rosters
future fixtures
waiver state
redraft horizon
```

For player `i`:

```text
DropCost(i)
=
V(current roster)
-
max over same-position available replacements j
V(roster - i + j)
```

This produces dynamic classifications such as:

```text
LOCK
HOLD
FLEX
DROP
```

Do not hardcode these classes by raw player rank alone.

---

# 36. Lineup Optimization

A complete roster has 15 players.

Generate all legal starting XIs subject to:

```text
exactly 1 GK
DEF >= 3
MID >= 2
FWD >= 1
11 starters total
```

Then evaluate bench order and automatic substitutions over scenarios.

For Classic:

```text
maximize expected lineup score
```

For H2H:

```text
maximize
3 × P(our score > opponent score)
+
P(draw)
```

Opponent and our scores must use aligned scenario IDs.

---

# 37. Draft Optimizer

This is the highest-priority live decision engine.

---

## 37.1 Current state

At every pick the engine must know:

```text
current pick number
current manager
our draft seat

all six rosters
available players

remaining position slots by manager

official draft rank
projection values
dynamic replacement level
```

---

## 37.2 Opponent draft model

Initial opponent behavior uses official draft rank as a demand prior.

A V1 utility may be:

```text
utility(manager j, player i)
=
-rank_component_i
+ position_need_bonus_ji
+ roster_need_bonus_ji
+ random_choice_noise
```

Choice probability may use a Plackett-Luce / Gumbel formulation.

Initial global temperature is `[DEFAULT]`.

After observing real picks, the engine may update fitted opponent parameters.

Do not overfit manager-specific behavior from only a handful of picks.

---

## 37.3 Candidate generation

For our turn:

```text
1. remove illegal candidates
2. compute fast current marginal value
3. retain approximately top 20 candidates
```

Candidate count is configurable.

---

## 37.4 Rollout evaluation

For each candidate:

```text
1. clone current DraftState
2. draft candidate to us
3. simulate opponent picks until our next turn
4. select our best legal follow-up pick
5. optionally simulate through our second future pick
6. evaluate resulting roster
7. repeat many rollouts
```

Initial default:

```text
2,000 rollouts per candidate
```

Offline:

```text
10,000+ where useful
```

---

## 37.5 Draft candidate outputs

For each candidate estimate:

```text
current marginal roster delta

expected future roster value

P(available next pick)
P(gone next pick)

P(available two own picks later)

position scarcity

downside p10
median p50
upside p90

official draft rank
```

---

## 37.6 Two-stage candidate evaluation

For speed:

### Stage A

```text
~20 candidates
fast rollout valuation
```

### Stage B

```text
top ~5 candidates
exact/shared RosterValue evaluation
```

The final recommendation must not simply be the highest raw xPts player.

---

# 38. Live Draft State Update Loop

Every actual pick must execute:

```text
available_pool.remove(player)

manager_roster.add(player)

increment pick

recompute:
    current manager
    next our pick
    positional needs
    player scarcity
    opponent demand
    survival probabilities

increment state_version

invalidate previous recommendation
```

Then immediately recompute the next recommendation when appropriate.

The application must support manual input even if the league-specific API is unavailable.

---

# 39. Free-Agent Engine

At FA time, evaluate same-position swaps:

```text
OUT_i → IN_j
```

For each candidate swap, compute:

```text
1-GW delta
4-GW delta
8-GW delta
rest-of-season value
drop regret
```

Possible labels:

```text
ONE-WEEK STREAM
FIXTURE STREAM
LONG-TERM ADD
SPECULATIVE UPSIDE
NO MOVE
```

The label must be derived from value profiles, not arbitrary player tiers.

---

# 40. Drop Regret

Dropping a player may be more costly than simple immediate replacement suggests.

Conceptually:

```text
Regret(drop i)
=
future value of i
-
future expected reacquisition value
```

This should reduce reckless dropping of temporarily injured or high-upside assets.

---

# 41. Waiver Engine

Waivers must be treated as an ordered multi-request decision problem.

Candidate generation:

```text
for each position:
    top available IN candidates
    ×
    weakest owned OUT candidates
```

Only retain positive-value candidates.

The objective is:

```text
choose ordered waiver request list
that maximizes expected post-waiver roster value
```

Use beam search rather than full factorial enumeration.

Initial defaults:

```text
beam width = 200
opponent simulations = 5,000
```

The exact internal waiver state machine must remain marked experimental until it matches observed real league processing in differential tests.

---

# 42. Trade Engine

Enumerate legal bundles.

### 1-for-1

```text
same position
```

### 2-for-2

```text
same positional multiset
```

### 3-for-3

Only after aggressive pruning.

For every trade:

```text
Delta_us
Delta_them
```

using the shared RosterValue.

Initial recommendation filter:

```text
Delta_us > 0
Delta_them >= 0
```

---

# 43. Human Trade Value

Other managers do not necessarily use the quant model.

Create a separate human-perception model using features such as:

```text
official draft rank
season FPL points
recent points
goals
assists
name/star proxy
fixture difficulty
```

When real accept/reject data exists, estimate:

```text
P(trade accepted)
```

Then rank opportunities by something like:

```text
TradeScore
=
P(accept)
× Delta_us
```

Do not confuse `HumanValue` with the authoritative quant valuation.

---

# 44. Redraft Logic

If a redraft is scheduled, current ownership has no terminal value beyond the redraft.

Set:

```text
effective horizon
=
min(configured horizon,
    redraft_gameweek - current_gameweek)
```

If the redraft occurs before the terminal horizon:

```text
terminal current-roster value = 0
```

This should naturally increase short-term fixture value as the redraft approaches.

---

# 45. Projection V0 for Fast Vertical-Slice Delivery

The first fully working system does not need to wait for the entire football-event simulator.

However, the interface must already be final.

V0 may use:

```text
minutes models
+
direct xPts model
+
out-of-fold residual sampling
```

to create a temporary ScenarioCube.

Important:

```text
ScenarioCube interface stays unchanged
```

Later:

```text
V0 residual simulator
→ full component simulator
```

without changing Draft, lineup, FA, waiver, or trade code.

If real training data is unavailable, the system must fail explicitly or enter a clearly labeled non-calibrated fallback mode.

Never fabricate production xPts.

---

# 46. Live Draft Application

The first user-facing application should be Streamlit.

Required controls:

```text
league mode
manager names
our seat

current pick
manual Draft Player action
undo latest manual correction

sync from Draft API
resolve API/manual conflict
```

---

## 46.1 Draft screen

Display:

```text
YOUR PICK
NEXT PICK

our roster
other five rosters
available pool

state version
projection freshness
API sync status
```

Candidate table:

```text
Player
Position
Team

Roster Delta

xPts GW1
xPts 3GW
xPts 6GW
xPts 8GW
ROS VOR

P Start
Expected Minutes

Gone By Next Pick

Draft EV

Floor
Median
Ceiling

Rotation Risk
Role Confidence
```

---

## 46.2 Explanation panel

The explanation layer must consume already-calculated decomposition.

Example:

```text
+12.4 next-8 expected lineup value
+4.7 positional scarcity
+3.1 survival-cost advantage
-2.5 rotation uncertainty
-1.3 replacement liquidity
```

An LLM may convert these values into prose, but may not invent new numbers.

---

# 47. API Layer

Provide a FastAPI application.

Minimum routes:

```text
GET  /health
GET  /data/freshness
GET  /models/production
GET  /projections/players

GET  /league/{league_id}/state
POST /league/{league_id}/events
POST /league/{league_id}/sync

GET /league/{league_id}/recommendations/draft
GET /league/{league_id}/recommendations/lineup
GET /league/{league_id}/recommendations/free-agents
GET /league/{league_id}/recommendations/waivers
GET /league/{league_id}/recommendations/trades
```

Every recommendation response should include:

```text
as_of
state_version
projection_run_id
scenario_run_id
model_bundle_id
is_stale
warnings
```

---

# 48. CLI

Provide a Typer-based CLI.

Minimum commands:

```bash
fplq ingest current
fplq ingest history

fplq features build

fplq models train
fplq models backtest
fplq models promote

fplq project

fplq league init
fplq league draft-pick
fplq league sync

fplq recommend draft
fplq recommend lineup
fplq recommend fa
fplq recommend waiver
fplq recommend trades
```

Make targets:

```bash
make setup
make test
make lint
make app
```

---

# 49. Model Registry

Each production bundle must have a manifest.

Example:

```json
{
  "model_bundle_id": "fplq-2627-bundle-0007",
  "created_at_utc": "2026-08-18T18:00:00Z",
  "git_sha": "abc123",
  "training_data_hash": "sha256:...",
  "feature_set_id": "player_fixture_v4",
  "feature_schema_hash": "sha256:...",
  "train_through": "2025/26",
  "models": {
    "start": "minutes/start.cbm",
    "starter_minutes": "minutes/starter_minutes.cbm",
    "sub_appearance": "minutes/sub_appearance.cbm",
    "sub_minutes": "minutes/sub_minutes.cbm",
    "team_goals": "team_goals/model.txt",
    "goal_share": "scoring_share/model.cbm",
    "assist_share": "assist_share/model.cbm",
    "dc": "dc/model.json",
    "goalkeeper": "goalkeeper/model.cbm",
    "bps_residual": "bps/model.cbm",
    "direct_xp": "direct_xp/model.cbm"
  }
}
```

The engine must reject incompatible feature schema and model bundle combinations.

---

# 50. Training Pipeline

Offline training:

```text
historical raw
    ↓
normalize
    ↓
finalized labels only
    ↓
walk-forward target grid
    ↓
point-in-time features
    ↓
component model fitting
    ↓
out-of-fold calibration
    ↓
component simulation
    ↓
direct-xPts challenger
    ↓
ensemble fitting
    ↓
decision backtest
    ↓
model registry promotion
```

Random train/test split is not allowed for production evaluation.

---

# 51. Walk-Forward Validation

Example:

```text
Train through 2022/23 → Test 2023/24

Train through 2023/24 → Test 2024/25

Train through 2024/25 → Test 2025/26
```

Use fold-local priors and calibration.

---

# 52. Forecast Metrics

## Minutes

```text
Start Brier
Start LogLoss
Minutes MAE
P(60+) Brier
```

## Goals / assists

```text
deviance / likelihood
calibration
```

## Clean sheet

```text
Brier
LogLoss
```

## Defensive contribution

```text
threshold Brier
calibration by decile
```

## Fantasy points

```text
MAE
RMSE
CRPS
Spearman rank
```

Draft usefulness depends heavily on ranking quality and decision value, not only point MAE.

---

# 53. Calibration

Reliability curves must exist for:

```text
P(start)
P(goal)
P(assist)
P(clean sheet)
P(defensive contribution)
P(10+ points)
```

If a model predicts 80% start probability for a large sample, roughly 80% should start.

---

# 54. Decision Backtests

Forecast accuracy alone does not determine production value.

Simulate historical six-manager Draft leagues.

For every seat:

```text
1
2
3
4
5
6
```

Compare draft policies:

```text
official draft rank
previous-season points
recent form
direct xPts
static VOR
dynamic Draft optimizer
```

Compare weekly policies:

```text
never transfer
highest recent scorer
highest 1GW xPts
fixed waiver rule
fixture streaming
dynamic FA/waiver engine
```

---

# 55. Decision Metrics

## Classic

```text
starting-XI season points
points above replacement
draft value captured
FA value captured
waiver value captured
```

## H2H

```text
weekly win rate
league points
top-3 probability
championship probability
```

These are the authoritative promotion metrics for decision quality.

---

# 56. Production Promotion Gate

A challenger must not replace production solely because one forecast metric improved.

Require:

```text
OOS decision improvement > 0
```

and ideally:

```text
season-block bootstrap
95% CI lower bound > 0
```

plus:

```text
all data checks pass
all leakage checks pass
all simulation invariants pass
all state invariants pass
```

---

# 57. LangGraph Control Plane

LangGraph is an orchestration layer, not the quant engine.

Recommended high-level graph:

```text
START
  ↓
load_context
  ↓
route_intent
  ↓
sync_league
  ↓
validate_state
  ↓
check_freshness
  ├── stale → refresh_projection
  └── fresh
          ↓
     decision_router
          ├── draft
          ├── lineup
          ├── free_agent
          ├── waiver
          └── trade
          ↓
     explanation_agent
          ↓
     persist_recommendation
          ↓
         END
```

Graph state should store IDs and small metadata, not large arrays.

---

# 58. LangChain Agent Responsibilities

Specialist agents may include:

```text
SupervisorAgent
RoleResearchAgent
DraftAdvisorAgent
WeeklyAdvisorAgent
DataRecoveryAgent
ModelScientistAgent
```

They may:

```text
route workflows
structure unstructured role/news information
diagnose failures
explain deterministic output
propose experiments
```

They may not:

```text
invent xPts
invent probabilities
invent roster values
override optimizer output
promote models
mutate league state without deterministic event tools
```

All agent outputs should use structured Pydantic schemas.

---

# 59. Human-in-the-Loop Conditions

Pause or require explicit resolution when:

```text
Draft API state conflicts with manual state

player identity crosswalk unresolved

external source schema changes unexpectedly

role/news extraction confidence is too low

waiver differential test fails

model deployment gate fails

required production data is missing
```

Never silently guess through these states.

---

# 60. Storage Architecture

Recommended V1:

## Quant artifacts

```text
DuckDB
Parquet
NumPy mmap / Zarr
```

## Workflow and persistent state

```text
PostgreSQL
```

Possible Postgres tables:

```text
league_event
league_state_version
recommendation
agent_run
human_interrupt
artifact_registry
model_registry_metadata
```

Large ScenarioCube arrays should not be stored in LangGraph checkpoints.

---

# 61. Data Validation

Run after ingestion and normalization.

Examples:

```text
teams == expected league size

player_code unique within current snapshot

fixture IDs unique

kickoff_time not null

minutes within valid range

xG >= 0
xA >= 0

no player owned by multiple managers

complete roster == 2/5/5/3

league owned players <= 90

feature.available_at < decision_cutoff
```

The exact current-season team count should be treated as a season configuration rather than silently assumed in all reusable code.

---

# 62. API Reliability

All HTTP adapters should support:

```text
connect timeout
read timeout
retry on selected transient status codes
exponential backoff
jitter
raw response caching
schema fingerprint checks
```

Undocumented endpoints require stronger schema guards.

---

# 63. Caching

Expensive valuation should be memoized.

Suggested key:

```text
projection_run_id
scenario_run_id
league_state_version
roster_bitset
league_mode
horizon
gamma
redraft_cutoff
```

Roster representation may use a player-index bitset for fast cache keys.

---

# 64. Testing Strategy

A feature is incomplete until the relevant tests pass.

---

## 64.1 Scoring tests

At minimum:

```text
59 minutes vs 60 minutes

goal points by position

assist points

clean-sheet threshold

defensive-contribution threshold

GK save blocks

goals-conceded deductions

cards

own goals

penalty miss

bonus assignment inputs
```

---

## 64.2 Point-in-time leakage tests

Deliberately insert:

```text
status before cutoff
future injury after cutoff
```

and verify the earlier feature row sees only the pre-cutoff status.

Repeat for:

```text
finalized points
role overrides
fixture changes
injury status
form features
```

---

## 64.3 State tests

Test:

```text
duplicate event idempotency

same player cannot belong to two managers

snake pick order

undo behavior

state reducer determinism

position limits

redraft reset

stale recommendation rejection
```

---

## 64.4 Simulation tests

Test:

```text
11 starters

team goals == scorer count

assister != scorer

active-player event assignment

goalkeeper save consistency

clean-sheet minute behavior

seed reproducibility
```

---

## 64.5 Optimizer oracle tests

Create small artificial problems where exhaustive search is possible.

Compare heuristic optimizer output to the exact optimum.

Use this for:

```text
Draft
lineup
FA
waiver search where feasible
trade pruning where feasible
```

---

## 64.6 Full artificial draft integration test

Simulate a complete:

```text
6-manager
15-round
90-player
snake draft
```

At every our turn:

```text
recompute recommendation from current state
```

At completion verify:

```text
90 unique players owned

each roster has 15

each roster exactly:
2 GK
5 DEF
5 MID
3 FWD

no duplicate ownership

pick order correct

all state versions monotonic
```

---

# 65. Monitoring

## Data health

```text
last successful snapshot
source freshness
schema drift
crosswalk failures
missing field rate
duplicate IDs
role-override age
```

## Model health

```text
start Brier
minutes MAE
goal calibration
assist calibration
clean-sheet calibration
DC calibration
fantasy-points error
```

## Decision health

```text
draft value captured
survival probability calibration
FA realized delta
waiver predicted vs actual sequence
lineup expected vs realized
H2H probability calibration
```

## State health

```text
API/local ownership divergence
last event sequence
manual corrections
stale recommendation count
```

---

# 66. Implementation Waves

The system should be implemented in the following order.

---

## Wave 0 — Foundation

Implement:

```text
project config

domain contracts

scoring engine

formation logic

snake pick numbering

LeagueEvent

LeagueState reducer

validators

artifact/version contracts
```

Acceptance:

```text
unit tests pass

scoring boundaries correct

draft-order tests correct

invalid state rejected
```

---

## Wave 1 — Current Data Plane

Implement:

```text
official FPL adapter

official Draft bootstrap adapter

league-specific adapter interface

manual state fallback

immutable raw snapshot store

Bronze parser

Silver current tables

schema fingerprinting
```

Acceptance:

```text
real current snapshots persisted

re-running does not overwrite prior raw data

manual draft state works without undocumented API
```

---

## Wave 2 — Point-in-Time Historical Warehouse

Implement:

```text
historical adapters

player crosswalk

player-match facts

team-match facts

target grid

PIT joins

rolling windows

EWMA

shrinkage

leakage tests
```

Acceptance:

```text
future-information tests fail when deliberately broken
and pass in production implementation
```

---

## Wave 3 — Projection V0

Implement:

```text
M1 start model

M2 starter minutes

M3 substitute appearance

M4 substitute minutes

direct xPts baseline

OOF residual distributions

ScenarioCube V0
```

Acceptance:

```text
GW projections generated

P(start)

minutes

xPts

quantiles

scenario arrays

lineage metadata
```

---

## Wave 4 — Shared RosterValue

Implement:

```text
legal XI enumeration

bench order

autosubs

dynamic replacement

VOR

DropCost

multi-GW discounted objective

cache
```

Acceptance:

```text
same valuation API used by all downstream optimizers
```

---

## Wave 5 — Live Draft Optimizer

Implement:

```text
DraftState

real-pick state mutation

candidate generation

opponent Plackett-Luce model

survival probability

rollout lookahead

exact top-candidate revaluation

recommendation persistence
```

Acceptance:

```text
every observed pick changes state

previous recommendation becomes stale

next recommendation recomputes

full artificial six-manager draft passes
```

This wave creates the first live-usable Draft assistant.

---

## Wave 6 — Live Streamlit UI

Implement the Draft interface.

Acceptance:

```text
manual pick entry works

our next pick correct

all rosters visible

available pool updates

candidate table recomputes

API failure does not break manual mode
```

---

## Wave 7 — Full Component Simulator

Replace ScenarioCube V0 internals with:

```text
coherent team sheets

conditional minutes

team goals

goal times

scorers

assists

defensive contribution

goalkeeper

cards

BPS

exact scoring
```

Acceptance:

```text
all simulation invariants pass

ScenarioCube public interface unchanged
```

---

## Wave 8 — Weekly Engines

Implement:

```text
lineup

free agents

drop regret

waiver experimental engine

trades

redraft
```

Acceptance:

```text
all use shared RosterValue

waiver remains experimental until differential-tested
```

---

## Wave 9 — LangGraph / LangChain Control Plane

Implement:

```text
routing

state synchronization

freshness checks

decision subgraphs

explanations

diagnostics

role/news structuring

human interrupts
```

Acceptance:

```text
LLM cannot override deterministic numerical results
```

---

## Wave 10 — Backtesting and Promotion

Implement:

```text
walk-forward forecast evaluation

calibration reports

simulated Draft leagues

weekly policy backtests

decision metrics

bootstrap promotion gates
```

Acceptance:

```text
production promotion requires OOS decision improvement
```

---

# 67. Immediate Live-Draft Success Criterion

Before deeper modeling sophistication, the repository must support this end-to-end path:

```text
1. ingest current real player pool

2. initialize a six-manager league

3. record an actual manager pick

4. update ownership

5. remove drafted player from available pool

6. increment state version

7. determine current and next picks

8. if it is our turn:
       generate legal candidates
       simulate opponent future picks
       estimate survival probabilities
       evaluate future roster states
       recommend best current action

9. display result in Streamlit

10. accept next actual pick

11. recompute immediately
```

A static ranking table does not satisfy this criterion.

---

# 68. Explicit Non-Goals for V1

Do not block the first usable version on:

```text
deep neural networks

Transformer player-form model

microservice decomposition

distributed simulation cluster

complex manager-specific behavioral model

fully reverse-engineered waiver internals

automated production model promotion
```

These may be added only after the deterministic vertical slice is stable.

---

# 69. Definition of Done

The project is not complete because files exist.

A production-capable component is done only when:

```text
implementation exists

types/contracts are explicit

tests exist

tests pass

invariants pass

state/version lineage is recorded

failure mode is explicit

no fake production data is substituted

interfaces are documented
```

For the full engine, the final required capabilities are:

```text
live snake draft

point-in-time projections

joint ScenarioCube

shared RosterValue

dynamic opponent-aware draft optimization

starting XI optimization

free agency

waivers

trades

redrafts

walk-forward backtesting

stateful LangGraph orchestration

reproducible recommendation lineage
```

---

# 70. Final System Principle

The system should always answer the following question:

> Given everything known at the decision cutoff, the exact current league state, the set of legal actions available now, and uncertainty over future football outcomes and other managers' actions, which current action maximizes our expected future league value?

That is the purpose of the engine.

Everything else in the codebase exists to make that answer accurate, reproducible, fast, and safe to use live.
