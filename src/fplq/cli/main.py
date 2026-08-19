"""fplq CLI (Typer)."""
from __future__ import annotations

import json
from pathlib import Path

import typer

from fplq.config import DATA_DIR, load_settings

app = typer.Typer(help="FPL Draft quant engine", no_args_is_help=True)
ingest_app = typer.Typer(no_args_is_help=True)
features_app = typer.Typer(no_args_is_help=True)
models_app = typer.Typer(no_args_is_help=True)
league_app = typer.Typer(no_args_is_help=True)
recommend_app = typer.Typer(no_args_is_help=True)
app.add_typer(ingest_app, name="ingest")
app.add_typer(features_app, name="features")
app.add_typer(models_app, name="models")
app.add_typer(league_app, name="league")
app.add_typer(recommend_app, name="recommend")
draft_app = typer.Typer(no_args_is_help=True)
app.add_typer(draft_app, name="draft")

JOURNAL = DATA_DIR / "silver" / "league_journal.jsonl"


def _service():
    import fplq.pipelines.current as pipeline
    from fplq.services.draft_service import DraftService

    ctx = pipeline.build_production_context()
    svc = DraftService(ctx.pool, ctx.cube, ctx.demand_rank,
                       journal_path=JOURNAL,
                       projection_run_id=ctx.projection_run_id,
                       projection_mode=ctx.projection_mode)
    # a 0-byte/whitespace journal is treated as "no league yet", not a crash
    if JOURNAL.exists() and JOURNAL.read_text().strip():
        svc.load_journal(JOURNAL)
    return svc, ctx


def _fail(exc: Exception) -> None:
    typer.echo(f"ERROR: {exc}", err=True)
    raise typer.Exit(1)


@ingest_app.command("current")
def ingest_current_cmd():
    """Fetch real official FPL + Draft bootstrap and build the silver table."""
    from fplq.pipelines.current import ingest_current
    path = ingest_current()
    typer.echo(f"silver player table written: {path}")


@ingest_app.command("history")
def ingest_history_cmd():
    """Historical ingestion (not yet wired to a confirmed real source)."""
    typer.echo(
        "ERROR: no confirmed real historical source is configured. "
        "Historical training data cannot be fabricated; wire a real source "
        "in config/settings.yaml first.", err=True)
    raise typer.Exit(1)


@features_app.command("build")
def features_build_cmd():
    """Build PIT features (requires historical warehouse)."""
    typer.echo("ERROR: requires historical warehouse (run `fplq ingest history` "
               "against a real source first).", err=True)
    raise typer.Exit(1)


@models_app.command("train")
def models_train_cmd():
    """Train minutes/xPts models on real PIT features. Fails explicitly."""
    from fplq.models.minutes import (TrainerUnavailable,
                                     TrainingDataUnavailable,
                                     train_minutes_models)
    try:
        bundle = train_minutes_models()
        typer.echo(f"trained bundle {bundle.model_bundle_id}")
    except (TrainingDataUnavailable, TrainerUnavailable) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(1)


@app.command("project")
def project_cmd():
    """Build the current projection run + ScenarioCube (FALLBACK if untrained)."""
    from fplq.pipelines.current import build_production_context
    ctx = build_production_context()
    typer.echo(f"projection_run_id: {ctx.projection_run_id}")
    typer.echo(f"mode: {ctx.projection_mode} (calibrated={ctx.cube.ref.calibrated})")
    typer.echo(f"scenario_run_id: {ctx.cube.ref.scenario_run_id}")


@league_app.command("init")
def league_init_cmd(
    league_id: str = typer.Option("league-1"),
    managers: str = typer.Option(..., help="comma-separated six names"),
    our_manager: str = typer.Option(None, help="which of the six names is us "
                                               "(required when seat unknown)"),
    our_seat: int = typer.Option(None, min=1, max=6,
                                 help="omit if the random order is not yet known"),
    mode: str = typer.Option("CLASSIC"),
):
    names = [n.strip() for n in managers.split(",")]
    if len(names) != 6:
        typer.echo("ERROR: exactly six manager names required", err=True)
        raise typer.Exit(1)
    if our_manager is None:
        if our_seat is None:
            typer.echo("ERROR: provide --our-manager (seat unknown) or "
                       "--our-seat", err=True)
            raise typer.Exit(1)
        our_manager = names[our_seat - 1]
    if our_manager not in names:
        typer.echo(f"ERROR: our-manager {our_manager!r} not among the six names",
                   err=True)
        raise typer.Exit(1)
    if JOURNAL.exists():
        JOURNAL.unlink()
    svc, _ = _service()
    our_idx = names.index(our_manager)
    seats_known = our_seat is not None
    specs = [{"manager_id": f"m{i+1}", "display_name": n,
              "draft_seat": (i + 1) if seats_known else None}
             for i, n in enumerate(names)]
    our_id = f"m{our_seat}" if seats_known else f"m{our_idx + 1}"
    if seats_known and names[our_seat - 1] != our_manager:
        # names given in seat order when seats are known
        typer.echo("ERROR: with --our-seat, list names in seat order and make "
                   "sure our-manager sits at that seat", err=True)
        raise typer.Exit(1)
    ds = svc.init_league(league_id, specs, our_manager_id=our_id, mode=mode)
    if ds.status == "WAITING_FOR_ORDER":
        typer.echo("league initialized; draft order UNKNOWN — run "
                   "`fplq league set-order` when the random order is revealed")
    else:
        typer.echo(f"league initialized; on the clock: {ds.current_manager_id} (pick 1)")


@league_app.command("set-order")
def league_set_order_cmd(
    order: str = typer.Option(..., help="comma-separated six manager NAMES in "
                                        "revealed seat order (seat 1 first)"),
):
    """Set the randomly revealed draft order. No restart needed."""
    from fplq.state.reducer import StateError
    svc, ctx = _service()
    try:
        ds = svc.state
    except StateError as exc:
        _fail(exc)
    names = [n.strip() for n in order.split(",")]
    by_name = {m.display_name: m.manager_id for m in ds.league_state.managers}
    unknown = [n for n in names if n not in by_name]
    if unknown or len(names) != len(by_name):
        typer.echo(f"ERROR: order must list all six manager names exactly once "
                   f"(unknown: {unknown})", err=True)
        raise typer.Exit(1)
    try:
        ds = svc.set_draft_order([by_name[n] for n in names])
    except StateError as exc:
        _fail(exc)
    typer.echo(f"draft order set; our seat = {ds.our_seat}; "
               f"on the clock: {ds.current_manager_id} (pick {ds.current_pick})")


@league_app.command("draft-pick")
def league_pick_cmd(player: str = typer.Argument(..., help="player_code or web_name")):
    from fplq.state.reducer import StateError
    svc, ctx = _service()
    try:
        ds = svc.state
    except StateError as exc:
        _fail(exc)
    try:
        code = int(player)
    except ValueError:
        matches = [c for c, p in ctx.pool.items()
                   if p.web_name.lower() == player.lower()]
        if len(matches) != 1:
            typer.echo(f"ERROR: name {player!r} matched {len(matches)} players; "
                       "use player_code", err=True)
            raise typer.Exit(1)
        code = matches[0]
    # manager on the clock is inferred from pick number + draft order;
    # the user only chooses the player
    mid = ds.current_manager_id
    try:
        ds = svc.record_current_pick(code)
    except StateError as exc:
        _fail(exc)
    p = ctx.pool[code]
    typer.echo(f"pick {ds.current_pick - 1}: {mid} -> {p.web_name} ({p.position} {p.team})")
    typer.echo(f"next on the clock: {ds.current_manager_id} "
               f"(state v{ds.league_state.state_version})")


@league_app.command("undo")
def league_undo_cmd():
    from fplq.state.reducer import StateError
    svc, _ = _service()
    try:
        ds = svc.undo_last_pick()
    except StateError as exc:
        _fail(exc)
    typer.echo(f"reverted; current pick {ds.current_pick}, "
               f"on the clock {ds.current_manager_id}")


@recommend_app.command("draft")
def recommend_draft_cmd():
    from fplq.state.reducer import StateError
    svc, ctx = _service()
    try:
        if not svc.is_our_turn():
            ds = svc.state
            typer.echo(f"not our turn (pick {ds.current_pick} belongs to "
                       f"{ds.current_manager_id})")
            raise typer.Exit(0)
        rec = svc.recommend()
    except StateError as exc:
        _fail(exc)
    typer.echo(f"state v{rec.state_version}  cube {rec.scenario_run_id}  "
               f"mode {rec.model_bundle_id}")
    typer.echo(f"{'rk':>2} {'player':<18} {'pos':<4} {'team':<5} "
               f"{'EV':>8} {'delta':>7} {'gone%':>6} {'p10':>7} {'p90':>7}")
    for i, ev in enumerate(rec.candidates[:10], 1):
        p = ctx.pool[ev.player_code]
        mark = "*" if str(ev.player_code) == rec.selected_candidate_id else " "
        typer.echo(f"{i:>2}{mark}{p.web_name:<18}{p.position:<4}{p.team:<5} "
                   f"{ev.expected_future_roster_value:>8.1f} "
                   f"{ev.current_roster_delta:>7.2f} "
                   f"{100*ev.p_gone_next_pick:>5.0f}% "
                   f"{ev.p10:>7.1f} {ev.p90:>7.1f}")


@recommend_app.command("lineup")
def recommend_lineup_cmd(manager: str = typer.Option("us", help="manager_id or 'us'")):
    from fplq.optimize.lineup import optimize_lineup
    from fplq.state.reducer import StateError
    svc, ctx = _service()
    try:
        ds = svc.state
    except StateError as exc:
        _fail(exc)
    mid = ds.our_manager_id if manager == "us" else manager
    roster = list(ds.league_state.manager(mid).roster_player_codes)
    if not roster:
        typer.echo("roster empty")
        raise typer.Exit(0)
    result = optimize_lineup(roster, ctx.cube, ctx.pool)
    typer.echo(f"formation {result['formation']}  "
               f"E[pts] {result['expected_points']:.1f} "
               f"(mode: {ctx.projection_mode})")
    for c in result["starters"]:
        p = ctx.pool[c]
        typer.echo(f"  {p.position:<4}{p.web_name:<18}{result['player_means'][c]:.1f}")


@recommend_app.command("fa")
def recommend_fa_cmd():
    from fplq.optimize.lineup import recommend_free_agents
    from fplq.state.reducer import StateError
    svc, ctx = _service()
    try:
        ds = svc.state
    except StateError as exc:
        _fail(exc)
    roster = list(ds.league_state.manager(ds.our_manager_id).roster_player_codes)
    swaps = recommend_free_agents(roster, list(ds.available_player_codes),
                                  ctx.cube, ctx.pool,
                                  state_version=ds.league_state.state_version)
    if not swaps:
        typer.echo("NO MOVE: no positive-value free-agent swap found")
    for s in swaps:
        typer.echo(f"OUT {ctx.pool[s['out']].web_name:<18} -> "
                   f"IN {ctx.pool[s['in']].web_name:<18} "
                   f"delta {s['delta']:+.2f} ({s['position']})")


@draft_app.command("precompute")
def draft_precompute_cmd(
    all_seats: bool = typer.Option(False, "--all-seats",
                                   help="precompute first-pick evaluations "
                                        "for every possible seat 1-6"),
):
    """Pre-draft: cache initial candidate evaluations before the random
    order is revealed."""
    if not all_seats:
        typer.echo("ERROR: pass --all-seats (per-seat selection not yet "
                   "supported)", err=True)
        raise typer.Exit(1)
    import fplq.pipelines.current as pipeline
    from fplq.services.precompute import precompute_all_seats

    ctx = pipeline.build_production_context()
    typer.echo(f"precomputing 6 seats against cube {ctx.cube.ref.scenario_run_id} "
               f"(mode {ctx.projection_mode})…")
    payload = precompute_all_seats(ctx.pool, ctx.cube, ctx.demand_rank)
    for seat in range(1, 7):
        e = payload["seats"][f"seat_{seat}"]
        p = ctx.pool[e["selected_player_code"]]
        typer.echo(f"  seat {seat} (first pick #{e['our_first_pick']}): "
                   f"{p.web_name} ({p.position} {p.team})")
    typer.echo("cached; the live app serves these instantly at your first pick")


@recommend_app.command("waiver")
def recommend_waiver_cmd():
    typer.echo("EXPERIMENTAL: waiver optimizer not yet differential-tested "
               "against real league processing; refusing to advise.", err=True)
    raise typer.Exit(1)


@recommend_app.command("trades")
def recommend_trades_cmd():
    typer.echo("trade scanner not yet implemented (Wave 8)", err=True)
    raise typer.Exit(1)


if __name__ == "__main__":
    app()
