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
    managers: str = typer.Option(..., help="comma-separated six names, seat order"),
    our_seat: int = typer.Option(..., min=1, max=6),
    mode: str = typer.Option("CLASSIC"),
):
    names = [n.strip() for n in managers.split(",")]
    if len(names) != 6:
        typer.echo("ERROR: exactly six manager names required", err=True)
        raise typer.Exit(1)
    if JOURNAL.exists():
        JOURNAL.unlink()
    svc, _ = _service()
    specs = [{"manager_id": f"m{i+1}", "display_name": n, "draft_seat": i + 1}
             for i, n in enumerate(names)]
    ds = svc.init_league(league_id, specs, our_manager_id=f"m{our_seat}", mode=mode)
    typer.echo(f"league initialized; on the clock: {ds.current_manager_id} (pick 1)")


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
    mid = ds.current_manager_id
    try:
        ds = svc.record_pick(mid, code)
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
