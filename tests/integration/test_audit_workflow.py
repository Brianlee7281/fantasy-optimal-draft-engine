"""Adversarial audit regressions for the live workflow (Streamlit + CLI).

Read-only audit: these tests assert the DESIRED behavior per BLUEPRINT
sections 38 (live state update loop), 46 (live draft application) and
67 (immediate live-draft success criterion). Tests that FAIL document
confirmed defects; passing tests clear the corresponding suspicion.

No production code is modified. Synthetic pool/cube only (never a
production path).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from fplq.domain.contracts import PlayerRef  # noqa: E402
from fplq.services.draft_service import DraftService  # noqa: E402
from fplq.state.reducer import StateError  # noqa: E402

# ---------------------------------------------------------------- fixtures

sys.path.insert(0, str(REPO / "tests"))
from conftest import POSITIONS_PER_TEAM  # noqa: E402,F401  (repo test conftest)
from simulation.conftest import make_projection_frame  # noqa: E402


def _pool() -> dict[int, PlayerRef]:
    pool: dict[int, PlayerRef] = {}
    code = 1000
    for t in range(8):
        team = f"T{t+1}"
        for pos, n in POSITIONS_PER_TEAM.items():
            for i in range(n):
                pool[code] = PlayerRef(player_code=code,
                                       web_name=f"{team}_{pos}{i+1}",
                                       position=pos, team=team)
                code += 1
    return pool


@pytest.fixture(scope="module")
def synth_ctx(tmp_path_factory):
    """Synthetic ProductionContext substitute (fast, deterministic)."""
    from fplq.pipelines.current import ProductionContext
    from fplq.simulation.scenario_cube import ScenarioCube, build_scenario_cube

    pool = _pool()
    frame = make_projection_frame(pool)
    ref = build_scenario_cube(frame, "audit-proj", n_sims=100, rng_seed=1,
                              out_dir=tmp_path_factory.mktemp("cube"))
    cube = ScenarioCube(ref)
    return ProductionContext(
        pool=pool, player_table=None,
        demand_rank={c: float(i + 1) for i, c in enumerate(sorted(pool))},
        cube=cube, projection_run_id="audit-proj",
        projection_mode="FALLBACK_RANKING")


SPECS = [{"manager_id": f"m{i}", "display_name": f"Manager {i}", "draft_seat": i}
         for i in range(1, 7)]


def _svc(ctx, journal: Path | None) -> DraftService:
    return DraftService(ctx.pool, ctx.cube, ctx.demand_rank,
                        journal_path=journal,
                        projection_run_id=ctx.projection_run_id,
                        projection_mode=ctx.projection_mode)


# ================================================================
# 1. Journal semantics across sequential CLI-style invocations
#    (BLUEPRINT 38: every real pick appended exactly once and
#    replayed identically; no double-append, no loss)
# ================================================================

class TestJournalCrossInvocation:
    def test_two_invocations_journal_exact_and_replay_identical(self, synth_ctx, tmp_path):
        journal = tmp_path / "journal.jsonl"
        codes = sorted(synth_ctx.pool)

        # invocation 1: init + pick (mirrors `league init` + `league draft-pick`)
        svc1 = _svc(synth_ctx, journal)
        svc1.init_league("L1", SPECS, our_manager_id="m1")
        svc1.record_pick("m1", codes[0])

        # invocation 2: fresh service, journal_path set in constructor,
        # load_journal replays (must NOT re-append), then a new pick appends
        svc2 = _svc(synth_ctx, journal)
        svc2.load_journal(journal)
        svc2.journal_path = journal
        svc2.record_pick("m2", codes[1])

        lines = [l for l in journal.read_text().splitlines() if l.strip()]
        assert len(lines) == 3, "journal must hold init + 2 picks exactly"
        types = [json.loads(l)["event_type"] for l in lines]
        assert types == ["LEAGUE_INITIALIZED", "DRAFT_PICKED", "DRAFT_PICKED"]

        # invocation 3: replay must reproduce the same state
        svc3 = _svc(synth_ctx, journal)
        ds3 = svc3.load_journal(journal)
        assert ds3.current_pick == 3
        assert ds3.league_state.state_version == svc2.state.league_state.state_version
        assert ds3.league_state.ownership == svc2.state.league_state.ownership

    def test_replay_handles_init_pick_revert(self, synth_ctx, tmp_path):
        journal = tmp_path / "j2.jsonl"
        codes = sorted(synth_ctx.pool)
        svc1 = _svc(synth_ctx, journal)
        svc1.init_league("L1", SPECS, our_manager_id="m1")
        svc1.record_pick("m1", codes[0])
        svc1.undo_last_pick()

        svc2 = _svc(synth_ctx, journal)
        ds = svc2.load_journal(journal)
        assert ds.current_pick == 1
        assert codes[0] in ds.available_player_codes
        assert len(journal.read_text().splitlines()) == 3

    def test_load_journal_bypasses_validator(self, synth_ctx, tmp_path):
        """_append validates via validate_league_state; _append_replay does not.
        A journal edited/corrupted out-of-band replays without the invariant
        check that live appends get. Documented asymmetry (low severity)."""
        import fplq.services.draft_service as m
        import inspect
        src = inspect.getsource(m.DraftService._append_replay)
        assert "validate_league_state" in src, (
            "replay path skips validate_league_state; live path does not "
            "(same event stream, weaker invariants on restart)")


# ================================================================
# 2. CLI error handling (BLUEPRINT 46: undo is a first-class control;
#    a user action must not produce a raw traceback)
# ================================================================

class TestCliErrorHandling:
    @pytest.fixture()
    def cli(self, synth_ctx, tmp_path, monkeypatch):
        import fplq.cli.main as cli_main
        import fplq.pipelines.current as cur
        journal = tmp_path / "cli_journal.jsonl"
        monkeypatch.setattr(cli_main, "JOURNAL", journal)
        monkeypatch.setattr(cur, "build_production_context",
                            lambda *a, **k: synth_ctx)
        from typer.testing import CliRunner
        return cli_main, CliRunner(), journal

    def test_undo_with_zero_picks_is_friendly_error(self, cli):
        cli_main, runner, journal = cli
        r = runner.invoke(cli_main.app, ["league", "init",
                                         "--managers", "a,b,c,d,e,f",
                                         "--our-seat", "1"])
        assert r.exit_code == 0, r.output
        r = runner.invoke(cli_main.app, ["league", "undo"])
        # DESIRED: clean error message, not an uncaught StateError traceback
        assert not isinstance(r.exception, StateError), (
            "`fplq league undo` with zero picks raises an uncaught "
            f"StateError traceback: {r.exception!r}")

    def test_pick_before_init_is_friendly_error(self, cli):
        cli_main, runner, journal = cli
        assert not journal.exists()
        r = runner.invoke(cli_main.app, ["league", "draft-pick", "1000"])
        assert not isinstance(r.exception, StateError), (
            "`fplq league draft-pick` before init raises uncaught StateError "
            f"(svc.state): {r.exception!r}")

    def test_pick_wrong_seat_player_gone_is_friendly(self, cli, synth_ctx):
        cli_main, runner, journal = cli
        codes = sorted(synth_ctx.pool)
        runner.invoke(cli_main.app, ["league", "init",
                                     "--managers", "a,b,c,d,e,f",
                                     "--our-seat", "1"])
        runner.invoke(cli_main.app, ["league", "draft-pick", str(codes[0])])
        # picking an already-owned player must be a friendly error
        r = runner.invoke(cli_main.app, ["league", "draft-pick", str(codes[0])])
        assert not isinstance(r.exception, StateError), (
            "duplicate pick raises uncaught StateError traceback in CLI: "
            f"{r.exception!r}")

    def test_empty_journal_file_is_friendly(self, cli):
        cli_main, runner, journal = cli
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text("")  # exists but empty -> load_journal raises
        r = runner.invoke(cli_main.app, ["recommend", "draft"])
        assert not isinstance(r.exception, StateError), (
            "empty journal file crashes every CLI command with "
            f"StateError('journal empty'): {r.exception!r}")


# ================================================================
# 3. CLI statefulness / artifact accumulation
#    (_service() rebuilds the full production context on EVERY command)
# ================================================================

class TestCliContextRebuild:
    @pytest.mark.skipif(
        not (REPO / "data" / "silver" / "players.parquet").exists(),
        reason="real silver table required")
    def test_build_production_context_is_pure_read(self):
        """DESIRED: loading context for a CLI command should not create new
        on-disk artifacts every invocation. ACTUAL: each call persists a new
        projection parquet+manifest and a new scenario-cube directory."""
        from fplq.pipelines.current import build_production_context
        pred = REPO / "data" / "predictions"
        sims = REPO / "artifacts" / "simulations"
        before_all_p = set(pred.glob("*")) if pred.exists() else set()
        before_all_s = set(sims.glob("*")) if sims.exists() else set()

        ctx1 = build_production_context()
        # content-addressed artifacts may materialize ONCE on first build;
        # a second identical build must create nothing new
        before_p = set(pred.glob("*")) if pred.exists() else set()
        before_s = set(sims.glob("*")) if sims.exists() else set()
        ctx2 = build_production_context()

        new_p = set(pred.glob("*")) - before_p
        new_s = set(sims.glob("*")) - before_s
        try:
            # cross-command lineage: same inputs must yield stable run ids
            assert ctx1.projection_run_id == ctx2.projection_run_id, (
                "projection_run_id changes on every CLI command: "
                f"{ctx1.projection_run_id} != {ctx2.projection_run_id}")
            assert ctx1.cube.ref.scenario_run_id == ctx2.cube.ref.scenario_run_id
            assert not new_p and not new_s, (
                f"2 context builds created {len(new_p)} prediction files and "
                f"{len(new_s)} cube dirs (unbounded disk growth per command)")
        finally:
            # clean up garbage this test itself created
            import shutil
            for f in set(pred.glob("*")) - before_all_p:
                f.unlink(missing_ok=True)
            for d in set(sims.glob("*")) - before_all_s:
                shutil.rmtree(d, ignore_errors=True)


# ================================================================
# 4. Streamlit app behavior (AppTest), BLUEPRINT 46 / 67
# ================================================================

class TestStreamlitApp:
    @pytest.fixture()
    def at(self, synth_ctx, monkeypatch):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        import fplq.pipelines.current as cur
        monkeypatch.setattr(cur, "build_production_context",
                            lambda *a, **k: synth_ctx)
        st.cache_resource.clear()
        at = AppTest.from_file(str(REPO / "app" / "streamlit_app.py"),
                               default_timeout=120)
        return at

    def _init(self, at, seat=2):
        """New flow: initialize (order unknown) -> PRE-DRAFT screen -> set the
        order so that WE end up at `seat` -> START DRAFT."""
        at.run()
        # sidebar selectboxes: [0]=league mode, [1]="We are"
        at.sidebar.selectbox[1].set_value(f"Manager {seat}")
        at.sidebar.button[0].click()  # Initialize league
        at.run()
        # PRE-DRAFT screen: default order is Manager 1..6 => Manager k at seat k
        start = [b for b in at.button if "START" in (b.label or "").upper()]
        assert start, "PRE-DRAFT screen must offer START DRAFT"
        start[0].click()
        at.run()
        return at

    def test_init_pick_undo_loop(self, at):
        """BLUEPRINT 67 steps 2-7 and 10-11 through the UI."""
        at = self._init(at, seat=2)
        assert not at.exception
        svc = at.session_state["svc"]
        assert svc.state.current_pick == 1

        # record the on-clock manager's pick via the Draft Player button
        at.button[0].click()  # Draft Player (first main-body button)
        at.run()
        assert not at.exception
        svc = at.session_state["svc"]
        assert svc.state.current_pick == 2, "pick must advance state"
        v_after_pick = svc.state.league_state.state_version

        at.button[1].click()  # Undo last pick
        at.run()
        assert not at.exception
        svc = at.session_state["svc"]
        assert svc.state.current_pick == 1
        assert svc.state.league_state.state_version > v_after_pick, (
            "undo must be a new versioned event, not a rollback")

    def test_undo_with_zero_picks_shows_error_not_crash(self, at):
        at = self._init(at, seat=2)
        at.button[1].click()  # Undo with no picks
        at.run()
        assert not at.exception, "undo must be caught, not crash the app"
        assert any("revert" in e.value.lower() or "no pick" in e.value.lower()
                   for e in at.error), "expected st.error for empty undo"

    def test_fallback_mode_never_labelled_xpts(self, at):
        """BLUEPRINT/projection contract: FALLBACK_RANKING is never labelled
        calibrated xPts. Check warning present and no xPts labels in UI."""
        at = self._init(at, seat=1)  # our turn immediately -> full rec table
        assert not at.exception
        assert any("FALLBACK_RANKING" in w.value for w in at.warning), (
            "fallback-mode warning banner missing")
        src = (REPO / "app" / "streamlit_app.py").read_text()
        assert "xPts" not in src.replace("NOT calibrated xPts", ""), (
            "UI labels a fallback ranking score as xPts")

    def test_reinitialize_discards_prior_picks_silently(self, at):
        """Clicking 'Initialize league' twice silently discards all recorded
        picks with no confirmation and no journal to recover from (the
        Streamlit DraftService has journal_path=None). Documents the risk."""
        at = self._init(at, seat=2)
        at.button[0].click()  # one real pick
        at.run()
        assert at.session_state["svc"].state.current_pick == 2
        svc_before = at.session_state["svc"]
        # (fixed) the app now keeps a durable journal, so re-init is
        # deliberate and recoverable state loss, not silent loss
        at.sidebar.button[0].click()  # re-initialize
        at.run()
        svc_after = at.session_state["svc"]
        assert svc_after is not svc_before
        # DESIRED for a live tool: durable event log (BLUEPRINT 38 append-only
        # journal is used by the CLI but not by the Streamlit app)
        assert svc_after.journal_path is not None, (
            "Streamlit service persists no journal: a browser refresh or "
            "double-init irreversibly loses the live draft record")
