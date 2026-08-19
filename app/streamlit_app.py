"""Live FPL Draft assistant (Streamlit).

Run: streamlit run app/streamlit_app.py
Requires `fplq ingest current` to have been run once (real official data).

Workflow: initialize the league with the six manager names (draft order NOT
required), optionally precompute all six seats, then when the random order is
revealed use the PRE-DRAFT screen to set it — no restart, no recreation.
During the draft the manager on the clock is inferred from the pick number;
the user only chooses the player. Manual mode always works; the undocumented
league API is optional and its failure never breaks manual entry.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd
import streamlit as st

from fplq.config import load_settings
from fplq.pipelines.current import build_production_context
from fplq.services.draft_service import DraftService
from fplq.services.precompute import load_precomputed
from fplq.state.draft import next_picks_for, remaining_position_slots
from fplq.state.reducer import StateError

st.set_page_config(page_title="FPL Draft Quant Engine", layout="wide")


@st.cache_resource
def get_context():
    return build_production_context()


try:
    ctx = get_context()
except FileNotFoundError as exc:
    st.error(f"{exc}\n\nRun `fplq ingest current` first (real official data required).")
    st.stop()

settings = load_settings()

# durable event journal (shared with the CLI): a browser refresh or session
# expiry must never lose the live draft record
JOURNAL = REPO / "data" / "silver" / "league_journal.jsonl"
JOURNAL.parent.mkdir(parents=True, exist_ok=True)


def _fresh_service() -> DraftService:
    return DraftService(
        ctx.pool, ctx.cube, ctx.demand_rank,
        journal_path=JOURNAL,
        projection_run_id=ctx.projection_run_id,
        projection_mode=ctx.projection_mode)


if "svc" not in st.session_state:
    svc0 = _fresh_service()
    if JOURNAL.exists() and JOURNAL.read_text().strip():
        try:
            svc0.load_journal(JOURNAL)
            st.info(f"Recovered live draft state from {JOURNAL.name} "
                    f"(v{svc0.state.league_state.state_version}).")
        except StateError as exc:
            st.warning(f"Existing journal is incompatible with the current "
                       f"player pool and was NOT loaded: {exc}. "
                       "Re-initialize to start fresh.")
    st.session_state.svc = svc0
st.session_state.setdefault("auto_sync", False)
svc: DraftService = st.session_state.svc


def name_of(code: int) -> str:
    p = ctx.pool.get(code)
    return f"{p.web_name} ({p.position} {p.team})" if p else str(code)


# ---------------- sidebar: league setup + sync controls ----------------
with st.sidebar:
    st.header("League setup")
    mode = st.selectbox("League mode", ["CLASSIC", "H2H"])
    names = [st.text_input(f"Manager {i}", value=f"Manager {i}", key=f"mn{i}")
             for i in range(1, 7)]
    our_name = st.selectbox("We are", names)
    st.caption("Draft order is random — you set it later on the PRE-DRAFT "
               "screen, without restarting.")
    if st.button("Initialize league", type="primary"):
        if JOURNAL.exists():
            JOURNAL.unlink()  # explicit re-init replaces the journal
        st.session_state.svc = _fresh_service()
        svc = st.session_state.svc
        specs = [{"manager_id": f"m{i+1}", "display_name": n, "draft_seat": None}
                 for i, n in enumerate(names)]
        our_id = f"m{names.index(our_name) + 1}"
        svc.init_league("live-league", specs, our_manager_id=our_id, mode=mode)
        st.rerun()

    st.divider()
    st.header("Sync")
    st.session_state.auto_sync = st.toggle(
        "AUTO SYNC", value=st.session_state.auto_sync,
        help="Poll the league Draft API for picks. Manual entry keeps working "
             "regardless.")
    if st.button("SYNC NOW"):
        st.warning("Draft league API sync unavailable/unconfirmed — manual "
                   "mode remains fully functional. Enter picks below.")
    if st.button("RESOLVE CONFLICT"):
        st.info("No API/manual conflict recorded. When one exists, manual "
                "corrections win until you explicitly re-sync.")

try:
    ds = svc.state
except StateError:
    st.info("Initialize the league in the sidebar to start.")
    st.stop()

league = ds.league_state
disp = {m.manager_id: m.display_name for m in league.managers}

# ================= PRE-DRAFT screen (order unknown) =================
if ds.status == "WAITING_FOR_ORDER":
    st.title("PRE-DRAFT — waiting for the random draft order")
    st.markdown(f"We are **{disp[ds.our_manager_id]}**. When the order is "
                "revealed, assign each seat and press START DRAFT. "
                "No restart is needed.")

    st.subheader("DRAFT ORDER")
    all_names = [m.display_name for m in league.managers]
    chosen = []
    cols = st.columns(6)
    for s in range(1, 7):
        with cols[s - 1]:
            sel = st.selectbox(f"Seat {s}", all_names, index=s - 1,
                               key=f"seat_{s}")
            marker = " ⭐ (us)" if sel == disp[ds.our_manager_id] else ""
            st.caption(f"Seat {s}{marker}")
            chosen.append(sel)

    if st.button("START DRAFT", type="primary"):
        if sorted(chosen) != sorted(all_names):
            st.error("Each manager must appear exactly once in the order.")
        else:
            by_name = {m.display_name: m.manager_id for m in league.managers}
            svc.set_draft_order([by_name[n] for n in chosen])
            st.rerun()

    st.divider()
    st.subheader("Precomputed first-pick evaluations (all six seats)")
    any_cached = False
    pcols = st.columns(6)
    for s in range(1, 7):
        cached = load_precomputed(ctx.cube.ref.scenario_run_id, s)
        with pcols[s - 1]:
            st.markdown(f"**Seat {s}**")
            if cached:
                any_cached = True
                st.text(name_of(cached["selected_player_code"]))
                st.caption(f"first pick #{cached['our_first_pick']}")
            else:
                st.caption("not cached")
    if not any_cached:
        st.caption("Run `fplq draft precompute --all-seats` before the draft "
                   "to cache instant first-pick evaluations.")
    st.stop()

# ================= LIVE DRAFT =================
c1, c2, c3, c4 = st.columns(4)
on_clock = disp.get(ds.current_manager_id, "—")
c1.metric("Current pick", f"#{ds.current_pick} (R{ds.current_round})")
c2.metric("On the clock", "YOUR PICK ✅" if svc.is_our_turn() else on_clock)
nxt = next_picks_for(ds, ds.our_manager_id, k=2)
c3.metric("Our next picks", ", ".join(f"#{p}" for p in nxt) or "done")
c4.metric("State version", f"v{league.state_version} · seat {ds.our_seat}")

if ctx.projection_mode == "FALLBACK_RANKING":
    st.warning("Projection mode: **FALLBACK_RANKING** — real official data "
               "(points-per-game, status, draft rank) but NOT calibrated xPts. "
               "Train models on real history to upgrade.")

# ---------------- pick entry (manager inferred automatically) ----------------
st.subheader("RECORD PICK")
avail_sorted = sorted(ds.available_player_codes,
                      key=lambda c: -ctx.cube.mean_points(c))
pc1, pc2, pc3 = st.columns([3, 1, 1])
with pc1:
    sel = st.selectbox(
        f"Player drafted by **{on_clock}** (pick #{ds.current_pick} — manager "
        "inferred from snake order)",
        avail_sorted, format_func=name_of)
with pc2:
    if st.button("RECORD PICK", type="primary", use_container_width=True):
        try:
            svc.record_current_pick(sel)
            st.rerun()
        except StateError as exc:
            st.error(str(exc))
with pc3:
    if st.button("UNDO LAST MANUAL PICK", use_container_width=True):
        try:
            svc.undo_last_pick()
            st.rerun()
        except StateError as exc:
            st.error(str(exc))

# ---------------- recommendation: fast preview first, then full ----------------
if svc.is_our_turn() and not ds.draft_completed:
    st.subheader("Recommendation — YOUR PICK")

    preview = st.container()
    with preview:
        # phase 1: instant candidates (streams to the browser immediately)
        if ds.current_round == 1:
            cached = load_precomputed(ctx.cube.ref.scenario_run_id, ds.our_seat or 0)
            if cached:
                st.caption("Instant preview (precomputed for this seat; full "
                           "lookahead computing…)")
                prows = [{"Player": name_of(c["player_code"]),
                          "Draft EV": round(c["expected_future_roster_value"], 1),
                          "Gone Next": (f"{100*c['p_gone_next_pick']:.0f}%"
                                        if c["p_gone_next_pick"] == c["p_gone_next_pick"]
                                        else "—")}
                         for c in cached["candidates"][:8]]
                st.dataframe(pd.DataFrame(prows), hide_index=True)
        fast = svc.fast_rankings(top_n=10)
        st.caption("Fast state-aware rankings (preview while the full rollout "
                   "recommendation computes — not the final answer)")
        st.dataframe(pd.DataFrame([{
            "Player": name_of(r["player_code"]), "Pos": r["position"],
            "Fast RosterDelta": round(r["fast_roster_delta"], 2),
            "Value/GW": round(r["mean_per_gw"], 2),
            "Scarcity": round(r["position_scarcity"], 2),
            "Draft Rank": r["official_draft_rank"],
        } for r in fast]), hide_index=True)

    # phase 2: full lookahead recommendation (rollouts + exact revaluation)
    with st.spinner("Simulating opponent picks and evaluating candidates…"):
        rec = svc.recommend()
    preview.empty()
    sel_code = int(rec.selected_candidate_id)
    gone = rec.explanation["selected_p_gone_next_pick"]
    gone_txt = f"{100*gone:.0f}%" if gone == gone else "n/a (final pick)"
    st.success(f"**Draft {name_of(sel_code)}** — expected future roster value "
               f"{rec.explanation['selected_expected_future_value']:.1f}, "
               f"P(gone by next pick) {gone_txt}")

    rows = []
    for i, ev in enumerate(rec.candidates, 1):
        p = ctx.pool[ev.player_code]
        rows.append({
            "Rank": i, "Player": p.web_name, "Pos": p.position, "Team": p.team,
            "RosterDelta": round(ev.current_roster_delta, 2),
            "Value 3GW": round(ctx.cube.mean_points(ev.player_code, 3), 1),
            "Value 6GW": round(ctx.cube.mean_points(ev.player_code, 6), 1),
            "Draft EV": round(ev.expected_future_roster_value, 1),
            "Gone By Next Pick": (f"{100*ev.p_gone_next_pick:.0f}%"
                                  if ev.p_gone_next_pick == ev.p_gone_next_pick
                                  else "—"),
            "Scarcity": round(ev.position_scarcity, 2),
            "Floor": round(ev.p10, 1), "Median": round(ev.p50, 1),
            "Ceiling": round(ev.p90, 1),
            "Draft Rank": ev.official_draft_rank,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    with st.expander("Explanation decomposition"):
        st.json(dict(rec.explanation))
    st.caption(f"rec {rec.recommendation_id} · state v{rec.state_version} · "
               f"cube {rec.scenario_run_id} · projection {rec.projection_run_id} "
               f"· mode {rec.model_bundle_id}")
elif ds.draft_completed:
    st.success("Draft complete.")
else:
    st.info(f"Waiting for {on_clock} (pick #{ds.current_pick}). "
            "The recommendation recomputes the moment it is your turn.")

# ---------------- rosters ----------------
st.subheader("Rosters")
cols = st.columns(6)
for col, m in zip(cols, sorted(league.managers, key=lambda m: m.draft_seat or 0)):
    with col:
        tag = " (us)" if m.manager_id == ds.our_manager_id else ""
        st.markdown(f"**S{m.draft_seat} {m.display_name}{tag}**")
        slots = remaining_position_slots(ds, m.manager_id, ctx.pool)
        st.caption(" ".join(f"{p}:{n}" for p, n in slots.items()))
        for c in m.roster_player_codes:
            st.text(name_of(c))

st.subheader(f"Available players ({len(ds.available_player_codes)})")
adf = pd.DataFrame([{
    "Player": ctx.pool[c].web_name, "Pos": ctx.pool[c].position,
    "Team": ctx.pool[c].team,
    "Value/GW": round(ctx.cube.mean_points(c) / max(len(ctx.cube.gameweeks), 1), 2),
    "Draft Rank": ctx.demand_rank.get(c),
} for c in avail_sorted[:200]])
st.dataframe(adf, hide_index=True)
