"""Live FPL Draft assistant (Streamlit).

Run: streamlit run app/streamlit_app.py
Requires `fplq ingest current` to have been run once (real official data).
Manual pick entry always works; the undocumented league API is optional and
its failure never breaks manual mode.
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
svc: DraftService = st.session_state.svc


def name_of(code: int) -> str:
    p = ctx.pool.get(code)
    return f"{p.web_name} ({p.position} {p.team})" if p else str(code)


# ---------------- sidebar: league setup + controls ----------------
with st.sidebar:
    st.header("League setup")
    mode = st.selectbox("League mode", ["CLASSIC", "H2H"])
    names = [st.text_input(f"Manager seat {i}", value=f"Manager {i}", key=f"mn{i}")
             for i in range(1, 7)]
    our_seat = st.number_input("Our seat", 1, 6, 1)
    if st.button("Initialize league", type="primary"):
        if JOURNAL.exists():
            JOURNAL.unlink()  # explicit re-init replaces the journal
        st.session_state.svc = _fresh_service()
        svc = st.session_state.svc
        specs = [{"manager_id": f"m{i+1}", "display_name": n, "draft_seat": i + 1}
                 for i, n in enumerate(names)]
        svc.init_league("live-league", specs, our_manager_id=f"m{int(our_seat)}",
                        mode=mode)
        st.rerun()

    st.divider()
    st.header("Sync")
    if st.button("Sync from Draft API"):
        st.warning("Draft league API sync unavailable/unconfirmed — manual "
                   "mode remains fully functional. Enter picks below.")
    st.caption("If API and manual state ever conflict, manual corrections win "
               "until you explicitly re-sync.")

try:
    ds = svc.state
except StateError:
    st.info("Initialize the league in the sidebar to start.")
    st.stop()

league = ds.league_state
disp = {m.manager_id: m.display_name for m in league.managers}

# ---------------- header ----------------
c1, c2, c3, c4 = st.columns(4)
on_clock = disp[ds.current_manager_id]
c1.metric("Current pick", f"#{ds.current_pick} (R{ds.current_round})")
c2.metric("On the clock", "YOUR PICK ✅" if svc.is_our_turn() else on_clock)
nxt = next_picks_for(ds, ds.our_manager_id, k=2)
c3.metric("Our next picks", ", ".join(f"#{p}" for p in nxt) or "done")
c4.metric("State version", f"v{league.state_version}")

if ctx.projection_mode == "FALLBACK_RANKING":
    st.warning("Projection mode: **FALLBACK_RANKING** — real official data "
               "(points-per-game, status, draft rank) but NOT calibrated xPts. "
               "Train models on real history to upgrade.")

# ---------------- pick entry ----------------
st.subheader("Record a pick")
pc1, pc2, pc3 = st.columns([3, 1, 1])
avail_sorted = sorted(ds.available_player_codes,
                      key=lambda c: -ctx.cube.mean_points(c))
with pc1:
    sel = st.selectbox(
        f"Player drafted by {on_clock} (pick #{ds.current_pick})",
        avail_sorted, format_func=name_of)
with pc2:
    if st.button("Draft Player", type="primary", use_container_width=True):
        try:
            svc.record_pick(ds.current_manager_id, sel)
            st.rerun()
        except StateError as exc:
            st.error(str(exc))
with pc3:
    if st.button("Undo last pick", use_container_width=True):
        try:
            svc.undo_last_pick()
            st.rerun()
        except StateError as exc:
            st.error(str(exc))

# ---------------- recommendation ----------------
if svc.is_our_turn() and not ds.draft_completed:
    st.subheader("Recommendation — YOUR PICK")
    with st.spinner("Simulating opponent picks and evaluating candidates…"):
        rec = svc.recommend()
    sel_code = int(rec.selected_candidate_id)
    st.success(f"**Draft {name_of(sel_code)}** — expected future roster value "
               f"{rec.explanation['selected_expected_future_value']:.1f}, "
               f"P(gone by next pick) "
               f"{100*rec.explanation['selected_p_gone_next_pick']:.0f}%")

    rows = []
    for i, ev in enumerate(rec.candidates, 1):
        p = ctx.pool[ev.player_code]
        rows.append({
            "Rank": i, "Player": p.web_name, "Pos": p.position, "Team": p.team,
            "RosterDelta": round(ev.current_roster_delta, 2),
            "Value 3GW": round(ctx.cube.mean_points(ev.player_code, 3), 1),
            "Value 6GW": round(ctx.cube.mean_points(ev.player_code, 6), 1),
            "Draft EV": round(ev.expected_future_roster_value, 1),
            "Gone By Next Pick": f"{100*ev.p_gone_next_pick:.0f}%",
            "Scarcity": round(ev.position_scarcity, 2),
            "Floor": round(ev.p10, 1), "Median": round(ev.p50, 1),
            "Ceiling": round(ev.p90, 1),
            "Draft Rank": ev.official_draft_rank,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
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
for col, m in zip(cols, league.managers):
    with col:
        tag = " (us)" if m.manager_id == ds.our_manager_id else ""
        st.markdown(f"**{m.display_name}{tag}**")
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
st.dataframe(adf, use_container_width=True, hide_index=True)
