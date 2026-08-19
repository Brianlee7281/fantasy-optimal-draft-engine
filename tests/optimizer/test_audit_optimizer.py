"""Adversarial audit regression tests for the draft optimizer mathematics.

These tests document violations of docs/BLUEPRINT.md sections 32 and 37.
They are EXPECTED TO FAIL against the current implementation of
src/fplq/optimize/draft_optimizer.py — they assert the *correct* behavior.

Issue A (37.5 survival semantics): the survival rollout simulates a generic
greedy pick for US at the current pick and then computes
``taken_before_next = avail0 - sim_avail``, which includes our own simulated
pick.  When our simulated generic pick equals candidate c, c is counted as
"gone" in every rollout regardless of opponent behavior, so
P(gone next pick) is biased to 1.0 for the very best candidate.  The crisp
repro below places us at the snake turn (picks 6 and 7 back-to-back): zero
opponents pick between our two picks, so the true P(gone by next own pick)
is exactly 0 for every candidate, yet the engine reports 1.0 for the greedy
candidate.  The same contamination (generic pick + follow pick) also biases
p_available_two_own_picks_later downward.

Issue B (37.5): when we have a next own pick but no second own pick
(second_own is None), taken_before_second is left empty and
p_available_two_own_picks_later is reported as a confident 1.0 ("certain to
survive") for every candidate — including candidates that are near-certain
to be drafted.  1.0 is a semantically meaningful probability claim; an
undefined quantity must not be reported as certainty.

Issue C (37.5): on our final pick (next_own is None) the rollout values are
n_roll copies of the same constant fast value, so p10 == p50 == p90 with
zero variance, and P(available next pick) is again reported as 1.0 even
though "next pick" does not exist.
"""
import numpy as np
import pytest

from fplq.config import load_settings
from fplq.optimize.draft_optimizer import FastValuer, _best_greedy_pick
from fplq.optimize.opponent_model import demand_prior
from fplq.services.draft_service import DraftService
from fplq.state.draft import legal_candidates, next_picks_for

pytest_plugins = ["tests.simulation.conftest"]

MANAGERS = [{"manager_id": f"m{i}", "display_name": f"M{i}", "draft_seat": i}
            for i in range(1, 7)]


def fast_settings():
    s = dict(load_settings())
    return {**s, "draft": {**s["draft"], "rollouts_per_candidate": 20,
                           "candidate_pool_size": 10, "exact_reval_top_k": 3}}


def make_service(player_pool, cube, our_id="m1"):
    demand = demand_prior(list(player_pool),
                          {c: None for c in player_pool},
                          {c: cube.mean_points(c) for c in player_pool})
    svc = DraftService(player_pool, cube, demand, settings=fast_settings())
    svc.init_league("L1", MANAGERS, our_manager_id=our_id)
    return svc


def advance_to_our_turn(svc):
    """Record arbitrary legal picks for whoever is on the clock until us."""
    while not svc.is_our_turn():
        ds = svc.state
        mid = ds.current_manager_id
        cand = legal_candidates(ds, mid, svc.pool)
        svc.record_pick(mid, cand[0])


def test_survival_not_contaminated_by_our_own_simulated_pick(player_pool, cube):
    """Issue A: at the snake turn (our picks 6 and 7 are consecutive) no
    opponent picks between them, so P(gone by next own pick) must be 0 for
    every candidate.  The engine counts our own simulated generic pick as
    'taken' and reports p_gone_next_pick == 1.0 for the greedy candidate."""
    svc = make_service(player_pool, cube, our_id="m6")
    advance_to_our_turn(svc)              # picks 1-5 by m1..m5
    ds = svc.state
    assert ds.current_pick == 6
    assert next_picks_for(ds, "m6", k=2)[:2] == [6, 7]  # back-to-back

    s = svc.settings["valuation"]
    fast = FastValuer.from_cube(cube, player_pool, s["horizon_gws"], s["gamma"])
    generic = _best_greedy_pick(set(ds.available_player_codes),
                                list(ds.league_state.manager("m6").roster_player_codes),
                                player_pool, fast)

    rec = svc.recommend()
    by_code = {e.player_code: e for e in rec.candidates}
    assert generic in by_code, "greedy generic pick should be a top candidate"

    # Zero opponents pick before our next own pick: every candidate must
    # survive with probability 1.  FAILS: the greedy candidate is reported
    # gone with probability 1.0 because our own simulated pick is counted.
    for ev in rec.candidates:
        assert ev.p_gone_next_pick == pytest.approx(0.0), (
            f"candidate {ev.player_code} reported p_gone_next_pick="
            f"{ev.p_gone_next_pick} although no opponent picks before our "
            f"next own pick (generic greedy pick was {generic})")


def test_p_available_two_picks_later_not_certain_when_undefined(player_pool, cube):
    """Issue B: at our 14th pick there is a next own pick but no second own
    pick.  The engine reports p_available_two_own_picks_later == 1.0 for
    every candidate — a confident survival claim about a pick that does not
    exist.  It must not be reported as certainty for players that are
    near-certain to be drafted."""
    svc = make_service(player_pool, cube, our_id="m1")
    # advance to our round-14 pick (overall pick 84 for seat 1 in a
    # 6-manager snake), recording arbitrary legal picks for everyone
    while True:
        ds = svc.state
        if ds.current_pick == 84 and svc.is_our_turn():
            break
        mid = ds.current_manager_id
        cand = legal_candidates(ds, mid, svc.pool)
        svc.record_pick(mid, cand[0])

    picks = next_picks_for(svc.state, "m1", k=3)
    assert len(picks) == 2, "we must have exactly one future own pick"

    rec = svc.recommend()
    vals = [e.p_available_two_own_picks_later for e in rec.candidates]
    # FAILS: every candidate reports exactly 1.0 (certain survival) for a
    # nonexistent second future pick.
    assert not all(v == 1.0 for v in vals), (
        "p_available_two_own_picks_later is a uniform confident 1.0 even "
        "though no second own pick exists (should be undefined/NaN, not a "
        "certainty claim)")


def test_last_pick_quantiles_and_survival_degenerate(player_pool, cube):
    """Issue C: on our final pick (round 15, next_own is None) rollout
    values are a constant, so p10 == p90 exactly, and p_available_next_pick
    is again a confident 1.0 for a nonexistent next pick.  This test
    documents (and pins) the degenerate outputs; the p_gone assertion FAILS
    for the same reason as Issue B."""
    svc = make_service(player_pool, cube, our_id="m1")
    while True:
        ds = svc.state
        if svc.is_our_turn() and next_picks_for(ds, "m1", k=2) == [ds.current_pick]:
            break
        mid = ds.current_manager_id
        cand = legal_candidates(ds, mid, svc.pool)
        svc.record_pick(mid, cand[0])

    rec = svc.recommend()
    for ev in rec.candidates:
        # documented degeneracy: zero-variance rollout distribution
        assert ev.p10 == ev.p50 == ev.p90
    vals = [e.p_available_next_pick for e in rec.candidates]
    # FAILS: reports certain availability at a pick that does not exist
    assert not all(v == 1.0 for v in vals), (
        "p_available_next_pick is a uniform confident 1.0 on our final "
        "pick, where no next own pick exists")
