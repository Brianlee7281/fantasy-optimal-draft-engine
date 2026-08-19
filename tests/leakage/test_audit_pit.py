"""Adversarial PIT-leakage audit regression tests (2026-08-18 audit).

Each test encodes an invariant from docs/BLUEPRINT.md sections 5.4 / 12 that
the current code violates (or fails to enforce safely). These tests are
EXPECTED TO FAIL until the underlying issues are fixed. Do not delete on
failure — fix the production code instead.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from fplq.features.pit import (
    LeakageError,
    TargetRow,
    assert_point_in_time,
    build_player_features,
    filter_point_in_time,
)
from fplq.ingest.snapshots import SnapshotStore

UTC = timezone.utc
CUTOFF = datetime(2026, 8, 18, 20, 0, tzinfo=UTC)
TARGET_KO = datetime(2026, 8, 19, 15, 0, tzinfo=UTC)
EMPTY = pd.DataFrame({"available_at_utc": pd.Series([], dtype="datetime64[ns, UTC]")})


def aware_row(day, **kw):
    r = {
        "kickoff_time": datetime(2026, 8, day, 15, 0, tzinfo=UTC),
        "available_at_utc": datetime(2026, 8, day, 18, 0, tzinfo=UTC),
    }
    r.update(kw)
    return r


# --- Issue 1: naive cutoff makes the PIT guards crash with TypeError -------
# BLUEPRINT 12.2: "source.available_at_utc < target.decision_cutoff" must be
# enforceable for every decision cutoff. A naive cutoff must either be
# rejected as a LeakageError or interpreted deterministically as UTC — a bare
# pandas TypeError is neither, and any caller catching broad exceptions around
# the guard loses the protection entirely.

def test_filter_handles_naive_cutoff_without_typeerror():
    h = pd.DataFrame([aware_row(25)])  # after cutoff either way
    try:
        out = filter_point_in_time(h, datetime(2026, 8, 18, 20, 0))  # naive
    except LeakageError:
        return  # explicit rejection is acceptable
    assert len(out) == 0


def test_assert_handles_naive_cutoff_without_typeerror():
    h = pd.DataFrame([aware_row(25)])
    with pytest.raises(LeakageError):
        assert_point_in_time(h, datetime(2026, 8, 18, 20, 0))  # naive


def test_filter_handles_naive_target_kickoff_without_typeerror():
    h = pd.DataFrame([aware_row(10)])
    try:
        out = filter_point_in_time(h, CUTOFF, datetime(2026, 8, 19, 15, 0))
    except LeakageError:
        return
    assert len(out) == 1


# --- Issue 2: SnapshotStore accepts naive available_at_utc -----------------
# BLUEPRINT 5.4 / 12.2: available_at is the load-bearing timestamp for every
# downstream PIT proof. pit.py interprets naive values as UTC
# (pd.to_datetime(..., utc=True)); a snapshot stamped in a timezone behind
# UTC (e.g. US Eastern) therefore appears available HOURS EARLIER than it
# truly was — direct leakage. The store must reject or normalize naive input.

def test_snapshot_store_rejects_or_normalizes_naive_available_at(tmp_path):
    store = SnapshotStore(root=tmp_path)
    naive = datetime(2026, 8, 18, 16, 0)  # 16:00 US Eastern == 20:00 UTC
    try:
        meta = store.save({"x": 1}, source="s", endpoint="e",
                          season="2026/27", available_at_utc=naive)
    except (ValueError, LeakageError):
        return  # rejection is acceptable
    parsed = datetime.fromisoformat(meta.available_at_utc)
    assert parsed.tzinfo is not None, (
        "available_at_utc persisted without an offset; pit.py will read it "
        "as UTC and admit the row up to several hours early"
    )


def test_naive_available_at_stamp_leaks_through_filter():
    # The end-to-end consequence: a row genuinely available at 20:30 UTC,
    # stamped naive in US Eastern local time ('16:30'), sails through a
    # 20:00 UTC cutoff.
    h = pd.DataFrame([{"available_at_utc": "2026-08-18T16:30:00"}])
    kept = filter_point_in_time(h, CUTOFF)
    assert len(kept) == 0, "naive local timestamp admitted past the cutoff"


# --- Issue 3: team history is never sorted before rolling features ---------
# BLUEPRINT 12.4: last_1 / ewm_hl_* are defined over chronologically ordered
# history ("oldest -> newest", per rolling_features' own contract). pit.py
# sorts appearance and squad histories by kickoff_time but passes team
# history through unsorted, so team_xg_last_1 / ewm values depend on the
# arbitrary row order of the input frame.

def test_team_history_row_order_does_not_change_features():
    rows = [aware_row(5, team_xg=1.0), aware_row(10, team_xg=2.0),
            aware_row(15, team_xg=3.0)]
    target = TargetRow(1, 99, 1, "DRAFT", CUTOFF)
    a = build_player_features(target, EMPTY, EMPTY, pd.DataFrame(rows), TARGET_KO)
    b = build_player_features(target, EMPTY, EMPTY,
                              pd.DataFrame([rows[2], rows[0], rows[1]]), TARGET_KO)
    assert a == b
    assert a["team_xg_last_1"] == 3.0


# --- Issue 4: assert_point_in_time silently passes NaT availability --------
# BLUEPRINT 12.2: every feature source MUST satisfy the availability rule.
# A row whose available_at_utc is null cannot be proven point-in-time safe,
# yet NaT >= cutoff is False so the "hard guard" waves it through.

def test_assert_rejects_unknown_availability():
    h = pd.DataFrame([{"available_at_utc": None, "x": 1}])
    with pytest.raises(LeakageError):
        assert_point_in_time(h, CUTOFF)


# --- Issue 5: missing available_at column raises KeyError, not LeakageError -
# assert_point_in_time is documented as the hard guard; filter_point_in_time
# raises LeakageError for the missing column but the assert raises a bare
# KeyError, so callers catching LeakageError miss it.

def test_assert_missing_column_is_leakage_error():
    with pytest.raises(LeakageError):
        assert_point_in_time(pd.DataFrame([{"x": 1}]), CUTOFF)


# --- Issue 6: kickoff rule silently skipped when column absent -------------
# BLUEPRINT 12.2: historical match statistics must also satisfy
# kickoff_time < target kickoff. When target_kickoff is supplied but the
# frame has no kickoff_time column, the rule is silently dropped, letting an
# early-stamped same-GW later match leak in. The guard should refuse to
# certify match history it cannot prove.

def test_kickoff_rule_not_silently_skipped():
    h = pd.DataFrame([{  # match after the target fixture, stamped early
        "available_at_utc": datetime(2026, 8, 12, tzinfo=UTC),
    }])
    try:
        out = filter_point_in_time(h, CUTOFF, TARGET_KO)
    except LeakageError:
        return
    assert len(out) == 0, (
        "row without kickoff_time was admitted despite target_kickoff filter "
        "being requested"
    )
