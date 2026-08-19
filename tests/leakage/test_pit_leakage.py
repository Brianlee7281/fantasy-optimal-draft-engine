"""Aggressive point-in-time leakage tests (BLUEPRINT 64.2)."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from fplq.features.pit import (
    LeakageError,
    TargetRow,
    assert_point_in_time,
    bayesian_shrunk_rate,
    build_player_features,
    ewm_alpha,
    filter_point_in_time,
    rolling_features,
)

UTC = timezone.utc
CUTOFF = datetime(2026, 8, 18, 20, 0, tzinfo=UTC)


def hist(rows):
    return pd.DataFrame(rows)


def match_row(day, minutes=90, xg=0.5, xa=0.2, shots=3, points=6, started=1,
              status="a", avail_day=None):
    ko = datetime(2026, 8, day, 15, 0, tzinfo=UTC)
    return {
        "kickoff_time": ko,
        "available_at_utc": datetime(2026, 8, avail_day or day, 18, 0, tzinfo=UTC),
        "minutes": minutes, "xg": xg, "xa": xa, "shots": shots,
        "points": points, "started": started, "status": status,
    }


def test_future_row_excluded():
    h = hist([match_row(10), match_row(25)])  # 25th is after cutoff
    out = filter_point_in_time(h, CUTOFF)
    assert len(out) == 1
    assert out.iloc[0]["kickoff_time"].day == 10


def test_row_available_exactly_at_cutoff_excluded():
    h = hist([{"available_at_utc": CUTOFF, "x": 1}])
    assert len(filter_point_in_time(h, CUTOFF)) == 0


def test_missing_available_at_raises():
    with pytest.raises(LeakageError):
        filter_point_in_time(hist([{"x": 1}]), CUTOFF)


def test_assert_point_in_time_raises_on_leak():
    h = hist([match_row(25)])
    with pytest.raises(LeakageError):
        assert_point_in_time(h, CUTOFF)


def test_future_injury_status_never_enters_earlier_feature():
    """A deliberate future injury row must not affect the pre-cutoff feature."""
    clean = [match_row(d, status="a") for d in (5, 10, 15)]
    future_injury = match_row(25, status="i", minutes=0, started=0, avail_day=25)

    target = TargetRow(1, 99, 1, "DRAFT", CUTOFF)
    kickoff = datetime(2026, 8, 19, 15, 0, tzinfo=UTC)
    f_clean = build_player_features(target, hist(clean), hist(clean), hist(clean), kickoff)
    f_poisoned = build_player_features(
        target, hist(clean + [future_injury]), hist(clean + [future_injury]),
        hist(clean + [future_injury]), kickoff)
    assert f_clean == f_poisoned
    assert f_poisoned["status_latest"] == "a"


def test_finalized_future_points_excluded():
    past = [match_row(d, points=2) for d in (5, 10)]
    future_haul = match_row(24, points=20)
    target = TargetRow(1, 99, 1, "DRAFT", CUTOFF)
    ko = datetime(2026, 8, 19, 15, 0, tzinfo=UTC)
    a = build_player_features(target, hist(past), hist(past), hist(past), ko)
    b = build_player_features(target, hist(past + [future_haul]),
                              hist(past + [future_haul]), hist(past + [future_haul]), ko)
    assert a["points90_season_mean"] == b["points90_season_mean"]


def test_same_day_match_before_target_kickoff_only():
    # match kicking off after the target fixture must be excluded even if
    # available_at was (wrongly) stamped early
    early = match_row(10)
    late_same_gw = match_row(19)
    late_same_gw["available_at_utc"] = datetime(2026, 8, 12, tzinfo=UTC)
    target_ko = datetime(2026, 8, 19, 12, 0, tzinfo=UTC)
    out = filter_point_in_time(hist([early, late_same_gw]),
                               datetime(2026, 8, 19, 11, 0, tzinfo=UTC), target_ko)
    assert len(out) == 1


def test_rolling_windows_and_ewma():
    vals = [1.0, 2.0, 3.0, 4.0]
    f = rolling_features(vals, "v")
    assert f["v_last_1"] == 4.0
    assert f["v_mean_3"] == 3.0
    assert f["v_season_mean"] == 2.5
    a = ewm_alpha(3)
    assert 0 < a < 1
    # ewm weights recent more heavily than the plain mean
    assert f["v_ewm_hl_3"] > f["v_season_mean"]


def test_shrinkage_limits():
    # no observation -> prior; huge sample -> observed
    assert bayesian_shrunk_rate(0, 9.9, 900, 0.1) == 0.1
    assert abs(bayesian_shrunk_rate(1e9, 0.5, 900, 0.1) - 0.5) < 1e-5
    # midpoint blend
    assert bayesian_shrunk_rate(900, 0.3, 900, 0.1) == pytest.approx(0.2)
