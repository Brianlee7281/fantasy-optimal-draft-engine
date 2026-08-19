import pytest

from fplq.domain.snake import (
    next_pick_for_seat,
    pick_number,
    picks_for_seat,
    round_for_pick,
    seat_for_pick,
)


def test_blueprint_examples():
    assert picks_for_seat(6, 6) == [6, 7, 18, 19, 30, 31]
    assert picks_for_seat(1, 6) == [1, 12, 13, 24, 25, 36]


def test_pick_seat_roundtrip():
    for pick in range(1, 91):
        seat = seat_for_pick(pick)
        r = round_for_pick(pick)
        assert pick_number(r, seat) == pick


def test_every_round_covers_all_seats():
    for r in range(1, 16):
        picks = {pick_number(r, s) for s in range(1, 7)}
        assert picks == set(range(6 * (r - 1) + 1, 6 * r + 1))


def test_next_pick():
    assert next_pick_for_seat(6, after_pick=6) == 7
    assert next_pick_for_seat(6, after_pick=7) == 18
    assert next_pick_for_seat(1, after_pick=85) is None


def test_invalid_inputs():
    with pytest.raises(ValueError):
        pick_number(0, 1)
    with pytest.raises(ValueError):
        pick_number(1, 7)
    with pytest.raises(ValueError):
        seat_for_pick(0)
