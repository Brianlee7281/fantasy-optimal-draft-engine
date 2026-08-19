"""Snake draft pick numbering. [RULE] logic from BLUEPRINT section 2.2."""
from __future__ import annotations


def pick_number(round_: int, seat: int, n_managers: int = 6) -> int:
    """Overall 1-based pick number for a seat in a round of a snake draft."""
    if round_ < 1 or not (1 <= seat <= n_managers):
        raise ValueError("round must be >=1 and seat in [1, n_managers]")
    if round_ % 2 == 1:
        return n_managers * (round_ - 1) + seat
    return n_managers * round_ - seat + 1


def seat_for_pick(pick: int, n_managers: int = 6) -> int:
    """Seat on the clock for an overall 1-based pick number."""
    if pick < 1:
        raise ValueError("pick must be >= 1")
    round_ = (pick - 1) // n_managers + 1
    offset = (pick - 1) % n_managers + 1
    return offset if round_ % 2 == 1 else n_managers - offset + 1


def round_for_pick(pick: int, n_managers: int = 6) -> int:
    return (pick - 1) // n_managers + 1


def picks_for_seat(seat: int, n_rounds: int, n_managers: int = 6) -> list[int]:
    return [pick_number(r, seat, n_managers) for r in range(1, n_rounds + 1)]


def next_pick_for_seat(seat: int, after_pick: int, n_managers: int = 6,
                       n_rounds: int = 15) -> int | None:
    """First pick belonging to `seat` strictly after `after_pick`, or None."""
    for p in picks_for_seat(seat, n_rounds, n_managers):
        if p > after_pick:
            return p
    return None
