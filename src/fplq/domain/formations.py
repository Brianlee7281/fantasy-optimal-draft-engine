"""Legal starting-XI formation logic. [RULE] constraints."""
from __future__ import annotations

from itertools import product

# (min, max) starters by position; exactly 11 total
FORMATION_BOUNDS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
STARTERS = 11


def legal_formations() -> list[tuple[int, int, int, int]]:
    """All (gk, def, mid, fwd) tuples that form a legal XI."""
    out = []
    for d, m, f in product(
        range(FORMATION_BOUNDS["DEF"][0], FORMATION_BOUNDS["DEF"][1] + 1),
        range(FORMATION_BOUNDS["MID"][0], FORMATION_BOUNDS["MID"][1] + 1),
        range(FORMATION_BOUNDS["FWD"][0], FORMATION_BOUNDS["FWD"][1] + 1),
    ):
        if 1 + d + m + f == STARTERS:
            out.append((1, d, m, f))
    return out


def is_legal_formation(gk: int, de: int, mi: int, fw: int) -> bool:
    return (
        gk + de + mi + fw == STARTERS
        and FORMATION_BOUNDS["GK"][0] <= gk <= FORMATION_BOUNDS["GK"][1]
        and FORMATION_BOUNDS["DEF"][0] <= de <= FORMATION_BOUNDS["DEF"][1]
        and FORMATION_BOUNDS["MID"][0] <= mi <= FORMATION_BOUNDS["MID"][1]
        and FORMATION_BOUNDS["FWD"][0] <= fw <= FORMATION_BOUNDS["FWD"][1]
    )
