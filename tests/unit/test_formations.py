from fplq.domain.formations import is_legal_formation, legal_formations


def test_all_legal_formations_sum_to_11():
    fs = legal_formations()
    assert fs, "must have at least one legal formation"
    for gk, d, m, f in fs:
        assert gk == 1 and gk + d + m + f == 11
        assert 3 <= d <= 5 and 2 <= m <= 5 and 1 <= f <= 3


def test_known_formations():
    assert is_legal_formation(1, 4, 4, 2)
    assert is_legal_formation(1, 5, 4, 1)
    assert is_legal_formation(1, 3, 4, 3)
    assert not is_legal_formation(1, 2, 5, 3)   # too few DEF
    assert not is_legal_formation(1, 4, 5, 2)   # 12 players
    assert not is_legal_formation(2, 4, 3, 2)   # two GK
    assert not is_legal_formation(1, 6, 3, 1)   # too many DEF


def test_formation_count_is_exact():
    # enumerated by hand: d in 3..5, m in 2..5, f in 1..3, d+m+f=10
    assert len(legal_formations()) == 8
