from fplq.domain.scoring import SimulatedPlayerMatch, load_scoring_rules, score_fpl_2627

RULES = load_scoring_rules()


def s(**kw) -> int:
    return score_fpl_2627(SimulatedPlayerMatch(**kw), RULES)


def test_zero_minutes_scores_zero():
    assert s(position="MID", minutes=0, goals=3) == 0


def test_59_vs_60_minutes():
    assert s(position="MID", minutes=59) == 1
    assert s(position="MID", minutes=60) == 2


def test_goal_points_by_position():
    assert s(position="GK", minutes=90, goals=1) == 2 + 10
    assert s(position="DEF", minutes=90, goals=1) == 2 + 6
    assert s(position="MID", minutes=90, goals=1) == 2 + 5
    assert s(position="FWD", minutes=90, goals=1) == 2 + 4


def test_assist_points():
    assert s(position="FWD", minutes=90, assists=2) == 2 + 6


def test_clean_sheet_threshold():
    assert s(position="DEF", minutes=60, clean_sheet=True) == 2 + 4
    assert s(position="DEF", minutes=59, clean_sheet=True) == 1  # <60: no CS
    assert s(position="MID", minutes=90, clean_sheet=True) == 2 + 1
    assert s(position="FWD", minutes=90, clean_sheet=True) == 2  # FWD gets 0


def test_goals_conceded_deduction():
    assert s(position="GK", minutes=90, goals_conceded_on_pitch=1) == 2
    assert s(position="GK", minutes=90, goals_conceded_on_pitch=2) == 1
    assert s(position="DEF", minutes=90, goals_conceded_on_pitch=4) == 0
    assert s(position="MID", minutes=90, goals_conceded_on_pitch=4) == 2  # no deduction


def test_gk_saves_blocks():
    assert s(position="GK", minutes=90, saves=2) == 2
    assert s(position="GK", minutes=90, saves=3) == 3
    assert s(position="GK", minutes=90, saves=6) == 4
    assert s(position="GK", minutes=90, penalties_saved=1) == 2 + 5


def test_defensive_contribution_thresholds():
    assert s(position="DEF", minutes=90, defensive_actions=9) == 2
    assert s(position="DEF", minutes=90, defensive_actions=10) == 4
    assert s(position="MID", minutes=90, defensive_actions=11) == 2
    assert s(position="MID", minutes=90, defensive_actions=12) == 4
    assert s(position="FWD", minutes=90, defensive_actions=12) == 4


def test_cards_own_goals_pen_miss():
    assert s(position="MID", minutes=90, yellow_cards=1) == 1
    assert s(position="MID", minutes=90, red_cards=1) == -1
    assert s(position="DEF", minutes=90, own_goals=1) == 0
    assert s(position="FWD", minutes=90, penalties_missed=1) == 0


def test_bonus_added():
    assert s(position="FWD", minutes=90, goals=1, bonus=3) == 2 + 4 + 3


def test_determinism():
    m = SimulatedPlayerMatch(position="MID", minutes=77, goals=1, assists=1,
                             defensive_actions=12, yellow_cards=1)
    assert score_fpl_2627(m, RULES) == score_fpl_2627(m, RULES) == 2 + 5 + 3 + 2 - 1
