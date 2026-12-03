"""Tests for the live prediction logic (Phase 5 and 9b).

predict_live needs the match's 16 rolling-form features. FEATURES below is a
made-up but realistic set for a home side that scores 2.2 a game and an away
side that scores 1.6, so the numbers can be checked by hand:
    form-based pre-match xG: home (2.2 + 1.2) / 2 = 1.7, away (1.6 + 0.8) / 2 = 1.2
    expected shots on target: home (6.4 + 4.0) / 2 = 5.2, away (5.2 + 2.8) / 2 = 4.0
    expected total shots:     home (16.2 + 11.2) / 2 = 13.7, away (13.8 + 8.4) / 2 = 11.1
    expected corners:         home (7.0 + 4.8) / 2 = 5.9, away (5.4 + 3.6) / 2 = 4.5
"""
import pytest

from app.live import _pace, _pace_adjustment, predict_live
from app.model import STAND_IN_LABEL
from app.schemas import LiveMatchState, TeamLiveStats

FEATURES = {
    "home_att_5": 2.2, "home_def_5": 0.8,
    "home_sot_for_5": 6.4, "home_sot_against_5": 2.8,
    "home_shots_for_5": 16.2, "home_shots_against_5": 8.4,
    "home_corners_for_5": 7.0, "home_corners_against_5": 3.6,
    "away_att_5": 1.6, "away_def_5": 1.2,
    "away_sot_for_5": 5.2, "away_sot_against_5": 4.0,
    "away_shots_for_5": 13.8, "away_shots_against_5": 11.2,
    "away_corners_for_5": 5.4, "away_corners_against_5": 4.8,
}
PRE_HOME = 1.7
PRE_AWAY = 1.2


def make_state(minute: int, home_goals: int = 0, away_goals: int = 0,
               home_sot: int = 0, away_sot: int = 0,
               home_shots: int = 0, away_shots: int = 0,
               home_corners: int = 0, away_corners: int = 0) -> LiveMatchState:
    """Build a LiveMatchState quickly for a test (total shots default to shots on target)."""
    return LiveMatchState(
        minute=minute,
        home=TeamLiveStats(goals=home_goals, shots_on_target=home_sot,
                           total_shots=max(home_shots, home_sot), corners=home_corners),
        away=TeamLiveStats(goals=away_goals, shots_on_target=away_sot,
                           total_shots=max(away_shots, away_sot), corners=away_corners),
    )


def predict(state: LiveMatchState):
    """Run predict_live with the test FEATURES."""
    return predict_live("Premier League", "Home FC", "Away FC", state, FEATURES)


@pytest.mark.parametrize("minute", [0, 30, 60, 89, 90, 98])
def test_probabilities_sum_to_one(minute):
    """Home win + draw + away win must always be 1."""
    result = predict(make_state(minute, home_goals=1, home_sot=3, away_sot=2))
    total = result.home_win_prob + result.draw_prob + result.away_win_prob
    assert total == pytest.approx(1.0)


def test_kickoff_matches_pre_match_model():
    """At minute 0 nothing has happened, so we get the form-based pre-match xG: 1.7 and 1.2."""
    result = predict(make_state(0))
    assert result.home_expected_final_goals == pytest.approx(PRE_HOME)
    assert result.away_expected_final_goals == pytest.approx(PRE_AWAY)
    assert result.details.pre_match_model == STAND_IN_LABEL


def test_more_goals_raise_expected_final_goals():
    """A team that has scored more by minute 30 should be expected to finish with more."""
    level = predict(make_state(30, home_goals=0, home_sot=2))
    ahead = predict(make_state(30, home_goals=2, home_sot=2))
    assert ahead.home_expected_final_goals > level.home_expected_final_goals
    assert ahead.home_win_prob > level.home_win_prob


def test_at_full_time_expected_equals_current_goals():
    """At minute 90 no time is left, so the forecast is just the score."""
    result = predict(make_state(90, home_goals=2, away_goals=1, home_sot=5, away_sot=3))
    assert result.home_expected_final_goals == 2
    assert result.away_expected_final_goals == 1
    assert result.home_win_prob == 1.0
    assert result.draw_prob == 0.0


def test_pace_and_blend_helpers():
    """One stat's pace, and the 50/30/20 blend with its 0.75..1.25 clamp."""
    assert _pace(0, 0.0, 2.0) == 1.0           # at kickoff: (0+2)/(0+2)
    assert _pace(6, 2.0, 2.0) == 2.0           # (6+2)/(2+2)
    assert _pace_adjustment(1.0, 1.0, 1.0) == pytest.approx(1.0)
    assert _pace_adjustment(1.2, 1.0, 0.5) == pytest.approx(0.5 * 1.2 + 0.3 * 1.0 + 0.2 * 0.5)
    assert _pace_adjustment(5.0, 5.0, 5.0) == 1.25
    assert _pace_adjustment(0.1, 0.1, 0.1) == 0.75


def test_adjustment_is_one_at_kickoff():
    """At minute 0 nothing is expected yet and nothing has happened, so every pace is 1."""
    for team in (predict(make_state(0)).details.home, predict(make_state(0)).details.away):
        assert (team.pace_sot, team.pace_shots, team.pace_corners) == (1.0, 1.0, 1.0)
        assert team.pace_adjustment == pytest.approx(1.0)


def test_more_shots_and_corners_raise_the_adjustment():
    """Same shots on target, but more (or fewer) total shots and corners than expected."""
    # By 45' the home side is expected about 2.6 on target, 6.85 shots and 2.95 corners.
    normal = predict(make_state(45, home_sot=3, home_shots=7, home_corners=3)).details.home
    busy = predict(make_state(45, home_sot=3, home_shots=12, home_corners=7)).details.home
    quiet = predict(make_state(45, home_sot=3, home_shots=3, home_corners=0)).details.home
    assert quiet.pace_adjustment < normal.pace_adjustment < busy.pace_adjustment
    assert quiet.remaining_xg < normal.remaining_xg < busy.remaining_xg
    assert busy.pace_shots > 1 and busy.pace_corners > 1
    assert quiet.pace_shots < 1 and quiet.pace_corners < 1


@pytest.mark.parametrize("minute, sot, shots, corners", [
    (10, 0, 0, 0), (30, 0, 0, 0), (60, 0, 0, 0),         # nothing at all
    (10, 6, 15, 8), (30, 15, 40, 20), (60, 20, 50, 25),   # far too much
    (45, 3, 7, 3), (89, 5, 14, 6),                        # about normal
])
def test_adjustment_stays_inside_the_clamp(minute, sot, shots, corners):
    """Whatever the stats, the blended adjustment never leaves 0.75..1.25."""
    d = predict(make_state(minute, home_sot=sot, home_shots=shots, home_corners=corners,
                           away_sot=sot, away_shots=shots, away_corners=corners)).details
    for team in (d.home, d.away):
        assert 0.75 <= team.pace_adjustment <= 1.25


def test_details_match_formula_at_minute_22():
    """At 22': home 1 shot on target, 2 shots, 2 corners; away 0 on target, 1 shot, 0 corners.

    Every detail number is checked against the formula worked out by hand.
    """
    state = make_state(22, home_sot=1, home_shots=2, home_corners=2, away_shots=1)
    d = predict(state).details

    frac_done = 22 / 90
    frac_left = 68 / 90

    # Home: three paces, then the 50/30/20 blend (about 0.936, inside the clamp).
    home_sot_pace = (1 + 2) / (5.2 * frac_done + 2)        # about 0.917
    home_shots_pace = (2 + 4) / (13.7 * frac_done + 4)     # about 0.816
    home_corners_pace = (2 + 2) / (5.9 * frac_done + 2)    # about 1.162
    home_blend = 0.5 * home_sot_pace + 0.3 * home_shots_pace + 0.2 * home_corners_pace

    # Away: very quiet, the blend is about 0.688, so it is clamped up to 0.75.
    away_sot_pace = (0 + 2) / (4.0 * frac_done + 2)
    away_shots_pace = (1 + 4) / (11.1 * frac_done + 4)
    away_corners_pace = (0 + 2) / (4.5 * frac_done + 2)
    away_blend = 0.5 * away_sot_pace + 0.3 * away_shots_pace + 0.2 * away_corners_pace

    assert d.pre_match_home_xg == pytest.approx(PRE_HOME)
    assert d.pre_match_away_xg == pytest.approx(PRE_AWAY)
    assert d.time_left_fraction == pytest.approx(frac_left)
    assert d.recent_form == FEATURES

    assert (d.home.goals, d.home.shots_on_target, d.home.total_shots, d.home.corners) == (0, 1, 2, 2)
    assert (d.away.goals, d.away.shots_on_target, d.away.total_shots, d.away.corners) == (0, 0, 1, 0)

    assert d.home.expected_sot_whole_match == pytest.approx(5.2)
    assert d.home.expected_sot_so_far == pytest.approx(5.2 * frac_done)
    assert d.home.expected_shots_whole_match == pytest.approx(13.7)
    assert d.home.expected_corners_whole_match == pytest.approx(5.9)
    assert d.home.pace_sot == pytest.approx(home_sot_pace)
    assert d.home.pace_shots == pytest.approx(home_shots_pace)
    assert d.home.pace_corners == pytest.approx(home_corners_pace)
    assert d.home.pace_blended == pytest.approx(home_blend)
    assert d.home.pace_adjustment == pytest.approx(home_blend)
    assert d.home.remaining_xg == pytest.approx(PRE_HOME * frac_left * home_blend)
    assert d.home.expected_goals_so_far == pytest.approx(PRE_HOME * frac_done)

    assert d.away.expected_shots_whole_match == pytest.approx(11.1)
    assert d.away.expected_corners_whole_match == pytest.approx(4.5)
    assert d.away.pace_blended == pytest.approx(away_blend)
    assert away_blend < 0.75
    assert d.away.pace_adjustment == 0.75
    assert d.away.remaining_xg == pytest.approx(PRE_AWAY * frac_left * 0.75)
    assert d.away.expected_goals_so_far == pytest.approx(PRE_AWAY * frac_done)


def test_details_pre_match_probs_equal_kickoff_probs():
    """The pre-match win/draw/loss in details are the same at every minute and equal minute 0."""
    kickoff = predict(make_state(0))
    later = predict(make_state(60, home_goals=2, home_sot=4))
    for result in (kickoff, later):
        assert result.details.pre_match_home_win_prob == pytest.approx(kickoff.home_win_prob)
        assert result.details.pre_match_draw_prob == pytest.approx(kickoff.draw_prob)
        assert result.details.pre_match_away_win_prob == pytest.approx(kickoff.away_win_prob)


def test_expected_goals_so_far_is_zero_at_kickoff():
    """Nothing has been played at minute 0, so nothing is expected yet."""
    d = predict(make_state(0)).details
    assert d.home.expected_goals_so_far == 0
    assert d.away.expected_goals_so_far == 0
    assert d.time_left_fraction == 1
