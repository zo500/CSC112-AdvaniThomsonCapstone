"""Live prediction: update the pre-match forecast as the match goes on.

The idea in plain words:
1. Start from the model's expected goals for the whole match.
2. Only the part of the match still to play matters, so scale it by the
   fraction of time left.
3. Pace: compare a team's shots on target, total shots and corners so far
   with what its form says it should have by now. Each comparison is a
   "pace" (1 = on track, above 1 = ahead, below 1 = behind). Blend the three
   paces (50% / 30% / 20%) and nudge the remaining goals by the result.
   The nudge is limited to 0.75..1.25.
4. Expected final goals = goals already scored + expected remaining goals.
5. Use a Poisson scoreline grid of the remaining goals to get
   win / draw / loss chances.

Only the `math` module is used, so every step can be checked by hand.
"""
import math
from typing import Dict, Tuple

from app.model import describe_pre_match, predict_pre_match
from app.schemas import (
    LiveDetails,
    LiveMatchState,
    LivePrediction,
    LiveTeamDetails,
    TeamLiveStats,
)

MATCH_MINUTES = 90

# "Shrinkage" K: pretend we already saw K of the stat, so one early shot can't swing much.
# Total shots are bigger numbers (about 12 a game vs about 4 on target), so they get a bigger K.
K_SOT = 2.0
K_SHOTS = 4.0
K_CORNERS = 2.0

# How much each stat's pace counts in the blend (they add up to 1).
# Shots on target are the closest of the three to actual goals, so they count most.
# Total shots include weak efforts far from goal, so they count less.
# Corners only loosely show pressure, so they count least.
WEIGHT_SOT = 0.5
WEIGHT_SHOTS = 0.3
WEIGHT_CORNERS = 0.2

MIN_ADJ = 0.75
MAX_ADJ = 1.25
MAX_GOALS = 10  # the Poisson grid covers 0..10 more goals per team


def _time_fractions(minute: int) -> Tuple[float, float]:
    """Return (fraction of the match left, fraction done). Stoppage time counts as 90."""
    frac_left = max(0, MATCH_MINUTES - minute) / MATCH_MINUTES
    frac_done = min(minute, MATCH_MINUTES) / MATCH_MINUTES
    return frac_left, frac_done


def _expected_stats(features: Dict[str, float], side: str, other: str) -> Dict[str, float]:
    """Expected whole-match shots on target, total shots and corners for one team.

    `side` is "home" or "away" and `other` is the opponent. Each number averages
    what the team usually makes with what the opponent usually allows.
    """
    def average(stat: str) -> float:
        return (features[side + "_" + stat + "_for_5"] + features[other + "_" + stat + "_against_5"]) / 2

    return {"sot": average("sot"), "shots": average("shots"), "corners": average("corners")}


def _pace(actual: int, expected_so_far: float, k: float) -> float:
    """How far ahead (>1) or behind (<1) the expected count a team is for one stat.

    k is added to the top and bottom so early in the match the answer stays close to 1.
    """
    return (actual + k) / (expected_so_far + k)


def _pace_adjustment(pace_sot: float, pace_shots: float, pace_corners: float) -> float:
    """Blend the three paces with the weights above, then clamp to 0.75..1.25."""
    blended = WEIGHT_SOT * pace_sot + WEIGHT_SHOTS * pace_shots + WEIGHT_CORNERS * pace_corners
    return max(MIN_ADJ, min(MAX_ADJ, blended))


def _poisson_pmf(k: int, mean: float) -> float:
    """Chance of exactly k goals when the average is `mean` (Poisson formula)."""
    return math.exp(-mean) * mean ** k / math.factorial(k)


def scoreline_grid(home_mean: float, away_mean: float) -> Dict[Tuple[int, int], float]:
    """Chance of each (home goals, away goals) pair, 0..10 each, from two Poisson averages.

    Not rescaled: the grid stops at 10 goals, so it sums to slightly under 1.
    The live forecast uses it for the goals still to come; the pre-match
    forecasts page uses it at kickoff (0-0, the whole match to play).
    """
    grid = {}
    for i in range(MAX_GOALS + 1):  # i home goals
        for j in range(MAX_GOALS + 1):  # j away goals
            grid[(i, j)] = _poisson_pmf(i, home_mean) * _poisson_pmf(j, away_mean)
    return grid


def outcome_probs(
    home_now: int, away_now: int, home_rem: float, away_rem: float, frac_left: float
) -> Tuple[float, float, float]:
    """Return (home win, draw, away win) chances for the final score."""
    # Match over: the current score decides it.
    if frac_left == 0:
        if home_now > away_now:
            return 1.0, 0.0, 0.0
        if home_now < away_now:
            return 0.0, 0.0, 1.0
        return 0.0, 1.0, 0.0

    home_win = draw = away_win = 0.0
    for (i, j), p in scoreline_grid(home_rem, away_rem).items():  # i, j = goals still to come
        final_home = home_now + i
        final_away = away_now + j
        if final_home > final_away:
            home_win += p
        elif final_home == final_away:
            draw += p
        else:
            away_win += p

    # The grid stops at 10 goals, so it sums to slightly under 1. Rescale.
    total = home_win + draw + away_win
    return home_win / total, draw / total, away_win / total


def _team_details(
    stats: TeamLiveStats, pre_xg: float, expected: Dict[str, float], frac_left: float, frac_done: float
) -> LiveTeamDetails:
    """Work out steps 3 to 5 for one team and keep every number so the page can show them."""
    sot_so_far = expected["sot"] * frac_done
    shots_so_far = expected["shots"] * frac_done
    corners_so_far = expected["corners"] * frac_done

    pace_sot = _pace(stats.shots_on_target, sot_so_far, K_SOT)
    pace_shots = _pace(stats.total_shots, shots_so_far, K_SHOTS)
    pace_corners = _pace(stats.corners, corners_so_far, K_CORNERS)
    adj = _pace_adjustment(pace_sot, pace_shots, pace_corners)

    return LiveTeamDetails(
        goals=stats.goals,
        shots_on_target=stats.shots_on_target,
        total_shots=stats.total_shots,
        corners=stats.corners,
        expected_sot_whole_match=expected["sot"],
        expected_sot_so_far=sot_so_far,
        expected_shots_whole_match=expected["shots"],
        expected_shots_so_far=shots_so_far,
        expected_corners_whole_match=expected["corners"],
        expected_corners_so_far=corners_so_far,
        pace_sot=pace_sot,
        pace_shots=pace_shots,
        pace_corners=pace_corners,
        pace_blended=WEIGHT_SOT * pace_sot + WEIGHT_SHOTS * pace_shots + WEIGHT_CORNERS * pace_corners,
        pace_adjustment=adj,
        remaining_xg=pre_xg * frac_left * adj,
        expected_goals_so_far=pre_xg * frac_done,
    )


def predict_live(
    league: str,
    home_team: str,
    away_team: str,
    state: LiveMatchState,
    features: Dict[str, float],
) -> LivePrediction:
    """Combine the pre-match model with the match state at one minute into an updated forecast.

    `features` are the match's own 16 rolling-form numbers (e.g. home_att_5),
    which every match in the bank carries. They feed the pre-match model and
    the expected shots on target, total shots and corners used for the pace.
    """
    pre_home, pre_away = predict_pre_match(league, home_team, away_team, features)
    model_label = describe_pre_match(features)

    frac_left, frac_done = _time_fractions(state.minute)
    expected_home = _expected_stats(features, "home", "away")
    expected_away = _expected_stats(features, "away", "home")

    home = _team_details(state.home, pre_home, expected_home, frac_left, frac_done)
    away = _team_details(state.away, pre_away, expected_away, frac_left, frac_done)
    home_rem = home.remaining_xg
    away_rem = away.remaining_xg

    home_win, draw, away_win = outcome_probs(
        state.home.goals, state.away.goals, home_rem, away_rem, frac_left
    )

    # The pre-match forecast is the same grid at kickoff: 0-0, all time left,
    # and pace adjustment 1, so the remaining xG is just the pre-match xG.
    pre_win, pre_draw, pre_loss = outcome_probs(0, 0, pre_home, pre_away, 1.0)

    details = LiveDetails(
        pre_match_model=model_label,
        pre_match_home_xg=pre_home,
        pre_match_away_xg=pre_away,
        pre_match_home_win_prob=pre_win,
        pre_match_draw_prob=pre_draw,
        pre_match_away_win_prob=pre_loss,
        time_left_fraction=frac_left,
        recent_form=features,
        home=home,
        away=away,
    )

    return LivePrediction(
        minute=state.minute,
        home_goals_now=state.home.goals,
        away_goals_now=state.away.goals,
        home_expected_final_goals=state.home.goals + home_rem,
        away_expected_final_goals=state.away.goals + away_rem,
        home_win_prob=home_win,
        draw_prob=draw,
        away_win_prob=away_win,
        details=details,
    )
