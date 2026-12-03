"""Turn StatsBomb open-data events into the small match records our replay needs.

Everything here is pure Python with no downloading, so it can be tested with a
tiny hand-made fixture. The download script (scripts/build_match_bank.py) calls
these functions.

Stat definitions (they must match the partner's training data,
Datasets/PremierLeague.csv, where total shots = shots on goal + shots off goal):
- shots_on_target = shots whose outcome is Goal, Saved or Saved To Post.
- total_shots     = on target + off target. Blocked shots are NOT counted.
- goals           = Goal shots + own goals scored FOR the team.
An own goal is not a shot, so it adds a goal and nothing else.

Data: StatsBomb open data, https://github.com/statsbomb/open-data
"""
from typing import Dict, List, Optional, Tuple

# Raw stat name (as in the partner's team_log) -> the short name used in the
# model's feature columns, e.g. goals_for -> home_att_5 / away_att_5.
STAT_TO_FEATURE = {
    "goals_for": "att",
    "goals_against": "def",
    "shots_on_goal_for": "sot_for",
    "shots_on_goal_against": "sot_against",
    "total_shots_for": "shots_for",
    "total_shots_against": "shots_against",
    "corner_kicks_for": "corners_for",
    "corner_kicks_against": "corners_against",
}

# Shot outcomes, from the StatsBomb events spec (doc/Open Data Events v4.0.0.pdf).
# Written in lower case and compared in lower case, because the real files do not
# always match the spec's spelling (e.g. "Saved to Post" vs "Saved To Post").
ON_TARGET_OUTCOMES = {"goal", "saved", "saved to post"}
# "Saved Off Target": the keeper saved a shot that was going wide. The spec PDF
# calls it "Saved Off T" but the real files say "Saved Off Target", so accept both.
OFF_TARGET_OUTCOMES = {"off t", "wayward", "post", "saved off t", "saved off target"}
IGNORED_OUTCOMES = {"blocked"}  # a defender blocked it: not counted as a shot at all

# Timeline event kinds the replay understands.
GOAL = "goal"                # a shot that went in (also a shot on target)
OWN_GOAL = "own_goal"        # a goal for this team, but NOT a shot
SHOT_ON = "shot_on_target"
SHOT_OFF = "shot_off_target"
CORNER = "corner"

MATCH_MINUTES = 90
ROLLING_WINDOW = 5  # same as the partner's rolling(window=5)


def first_half_stoppage(events: List[Dict]) -> int:
    """Minutes of first-half stoppage time: last first-half minute minus 45 (never below 0)."""
    first_half_minutes = [e["minute"] for e in events if e["period"] == 1]
    if not first_half_minutes:
        return 0
    return max(0, max(first_half_minutes) - 45)


def replay_minute(event: Dict, stoppage: int) -> int:
    """One continuous clock for the replay.

    StatsBomb restarts the second half at minute 45, so first-half stoppage
    time (e.g. 45-48) would overlap the start of the second half. Pushing the
    second half later by the stoppage length removes the overlap.
    """
    if event["period"] == 2:
        return event["minute"] + stoppage
    return event["minute"]


def classify(event: Dict) -> Optional[str]:
    """Return the timeline kind for an event, or None if the replay ignores it.

    Raises ValueError for a shot outcome we do not know, so a data surprise is
    noticed instead of silently miscounted.
    """
    kind = event["type"]["name"]
    if kind == "Shot":
        outcome = event["shot"]["outcome"]["name"].lower()
        if outcome == "goal":
            return GOAL
        if outcome in ON_TARGET_OUTCOMES:
            return SHOT_ON
        if outcome in OFF_TARGET_OUTCOMES:
            return SHOT_OFF
        if outcome in IGNORED_OUTCOMES:
            return None
        raise ValueError(f"Unknown shot outcome: {outcome!r}")
    if kind == "Own Goal For":
        # Logged on the team that BENEFITS. ("Own Goal Against" is the same goal
        # seen from the other team, so we skip it to avoid counting it twice.)
        return OWN_GOAL
    if kind == "Pass" and event["pass"].get("type", {}).get("name") == "Corner":
        return CORNER
    return None


def build_timeline(events: List[Dict], home_team: str, away_team: str) -> Tuple[List[Dict], int]:
    """Return (timeline sorted by replay minute, final replay minute).

    Only periods 1 and 2 are used (league matches have no extra time; a
    penalty shoot-out, period 5, would not count as match goals anyway).
    """
    stoppage = first_half_stoppage(events)
    timeline = []
    last_minute = 0
    for event in events:
        if event["period"] not in (1, 2):
            continue
        minute = replay_minute(event, stoppage)
        last_minute = max(last_minute, minute)

        kind = classify(event)
        if kind is None:
            continue
        team_name = event["team"]["name"]
        if team_name == home_team:
            side = "home"
        elif team_name == away_team:
            side = "away"
        else:
            raise ValueError(f"Event for unknown team {team_name!r}")
        timeline.append({"minute": minute, "team": side, "kind": kind})

    timeline.sort(key=lambda item: item["minute"])  # sort is stable, so same-minute order is kept
    final_minute = max(last_minute, MATCH_MINUTES)
    return timeline, final_minute


def count_side(timeline: List[Dict], side: str, up_to_minute: int) -> Dict[str, int]:
    """Count one team's goals, shots on target, total shots and corners up to a minute.

    Used both by the build script (final stats) and by BankSource (live state),
    so the two can never disagree.
    """
    goals = shots_on = shots_off = corners = 0
    for item in timeline:
        if item["minute"] > up_to_minute or item["team"] != side:
            continue
        kind = item["kind"]
        if kind == GOAL:
            goals += 1
            shots_on += 1  # a goal is also a shot on target
        elif kind == OWN_GOAL:
            goals += 1     # but an own goal is not a shot
        elif kind == SHOT_ON:
            shots_on += 1
        elif kind == SHOT_OFF:
            shots_off += 1
        elif kind == CORNER:
            corners += 1
    return {
        "goals": goals,
        "shots_on_target": shots_on,
        "total_shots": shots_on + shots_off,
        "corners": corners,
    }


def build_match_record(match: Dict, events: List[Dict]) -> Dict:
    """Make one compact match record from a StatsBomb match entry and its events."""
    home_team = match["home_team"]["home_team_name"]
    away_team = match["away_team"]["away_team_name"]
    timeline, final_minute = build_timeline(events, home_team, away_team)
    return {
        "id": str(match["match_id"]),
        "league": match["competition"]["competition_name"],
        "season": match["season"]["season_name"],
        "date": match["match_date"],
        "kick_off": match.get("kick_off") or "",
        "home_team": home_team,
        "away_team": away_team,
        "home_score": match["home_score"],
        "away_score": match["away_score"],
        "final_minute": final_minute,
        "final_stats": {
            "home": count_side(timeline, "home", final_minute),
            "away": count_side(timeline, "away", final_minute),
        },
        "timeline": timeline,
        "features": None,  # filled in by add_form_features
    }


def _team_match_stats(own: Dict[str, int], other: Dict[str, int]) -> Dict[str, float]:
    """One team's numbers for one match, named like the partner's team_log columns."""
    return {
        "goals_for": own["goals"],
        "goals_against": other["goals"],
        "shots_on_goal_for": own["shots_on_target"],
        "shots_on_goal_against": other["shots_on_target"],
        "total_shots_for": own["total_shots"],
        "total_shots_against": other["total_shots"],
        "corner_kicks_for": own["corners"],
        "corner_kicks_against": other["corners"],
    }


def _average(history: List[Dict[str, float]]) -> Dict[str, float]:
    """Average each stat over a list of matches."""
    return {stat: sum(m[stat] for m in history) / len(history) for stat in STAT_TO_FEATURE}


def add_form_features(records: List[Dict]) -> None:
    """Fill in each record's 16 rolling-form features from earlier matches (in place).

    Same method as the partner's notebook: sort by date, then for each team use
    the mean of up to its last 5 matches BEFORE this one (shift(1).rolling(5,
    min_periods=1)). If either team has no earlier match, features stay None
    and the API will not offer that match.
    """
    records.sort(key=lambda r: (r["date"], r["kick_off"], r["id"]))
    history: Dict[str, List[Dict[str, float]]] = {}

    for record in records:
        home, away = record["home_team"], record["away_team"]
        home_past = history.get(home, [])[-ROLLING_WINDOW:]
        away_past = history.get(away, [])[-ROLLING_WINDOW:]

        if home_past and away_past:
            features = {}
            for side, past in (("home", home_past), ("away", away_past)):
                averages = _average(past)
                for raw, short in STAT_TO_FEATURE.items():
                    features[f"{side}_{short}_5"] = round(averages[raw], 3)
            record["features"] = features
        else:
            record["features"] = None

        # Only now add this match to the history, so it never counts towards itself.
        stats = record["final_stats"]
        history.setdefault(home, []).append(_team_match_stats(stats["home"], stats["away"]))
        history.setdefault(away, []).append(_team_match_stats(stats["away"], stats["home"]))
