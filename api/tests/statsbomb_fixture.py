"""A tiny hand-made fixture shaped like StatsBomb open data (no real data copied).

Four Premier League matches, oldest first:
- 9001  Arsenal 1-0 Liverpool   (2015-09-05)  rare shot outcomes, no 1st-half stoppage
- 9002  Everton 0-1 Chelsea     (2015-09-12)  1 minute of 1st-half stoppage
- 3754217 Chelsea 2-0 Arsenal   (2015-09-19)  same COUNTS as the real match:
        Chelsea 23 shots incl. 10 blocked, 6 on target, 5 corners, goal at 52'
        (2nd half) and an own goal for Chelsea at 90'; Arsenal 10 shots incl.
        3 blocked, 2 on target, 5 corners. 1st half ends at 48' (3 min stoppage).
- 9003  Liverpool 1-0 Everton   (2015-09-26)

9001 and 9002 are each team's first match, so they get no form features.
"""
from typing import Dict, List, Tuple


def event(kind: str, team: str, period: int, minute: int, **extra) -> Dict:
    """One event with the fields our code reads (type, team, period, minute)."""
    item = {"type": {"name": kind}, "team": {"name": team}, "period": period, "minute": minute, "second": 0}
    item.update(extra)
    return item


def shot(team: str, period: int, minute: int, outcome: str) -> Dict:
    """A Shot event with the given outcome name."""
    return event("Shot", team, period, minute, shot={"outcome": {"name": outcome}})


def corner(team: str, period: int, minute: int) -> Dict:
    """A corner kick: a Pass whose pass.type is Corner."""
    return event("Pass", team, period, minute, **{"pass": {"type": {"name": "Corner"}}})


def normal_pass(team: str, period: int, minute: int) -> Dict:
    """An ordinary pass, which the replay must ignore."""
    return event("Pass", team, period, minute, **{"pass": {}})


def half_end(team: str, period: int, minute: int) -> Dict:
    """The whistle at the end of a half."""
    return event("Half End", team, period, minute)


def match_meta(match_id: int, date: str, home: str, away: str, home_score: int, away_score: int) -> Dict:
    """A match entry shaped like matches/<competition>/<season>.json."""
    return {
        "match_id": match_id,
        "match_date": date,
        "kick_off": "15:00:00.000",
        "home_team": {"home_team_name": home},
        "away_team": {"away_team_name": away},
        "home_score": home_score,
        "away_score": away_score,
        "competition": {"competition_name": "Premier League"},
        "season": {"season_name": "2015/2016"},
    }


def _many(team: str, period: int, minutes: List[int], outcome: str) -> List[Dict]:
    """Several shots with the same outcome."""
    return [shot(team, period, m, outcome) for m in minutes]


def chelsea_arsenal_events() -> List[Dict]:
    """Events for the 3754217 fixture (Chelsea home)."""
    c, a = "Chelsea", "Arsenal"
    events = [event("Half Start", c, 1, 0), normal_pass(c, 1, 1)]
    # First half
    events += _many(c, 1, [5, 12, 30], "Saved")
    events += _many(c, 1, [8, 20, 47], "Off T")          # 47' is first-half stoppage time
    events += _many(c, 1, [25], "Wayward")
    events += _many(c, 1, [10, 15, 22, 33, 40], "Blocked")
    events += [corner(c, 1, 7), corner(c, 1, 18)]
    events += _many(a, 1, [14], "Saved")
    events += _many(a, 1, [27, 35], "Off T")
    events += _many(a, 1, [38], "Blocked")
    events += [corner(a, 1, 16), corner(a, 1, 44)]
    events += [half_end(c, 1, 48), half_end(a, 1, 48)]
    # Second half (StatsBomb restarts the clock at 45)
    events += [shot(c, 2, 52, "Goal")]
    events += _many(c, 2, [60, 70], "Saved")
    events += _many(c, 2, [58, 66], "Off T")
    events += _many(c, 2, [75], "Wayward")
    events += _many(c, 2, [56, 62, 68, 80, 85], "Blocked")
    events += [corner(c, 2, 55), corner(c, 2, 63), corner(c, 2, 77)]
    events += _many(a, 2, [64], "Saved")
    events += _many(a, 2, [72, 88], "Off T")
    events += _many(a, 2, [81], "Wayward")
    events += _many(a, 2, [74, 86], "Blocked")
    events += [corner(a, 2, 61), corner(a, 2, 79), corner(a, 2, 89)]
    events += [event("Own Goal For", c, 2, 90), event("Own Goal Against", a, 2, 90)]
    events += [half_end(c, 2, 95), half_end(a, 2, 95)]
    return events


def all_matches() -> List[Tuple[Dict, List[Dict]]]:
    """(match entry, events) for every fixture match, in date order."""
    arsenal_liverpool = [
        shot("Arsenal", 1, 10, "Goal"),
        corner("Arsenal", 1, 15),
        shot("Arsenal", 1, 20, "Saved Off Target"),   # saved, but going wide: OFF target
        shot("Liverpool", 1, 30, "Off T"),
        half_end("Arsenal", 1, 45),                    # no first-half stoppage
        shot("Arsenal", 2, 60, "Saved to Post"),       # real files use this lower-case "to"
        shot("Arsenal", 2, 70, "Post"),                # hit the post: OFF target
        shot("Arsenal", 2, 75, "Blocked"),
        half_end("Arsenal", 2, 88),                    # last event before 90, so final minute is 90
    ]
    everton_chelsea = [
        shot("Everton", 1, 5, "Saved"),
        half_end("Everton", 1, 46),                    # 1 minute of stoppage
        shot("Chelsea", 2, 50, "Goal"),                # replay minute 51
        half_end("Everton", 2, 92),
    ]
    liverpool_everton = [
        shot("Liverpool", 1, 3, "Goal"),
        half_end("Liverpool", 1, 45),
        half_end("Liverpool", 2, 90),
    ]
    return [
        (match_meta(9001, "2015-09-05", "Arsenal", "Liverpool", 1, 0), arsenal_liverpool),
        (match_meta(9002, "2015-09-12", "Everton", "Chelsea", 0, 1), everton_chelsea),
        (match_meta(3754217, "2015-09-19", "Chelsea", "Arsenal", 2, 0), chelsea_arsenal_events()),
        (match_meta(9003, "2015-09-26", "Liverpool", "Everton", 1, 0), liverpool_everton),
    ]
