"""Pre-match forecasts for any Premier League match in PremierLeague.csv.

The live replay only works for the few matches with minute-by-minute data.
A pre-match forecast only needs the 16 rolling-form numbers, so it can cover
every match in the dataset. This module:

1. Loads the CSV once (cached) and builds the form numbers with the SAME code
   the model was trained with (app/features.py), so a match only sees the
   games before it (no leakage).
2. Turns a match's form numbers into a forecast: expected goals from
   model.predict_pre_match, then win/draw/loss chances and the most likely
   scorelines from the same Poisson grid the live replay uses at kickoff.

If the CSV is missing, `get_data().available` is False with a readable message,
and the rest of the app keeps working.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from app.features import (
    NUMERIC_FEATURES,
    RAW_TEAM_COLS,
    ROLLING_SOURCE,
    ROLLING_TO_FEATURE,
    add_features,
    build_team_log,
    dataset_path,
    load_matches,
)
from app.live import outcome_probs, scoreline_grid
from app.model import STAND_IN_LABEL, TRAINED_MODEL_LABEL, describe_pre_match, predict_pre_match
from app.schemas import PrematchFixture, PrematchForecast, Scoreline

TOP_SCORELINES = 5
# A season with at least this many matches counts as "full" for the accuracy line.
FULL_SEASON_MATCHES = 370


def season_of(date: pd.Timestamp) -> str:
    """Premier League seasons start in August, so July onwards belongs to the next season."""
    start = date.year if date.month >= 7 else date.year - 1
    return f"{start}/{start + 1}"


def _number_or_none(value) -> Optional[float]:
    """NaN (no stats for those games) becomes None, so it can be sent as JSON null."""
    return None if pd.isna(value) else float(value)


class PrematchData:
    """Everything loaded from the CSV: all matches, the team log, and which matches can be forecast."""

    def __init__(self, path: Path):
        """Load and prepare the dataset, or remember why it could not be loaded."""
        self.path = path
        self.available = False
        self.message: Optional[str] = None
        self.matches = pd.DataFrame()   # every match, with its 16 form numbers
        self.team_log = pd.DataFrame()  # one row per team per match (from app/features.py)
        self.fixtures = pd.DataFrame()  # matches with all 16 numbers, indexed by fixture id
        self._accuracy: Optional[Dict[str, object]] = None

        if not path.exists():
            self.message = (
                f"Pre-match dataset not available: no file at {path}. Put PremierLeague.csv "
                "in api/data/ (or set PREMIER_LEAGUE_CSV) and restart the server."
            )
            print(self.message)
            return
        try:
            matches = load_matches(path)
            self.team_log = build_team_log(matches)
            matches = add_features(matches, self.team_log)
        except Exception as err:  # a broken file should not stop the API from starting
            self.message = f"Pre-match dataset not available: could not read {path} ({err})."
            print(self.message)
            return

        matches["season"] = matches["Time_Date"].map(season_of)
        matches["fixture_id"] = matches["match_id"].astype(str)
        self.matches = matches
        # Only matches where all 16 form numbers exist (from Sept 2011, when stats start).
        self.fixtures = matches.dropna(subset=NUMERIC_FEATURES).set_index("fixture_id", drop=False)
        self.available = True


# One loaded dataset per file path, so it is read once (tests can point elsewhere).
_cache: Dict[str, PrematchData] = {}


def get_data() -> PrematchData:
    """The dataset at PREMIER_LEAGUE_CSV (or api/data/PremierLeague.csv), loaded once and cached."""
    path = dataset_path()
    if str(path) not in _cache:
        _cache[str(path)] = PrematchData(path)
    return _cache[str(path)]


def clear_cache() -> None:
    """Forget loaded datasets (used by the tests)."""
    _cache.clear()


# ---------------------------------------------------------------------------
# Turning form numbers into a forecast
# ---------------------------------------------------------------------------


def top_scorelines(home_xg: float, away_xg: float) -> List[Scoreline]:
    """The 5 most likely final scores, from the same Poisson grid the live replay uses."""
    grid = scoreline_grid(home_xg, away_xg)
    total = sum(grid.values())  # the grid stops at 10 goals, so rescale to sum to 1
    best = sorted(grid.items(), key=lambda item: item[1], reverse=True)[:TOP_SCORELINES]
    return [Scoreline(home_goals=i, away_goals=j, prob=p / total) for (i, j), p in best]


def forecast_from_form(
    league: str,
    home_team: str,
    away_team: str,
    form: Dict[str, Optional[float]],
) -> Tuple[float, float, Tuple[float, float, float], List[Scoreline], str]:
    """Expected goals, (home win, draw, away win), top scorelines and the model label.

    Missing numbers go to the model as NaN, which its imputer fills like in training.
    """
    for_model = {name: (float("nan") if form[name] is None else form[name]) for name in NUMERIC_FEATURES}
    home_xg, away_xg = predict_pre_match(league, home_team, away_team, for_model)
    label = describe_pre_match(for_model)
    # At kickoff: 0-0 and the whole match to play (the same call the live replay makes).
    probs = outcome_probs(0, 0, home_xg, away_xg, 1.0)
    return home_xg, away_xg, probs, top_scorelines(home_xg, away_xg), label


def _build_forecast(
    home_team: str,
    away_team: str,
    form: Dict[str, Optional[float]],
    league: str,
    form_as_of: str,
    home_form_as_of: str,
    away_form_as_of: str,
    fixture: Optional[PrematchFixture],
) -> PrematchForecast:
    """Run the model on the form numbers and package the answer."""
    home_xg, away_xg, probs, scorelines, label = forecast_from_form(league, home_team, away_team, form)
    return PrematchForecast(
        home_team=home_team,
        away_team=away_team,
        fixture=fixture,
        form_as_of=form_as_of,
        home_form_as_of=home_form_as_of,
        away_form_as_of=away_form_as_of,
        home_xg=home_xg,
        away_xg=away_xg,
        home_win_prob=probs[0],
        draw_prob=probs[1],
        away_win_prob=probs[2],
        top_scorelines=scorelines,
        features=form,
        model_label=label,
        trained_model_used=(label == TRAINED_MODEL_LABEL),
    )


# ---------------------------------------------------------------------------
# Real fixtures
# ---------------------------------------------------------------------------


def _fixture_summary(row: pd.Series) -> PrematchFixture:
    """One dataset row as a PrematchFixture (date, teams, real final score)."""
    return PrematchFixture(
        id=row["fixture_id"],
        date=row["Time_Date"].strftime("%Y-%m-%d"),
        season=row["season"],
        home_team=row["home_team"],
        away_team=row["away_team"],
        home_score=int(row["home_score"]),
        away_score=int(row["away_score"]),
    )


def list_fixtures(
    data: PrematchData, team: Optional[str] = None, season: Optional[str] = None, limit: int = 50
) -> List[PrematchFixture]:
    """Matches that can be forecast, newest first, filtered by part of a team name and/or season."""
    rows = data.fixtures
    if season:
        rows = rows[rows["season"] == season]
    if team:
        needle = team.strip().lower()
        home = rows["home_team"].str.lower().str.contains(needle, regex=False)
        away = rows["away_team"].str.lower().str.contains(needle, regex=False)
        rows = rows[home | away]
    rows = rows.sort_values("Time_Date", ascending=False, kind="mergesort").head(limit)
    return [_fixture_summary(row) for _, row in rows.iterrows()]


def fixture_forecast(data: PrematchData, fixture_id: str) -> Optional[PrematchForecast]:
    """The forecast for one real match, from the form going INTO it. None if the id is unknown."""
    if fixture_id not in data.fixtures.index:
        return None
    row = data.fixtures.loc[fixture_id]
    form = {name: _number_or_none(row[name]) for name in NUMERIC_FEATURES}
    # The form only counts games before this date (the rolling averages are shifted by one).
    date = row["Time_Date"].strftime("%Y-%m-%d")
    return _build_forecast(
        row["home_team"], row["away_team"], form, row["League"],
        form_as_of=date, home_form_as_of=date, away_form_as_of=date,
        fixture=_fixture_summary(row),
    )


# ---------------------------------------------------------------------------
# Made-up matchups between any two teams
# ---------------------------------------------------------------------------

# Raw team-log column -> feature name without "home_"/"away_", e.g. "goals_for" -> "att_5".
RAW_TO_FEATURE = {raw: ROLLING_TO_FEATURE[rolling] for rolling, raw in ROLLING_SOURCE.items()}


def team_names(data: PrematchData, include_all: bool = False) -> List[str]:
    """Teams in the newest season (the default), or every team in the dataset, A to Z."""
    matches = data.matches
    if not include_all:
        matches = matches[matches["season"] == matches["season"].max()]
    return sorted(set(matches["home_team"]) | set(matches["away_team"]))


def find_team(data: PrematchData, name: str) -> Optional[str]:
    """The team's name as the data spells it (any upper/lower case), or None if unknown."""
    wanted = name.strip().lower()
    for team in team_names(data, include_all=True):
        if team.lower() == wanted:
            return team
    return None


def latest_form(data: PrematchData, team: str) -> Tuple[Dict[str, Optional[float]], str]:
    """A team's averages over its last 5 games in the data, and the date of the last one.

    This is the form going into the team's NEXT game, the same numbers the
    rolling (shifted) averages would give a match played after the data ends.
    """
    games = data.team_log[data.team_log["team"] == team].sort_values("Time_Date").tail(5)
    averages = games[RAW_TEAM_COLS].mean()  # skips missing stats, like the rolling mean does
    form = {RAW_TO_FEATURE[raw]: _number_or_none(averages[raw]) for raw in RAW_TEAM_COLS}
    return form, games["Time_Date"].max().strftime("%Y-%m-%d")


def matchup_forecast(data: PrematchData, home: str, away: str) -> PrematchForecast:
    """Forecast a made-up match from each team's most recent form.

    Raises ValueError with a readable message if a team is unknown or both are the same.
    """
    home_team = find_team(data, home)
    away_team = find_team(data, away)
    for given, found in [(home, home_team), (away, away_team)]:
        if found is None:
            raise ValueError(f"Unknown team '{given}'. See /prematch/teams?all=true for the names.")
    if home_team == away_team:
        raise ValueError("Pick two different teams.")

    home_form, home_date = latest_form(data, home_team)
    away_form, away_date = latest_form(data, away_team)
    # The home team's numbers go in the home_ columns, the away team's in the away_ columns.
    form = {}
    for name in NUMERIC_FEATURES:
        side, short = name.split("_", 1)
        form[name] = home_form[short] if side == "home" else away_form[short]

    league = data.matches["League"].iloc[-1]
    return _build_forecast(
        home_team, away_team, form, league,
        form_as_of=max(home_date, away_date), home_form_as_of=home_date, away_form_as_of=away_date,
        fixture=None,
    )


# ---------------------------------------------------------------------------
# Summary for the page
# ---------------------------------------------------------------------------


def season_counts(data: PrematchData) -> List[Tuple[str, int]]:
    """(season, number of fixtures that can be forecast), newest season first."""
    counts = data.fixtures.groupby("season").size()
    return sorted(((season, int(n)) for season, n in counts.items()), reverse=True)


def newest_full_season(data: PrematchData) -> Optional[str]:
    """The newest season with a full set of matches (the last season in the data is partial)."""
    counts = data.matches.groupby("season").size()
    full = [season for season, n in counts.items() if n >= FULL_SEASON_MATCHES]
    return max(full) if full else None


def _result(home: float, draw: float, away: float) -> str:
    """'home', 'draw' or 'away': whichever is largest."""
    best = max(home, draw, away)
    if best == home:
        return "home"
    return "draw" if best == draw else "away"


def season_accuracy(data: PrematchData) -> Dict[str, object]:
    """How often the model's most likely result matched the real one, over the newest full season.

    Calculated once and cached (about 380 forecasts). This is IN-SAMPLE: the
    model was fitted on these matches.
    """
    if data._accuracy is None:
        season = newest_full_season(data)
        rows = data.fixtures[data.fixtures["season"] == season] if season else data.fixtures.iloc[:0]
        correct = 0
        for _, row in rows.iterrows():
            form = {name: float(row[name]) for name in NUMERIC_FEATURES}
            _, _, probs, _, _ = forecast_from_form(row["League"], row["home_team"], row["away_team"], form)
            real = _result(
                float(row["home_score"] > row["away_score"]),
                float(row["home_score"] == row["away_score"]),
                float(row["home_score"] < row["away_score"]),
            )
            correct += int(_result(*probs) == real)
        data._accuracy = {"season": season, "matches": int(len(rows)), "correct": correct}
    return data._accuracy


def current_label() -> Tuple[str, bool]:
    """The label the forecasts use right now, and whether it is the trained model."""
    label = describe_pre_match({})  # any features dict: "trained model" or "fallback"
    return label, label != STAND_IN_LABEL
