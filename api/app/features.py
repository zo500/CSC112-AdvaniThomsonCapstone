"""Shared feature building: the 16 rolling-form numbers for Premier League matches.

Used by BOTH scripts/train_pl_model.py (to train the model) and
app/prematch.py (to make pre-match forecasts on the page). Keeping one copy
means the forecasts get exactly the same numbers the model was trained on.

Steps (the same as docs/reference/partner_train_model.py, plus two fixes):
1. Read the CSV and drop rows missing the date, a team or the score.
2. Clean team names: remove a stray "\n2" and spaces (e.g. "Chelsea\n2").
3. Parse the real date and sort chronologically (the reference sorted the
   date as text; in PremierLeague.csv the dates are already yyyy-mm-dd).
4. Total shots = on target + off target (blocked shots not counted).
5. A team log (one row per team per match) with 5-match rolling averages,
   shifted by one so a match never sees its own result.
6. Attach the home team's and away team's averages to each match.
"""
import os
from pathlib import Path
from typing import Dict

import pandas as pd

# The cleaned dataset (gitignored). PREMIER_LEAGUE_CSV can point somewhere else.
DEFAULT_CSV = Path(__file__).parent.parent / "data" / "PremierLeague.csv"


def dataset_path() -> Path:
    """Where the Premier League CSV is: PREMIER_LEAGUE_CSV if set, else api/data/PremierLeague.csv."""
    return Path(os.environ.get("PREMIER_LEAGUE_CSV") or str(DEFAULT_CSV))


# The fallback CSV has no League column; this is what PremierLeague.csv calls it.
FALLBACK_LEAGUE = "Premier league"

# The 6 shot and corner columns a match needs for "usable stats".
STAT_COLS = [
    "Shots_on_Goal_Home", "Shots_on_Goal_away", "Shots_off_Goal_Home",
    "Shots_off_Goal_away", "Corner_Kicks_Home", "Corner_Kicks_away",
]

# The fallback CSV's column names -> the reference script's column names.
FALLBACK_TO_REFERENCE = {
    "date": "Time_Date",
    "home_goals": "home_score",
    "away_goals": "away_score",
    "home_shots_on_target": "Shots_on_Goal_Home",
    "away_shots_on_target": "Shots_on_Goal_away",
    "home_shots_off_target": "Shots_off_Goal_Home",
    "away_shots_off_target": "Shots_off_Goal_away",
    "home_corners": "Corner_Kicks_Home",
    "away_corners": "Corner_Kicks_away",
}

# The raw per-match numbers kept for each team (same names as the reference).
RAW_TEAM_COLS = [
    "goals_for", "goals_against",
    "shots_on_goal_for", "shots_on_goal_against",
    "total_shots_for", "total_shots_against",
    "corner_kicks_for", "corner_kicks_against",
]

# Rolling column name -> the feature's name without the "home_"/"away_" prefix.
ROLLING_TO_FEATURE = {
    "rolling_gf_5": "att_5",
    "rolling_ga_5": "def_5",
    "rolling_sot_for_5": "sot_for_5",
    "rolling_sot_against_5": "sot_against_5",
    "rolling_shots_for_5": "shots_for_5",
    "rolling_shots_against_5": "shots_against_5",
    "rolling_corners_for_5": "corners_for_5",
    "rolling_corners_against_5": "corners_against_5",
}
# Which raw column each rolling average is taken over.
ROLLING_SOURCE = {
    "rolling_gf_5": "goals_for",
    "rolling_ga_5": "goals_against",
    "rolling_sot_for_5": "shots_on_goal_for",
    "rolling_sot_against_5": "shots_on_goal_against",
    "rolling_shots_for_5": "total_shots_for",
    "rolling_shots_against_5": "total_shots_against",
    "rolling_corners_for_5": "corner_kicks_for",
    "rolling_corners_against_5": "corner_kicks_against",
}
ROLLING_COLS = list(ROLLING_TO_FEATURE)

CATEGORICAL_FEATURES = ["League", "home_team", "away_team"]
NUMERIC_FEATURES = ["home_" + f for f in ROLLING_TO_FEATURE.values()] + [
    "away_" + f for f in ROLLING_TO_FEATURE.values()
]

def read_csv(csv_path: Path) -> pd.DataFrame:
    """Read PremierLeague.csv as it is, or the fallback CSV renamed to the same column names."""
    df = pd.read_csv(csv_path)
    if "Time_Date" not in df.columns:  # the fallback 2013-2025 file
        df = df.rename(columns=FALLBACK_TO_REFERENCE)
        df["League"] = FALLBACK_LEAGUE
    return df


def clean_team_name(name: str) -> str:
    """Remove a stray "\n2" and spaces, e.g. "Chelsea\n2" -> "Chelsea"."""
    return name.split("\n")[0].strip()


def load_matches(csv_path: Path) -> pd.DataFrame:
    """Read the CSV, clean it like the reference, add total shots, sort by real date."""
    df = read_csv(csv_path)

    required_cols = ["Time_Date", "home_team", "away_team", "home_score", "away_score"]
    df = df.dropna(subset=required_cols).copy()

    # Extra cleaning step (not in the reference): tidy team names.
    df["home_team"] = df["home_team"].map(clean_team_name)
    df["away_team"] = df["away_team"].map(clean_team_name)

    # Parse the real date. The reference sorts Time_Date as text, which only
    # works for year-first dates (this file's are already yyyy-mm-dd).
    df["Time_Date"] = pd.to_datetime(df["Time_Date"])

    # Total shots = on target + off target (blocked shots are not counted), as in the reference.
    df["home_total_shots"] = df["Shots_on_Goal_Home"] + df["Shots_off_Goal_Home"]
    df["away_total_shots"] = df["Shots_on_Goal_away"] + df["Shots_off_Goal_away"]

    # Chronological order. A stable sort keeps the file's order for matches on the same day.
    df = df.sort_values("Time_Date", kind="mergesort").reset_index(drop=True)
    df["match_id"] = df.index
    return df


def build_team_log(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match (home and away rows stacked), with 5-match rolling form.

    Each rolling average is shifted by one, so a match only sees the team's
    EARLIER matches, never its own result.
    """
    home_log = df[
        ["match_id", "Time_Date", "home_team", "home_score", "away_score", "Shots_on_Goal_Home",
         "home_total_shots", "Corner_Kicks_Home", "Shots_on_Goal_away", "away_total_shots",
         "Corner_Kicks_away"]
    ].rename(columns={
        "home_team": "team",
        "home_score": "goals_for",
        "away_score": "goals_against",
        "Shots_on_Goal_Home": "shots_on_goal_for",
        "home_total_shots": "total_shots_for",
        "Corner_Kicks_Home": "corner_kicks_for",
        "Shots_on_Goal_away": "shots_on_goal_against",
        "away_total_shots": "total_shots_against",
        "Corner_Kicks_away": "corner_kicks_against",
    })
    away_log = df[
        ["match_id", "Time_Date", "away_team", "away_score", "home_score", "Shots_on_Goal_away",
         "away_total_shots", "Corner_Kicks_away", "Shots_on_Goal_Home", "home_total_shots",
         "Corner_Kicks_Home"]
    ].rename(columns={
        "away_team": "team",
        "away_score": "goals_for",
        "home_score": "goals_against",
        "Shots_on_Goal_away": "shots_on_goal_for",
        "away_total_shots": "total_shots_for",
        "Corner_Kicks_away": "corner_kicks_for",
        "Shots_on_Goal_Home": "shots_on_goal_against",
        "home_total_shots": "total_shots_against",
        "Corner_Kicks_Home": "corner_kicks_against",
    })

    team_log = pd.concat([home_log, away_log]).sort_values(["team", "Time_Date"])
    for rolling_col, raw_col in ROLLING_SOURCE.items():
        team_log[rolling_col] = team_log.groupby("team")[raw_col].transform(
            lambda s: s.shift(1).rolling(window=5, min_periods=1).mean()
        )
    return team_log


def add_features(df: pd.DataFrame, team_log: pd.DataFrame) -> pd.DataFrame:
    """Attach the home team's and away team's rolling form to each match (16 columns)."""
    for side in ["home", "away"]:
        renames = {col: side + "_" + name for col, name in ROLLING_TO_FEATURE.items()}
        df = df.merge(
            team_log[["match_id", "team"] + ROLLING_COLS],
            left_on=["match_id", side + "_team"],
            right_on=["match_id", "team"],
            validate="one_to_one",
        ).drop(columns=["team"]).rename(columns=renames)
    return df


def stats_coverage(df: pd.DataFrame) -> Dict[str, object]:
    """How many matches have all 6 shot and corner numbers, and their date range.

    Matches without them are still used (as in the reference): their rolling
    form is partly empty and the model's imputer fills the gaps with medians.
    """
    usable = df.dropna(subset=STAT_COLS)
    return {
        "matches_with_stats": int(len(usable)),
        "stats_date_from": usable["Time_Date"].min().strftime("%Y-%m-%d"),
        "stats_date_to": usable["Time_Date"].max().strftime("%Y-%m-%d"),
    }
