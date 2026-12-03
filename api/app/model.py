"""Pre-match model: expected goals for each team over the whole match.

The trained model is a Poisson regression saved by scripts/train_pl_model.py
as models/prem_poisson_live.joblib. The file holds a dict:
    {"model": <sklearn Pipeline>, "team_stats": {...}, "fallback_stats": {...}}
Only "model" is used here, because every match in the bank already carries its
own 16 rolling-form features. The same loader also accepts our original saved
file from the training notebook, which has the same layout.

Which method is used:
1. No features given: fixed default numbers 1.5 and 1.2 (kept so the original
   contract still works for any caller that does not pass features).
2. Features given and the model file loaded: the trained model.
3. Features given but the model file is missing or broken: a simple
   form-based estimate,
       home xG = (home attack + away defence) / 2
       away xG = (away attack + home defence) / 2
   and the page says the trained model could not be loaded.
Every answer is clamped to 0.3 - 4.0.
"""
import os
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import joblib
import pandas as pd

# The 16 numeric inputs, in the order the model was trained with (shared with training).
from app.features import NUMERIC_FEATURES

# Labels shown on the page ("How: ...") so viewers know which method made the forecast.
PLACEHOLDER_LABEL = "Fixed default numbers 1.5 and 1.2 (no form numbers were given)"
STAND_IN_LABEL = "Simple form-based estimate (the trained model could not be loaded)"
TRAINED_MODEL_LABEL = "Poisson regression model, trained on Premier League 2000-2025 match data"

MIN_XG = 0.3
MAX_XG = 4.0

# The model file. The MODEL_PATH environment variable can point somewhere else
# (for example our original file from the notebook, or a tiny fake one in the tests).
DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models" / "prem_poisson_live.joblib"

# StatsBomb team name -> the name used in the training CSV.
# Checked for all 20 Premier League 2015/16 teams; the other 10 are spelled the same.
TEAM_NAME_MAP = {
    "AFC Bournemouth": "Bournemouth",
    "Leicester City": "Leicester",
    "Manchester United": "Manchester Utd",
    "Newcastle United": "Newcastle",
    "Norwich City": "Norwich",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",
    "Tottenham Hotspur": "Tottenham",
    "West Bromwich Albion": "West Brom",
    "West Ham United": "West Ham",
}

# What was loaded. Filled in by load_model() when this module is imported.
_model = None                     # the sklearn pipeline, or None
_known_teams: Optional[Set[str]] = None  # team names the model saw in training (if readable)
_known_leagues: Optional[Set[str]] = None  # league names the model saw, e.g. {"Premier league"}
_load_error: Optional[str] = None  # why the model is not being used, if it isn't
_model_path: str = ""


def _clamp(value: float) -> float:
    """Keep an expected-goals number inside 0.3 to 4.0 so odd form can't give silly values."""
    return max(MIN_XG, min(MAX_XG, value))


def _read_known_names(model) -> Tuple[Optional[Set[str]], Optional[Set[str]]]:
    """(league names, team names) the model's one-hot encoder learned.

    Returns (None, None) if the model is shaped differently and we can't tell.
    """
    try:
        onehot = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
        # Categories are in the order League, home_team, away_team.
        leagues = set(onehot.categories_[0])
        teams = set(onehot.categories_[1]) | set(onehot.categories_[2])
        return leagues, teams
    except (AttributeError, KeyError, IndexError, TypeError):
        return None, None


def load_model(path: Optional[str] = None) -> bool:
    """Load the model file. Return True if it worked.

    On any problem (missing file, wrong contents, a version that won't
    unpickle) we remember why and fall back to the form-based estimate,
    so the API still starts.
    """
    global _model, _known_teams, _known_leagues, _load_error, _model_path
    _model_path = path or os.environ.get("MODEL_PATH") or str(DEFAULT_MODEL_PATH)
    _model, _known_teams, _known_leagues, _load_error = None, None, None, None

    if not Path(_model_path).exists():
        _load_error = f"No model file at {_model_path}. Run scripts/train_pl_model.py."
        print(_load_error)
        return False
    try:
        artifact = joblib.load(_model_path)
        model = artifact["model"]
        if not hasattr(model, "predict"):
            raise TypeError("artifact['model'] has no predict()")
    except Exception as err:  # any load problem means: use the fallback, don't crash
        _load_error = f"Could not load {_model_path}: {err}"
        print(_load_error)
        return False

    _model = model
    _known_leagues, _known_teams = _read_known_names(model)
    return True


def model_status() -> Dict[str, object]:
    """Whether the trained model is in use, where it came from, and why not if it isn't."""
    return {"model_loaded": _model is not None, "model_path": _model_path, "load_error": _load_error}


def training_team_name(name: str) -> str:
    """Turn a StatsBomb team name into the name the model was trained with.

    If the loaded model already knows the name as it is, keep it (another
    training file may use StatsBomb-style names). Otherwise use the map above.
    An unknown name still works: the encoder ignores it and only the form numbers count.
    """
    if _known_teams is not None and name in _known_teams:
        return name
    return TEAM_NAME_MAP.get(name, name)


def training_league_name(league: str) -> str:
    """Turn our league name into the model's spelling, ignoring upper/lower case.

    This matters: the training file says "Premier league" but StatsBomb says
    "Premier League". An unknown league would be silently ignored by the
    encoder and shift every forecast, so we match it case-insensitively.
    """
    if _known_leagues is None or league in _known_leagues:
        return league
    for known in _known_leagues:
        if known.lower() == league.lower():
            return known
    return league


def _model_input(league: str, home_team: str, away_team: str, features: Dict[str, float]) -> pd.DataFrame:
    """One-row table with the 16 form numbers plus League, home_team and away_team."""
    row = {"League": training_league_name(league), "home_team": training_team_name(home_team), "away_team": training_team_name(away_team)}
    for name in NUMERIC_FEATURES:
        row[name] = features.get(name)  # a missing number becomes NaN and the model's imputer fills it
    return pd.DataFrame([row])


def predict_trained(league: str, home_team: str, away_team: str, features: Dict[str, float]) -> Tuple[float, float]:
    """The trained model's raw (home xG, away xG), not clamped. Needs a loaded model."""
    prediction = _model.predict(_model_input(league, home_team, away_team, features))
    return float(prediction[0][0]), float(prediction[0][1])


def _form_estimate(features: Dict[str, float]) -> Tuple[float, float]:
    """Fallback: average a team's scoring rate with the rate the opponent concedes."""
    home_xg = (features["home_att_5"] + features["away_def_5"]) / 2
    away_xg = (features["away_att_5"] + features["home_def_5"]) / 2
    return home_xg, away_xg


def predict_pre_match(
    league: str,
    home_team: str,
    away_team: str,
    features: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Return the expected goals (home, away) for the whole match.

    `features` (optional) are the 16 rolling-form numbers such as home_att_5.
    Old calls without features keep getting the default 1.5 and 1.2.
    """
    global _model, _load_error
    if features is None:
        return 1.5, 1.2

    if _model is not None:
        try:
            home_xg, away_xg = predict_trained(league, home_team, away_team, features)
            return _clamp(home_xg), _clamp(away_xg)
        except Exception as err:
            # A model that loads but can't predict (e.g. different columns): stop using it.
            _load_error = f"The model could not make a prediction: {err}"
            print(_load_error)
            _model = None

    home_xg, away_xg = _form_estimate(features)
    return _clamp(home_xg), _clamp(away_xg)


def describe_pre_match(features: Optional[Dict[str, float]] = None) -> str:
    """Say in words which pre-match method was used, so the page can show it."""
    if features is None:
        return PLACEHOLDER_LABEL
    return TRAINED_MODEL_LABEL if _model is not None else STAND_IN_LABEL


# Load once when the API starts.
load_model()
