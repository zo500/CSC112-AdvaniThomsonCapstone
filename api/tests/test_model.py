"""Tests for loading and using the trained pre-match model (Phase 8).

Most tests use a tiny fake model saved with joblib, so no real model file is
needed. The last test uses the real models/prem_poisson_live.joblib only if
it exists on this computer.
"""
import json

import joblib
import pytest
from fastapi.testclient import TestClient

from app import model
from app.main import app
from tests.test_live import FEATURES

client = TestClient(app)

# The 20 Premier League 2015/16 teams, spelled as StatsBomb spells them.
PL_2015_16_TEAMS = [
    "AFC Bournemouth", "Arsenal", "Aston Villa", "Chelsea", "Crystal Palace", "Everton",
    "Leicester City", "Liverpool", "Manchester City", "Manchester United", "Newcastle United",
    "Norwich City", "Southampton", "Stoke City", "Sunderland", "Swansea City",
    "Tottenham Hotspur", "Watford", "West Bromwich Albion", "West Ham United",
]


class FakeModel:
    """Stands in for the sklearn pipeline: remembers its input and returns fixed goals."""

    def __init__(self, home: float, away: float):
        self.home = home
        self.away = away
        self.last_input = None

    def predict(self, X):
        """Return [[home, away]] for the one row, like the real MultiOutputRegressor."""
        self.last_input = X
        return [[self.home, self.away]]


class BrokenModel:
    """A model that loads fine but fails when asked to predict."""

    def predict(self, X):
        """Always fail, like a model trained with different column names."""
        raise ValueError("columns are missing")


def _save(tmp_path, contents) -> str:
    """Save an artifact dict with joblib and return the path."""
    path = str(tmp_path / "fake_model.joblib")
    joblib.dump(contents, path)
    return path


@pytest.fixture(autouse=True)
def back_to_no_model():
    """After each test, reload from MODEL_PATH (a missing file in tests) so others see the fallback."""
    yield
    model.load_model()


def test_fake_model_is_used_with_the_right_input(tmp_path):
    """The model gets one row: League, mapped team names and the 16 form numbers."""
    fake = FakeModel(1.8, 0.9)
    assert model.load_model(_save(tmp_path, {"model": fake, "team_stats": {}, "fallback_stats": {}}))

    assert model.predict_pre_match("Premier League", "Manchester United", "Arsenal", FEATURES) == (1.8, 0.9)
    assert model.describe_pre_match(FEATURES) == model.TRAINED_MODEL_LABEL

    row = model._model.last_input  # the loaded copy (joblib makes a new object, not `fake`)
    assert len(row) == 1
    assert list(row.columns) == ["League", "home_team", "away_team"] + model.NUMERIC_FEATURES
    assert row["home_team"][0] == "Manchester Utd"  # StatsBomb name mapped to the training name
    assert row["away_team"][0] == "Arsenal"         # same in both, unchanged
    assert row["home_sot_for_5"][0] == FEATURES["home_sot_for_5"]


def test_fake_model_output_is_clamped(tmp_path):
    """Silly model outputs are kept inside 0.3 to 4.0."""
    model.load_model(_save(tmp_path, {"model": FakeModel(9.0, 0.01)}))
    assert model.predict_pre_match("Premier League", "A", "B", FEATURES) == (4.0, 0.3)


def test_no_features_still_gives_the_default(tmp_path):
    """The original contract: no features means 1.5 and 1.2, even with a model loaded."""
    model.load_model(_save(tmp_path, {"model": FakeModel(2.0, 2.0)}))
    assert model.predict_pre_match("Premier League", "A", "B") == (1.5, 1.2)


def test_known_name_is_kept(monkeypatch):
    """If the loaded model already knows the StatsBomb spelling, it is used as it is."""
    monkeypatch.setattr(model, "_known_teams", {"Manchester United"})
    assert model.training_team_name("Manchester United") == "Manchester United"
    monkeypatch.setattr(model, "_known_teams", {"Manchester Utd"})
    assert model.training_team_name("Manchester United") == "Manchester Utd"


def test_league_name_matches_case_insensitively(monkeypatch):
    """StatsBomb's "Premier League" becomes the training file's "Premier league"."""
    monkeypatch.setattr(model, "_known_leagues", {"Premier league"})
    assert model.training_league_name("Premier League") == "Premier league"
    assert model.training_league_name("La Liga") == "La Liga"  # unknown: left as it is
    monkeypatch.setattr(model, "_known_leagues", None)          # model shape unknown
    assert model.training_league_name("Premier League") == "Premier League"


def test_missing_file_falls_back(tmp_path):
    """No file: the form-based estimate is used and the reason is reported."""
    assert not model.load_model(str(tmp_path / "nope.joblib"))
    assert model.model_status()["model_loaded"] is False
    assert "No model file" in model.model_status()["load_error"]
    assert model.describe_pre_match(FEATURES) == model.STAND_IN_LABEL
    assert model.predict_pre_match("PL", "A", "B", FEATURES) == pytest.approx((1.7, 1.2))


def test_broken_file_falls_back(tmp_path):
    """A file that is not a joblib artifact (or has no 'model') does not crash the API."""
    garbage = tmp_path / "garbage.joblib"
    garbage.write_bytes(b"this is not a model")
    assert not model.load_model(str(garbage))
    assert not model.load_model(_save(tmp_path, {"team_stats": {}}))  # no "model" key
    assert model.describe_pre_match(FEATURES) == model.STAND_IN_LABEL


def test_model_that_cannot_predict_falls_back(tmp_path):
    """If predict() fails, we switch to the fallback and the label says so."""
    model.load_model(_save(tmp_path, {"model": BrokenModel()}))
    assert model.predict_pre_match("PL", "A", "B", FEATURES) == pytest.approx((1.7, 1.2))
    assert model.describe_pre_match(FEATURES) == model.STAND_IN_LABEL
    assert "could not make a prediction" in model.model_status()["load_error"]


def test_prediction_endpoint_uses_the_model(tmp_path):
    """The API's forecast comes from the loaded model and is labelled as such."""
    model.load_model(_save(tmp_path, {"model": FakeModel(2.5, 0.5)}))
    details = client.get("/matches/3754217/prediction", params={"minute": 0}).json()["details"]
    assert details["pre_match_model"] == model.TRAINED_MODEL_LABEL
    assert details["pre_match_home_xg"] == pytest.approx(2.5)
    assert details["pre_match_away_xg"] == pytest.approx(0.5)


def test_model_info_endpoint(tmp_path, monkeypatch):
    """/model/info returns model_info.json plus whether the model is loaded."""
    info_path = tmp_path / "model_info.json"
    info_path.write_text(json.dumps({"training_matches": 10, "best_alpha": 0.1}))
    monkeypatch.setenv("MODEL_INFO_PATH", str(info_path))
    body = client.get("/model/info").json()
    assert body["training_matches"] == 10
    assert body["info_found"] is True
    assert body["model_loaded"] is False  # tests run without the model file

    monkeypatch.setenv("MODEL_INFO_PATH", str(tmp_path / "missing.json"))
    body = client.get("/model/info").json()
    assert body["info_found"] is False
    assert "load_error" in body


@pytest.mark.skipif(not model.DEFAULT_MODEL_PATH.exists(), reason="real model file not built here")
def test_real_model_file():
    """The real trained file loads, knows all 20 teams and gives sensible, varying forecasts."""
    assert model.load_model(str(model.DEFAULT_MODEL_PATH))
    assert model.training_league_name("Premier League") in model._known_leagues
    for team in PL_2015_16_TEAMS:
        assert model.training_team_name(team) in model._known_teams, team

    strong = model.predict_trained("Premier League", "Arsenal", "Watford", FEATURES)
    swapped = dict(FEATURES)
    for name in ["att_5", "def_5", "sot_for_5", "sot_against_5"]:
        swapped["home_" + name], swapped["away_" + name] = FEATURES["away_" + name], FEATURES["home_" + name]
    other = model.predict_trained("Premier League", "Arsenal", "Watford", swapped)
    assert strong != other
    for xg in strong + other:
        assert 0.3 <= xg <= 4.0
