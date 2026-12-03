"""Tests for the pre-match forecasts (app/prematch.py and the /prematch endpoints).

They use a tiny hand-made CSV with the same columns as PremierLeague.csv and,
where a model is needed, the fake model from test_model.py. No real files.

The fake CSV (dates deliberately NOT in order in the file):
    2024-08-10  Chelsea\\n2 3-0 Arsenal      <- "Chelsea\\n2" must become "Chelsea"
    2024-08-17  Arsenal    1-1 Everton
    2024-08-24  Everton    0-2 Chelsea      (written first in the file)
    2024-08-31  Chelsea    9-0 Arsenal      <- huge score: must not leak into its own form
    2024-09-07  Arsenal    2-1 Chelsea
"""
import csv

import joblib
import pytest
from fastapi.testclient import TestClient

from app import model, prematch
from app.main import app
from tests.test_model import FakeModel

client = TestClient(app)

COLUMNS = [
    "League", "home_team", "away_team", "home_score", "away_score", "Time_Date",
    "Shots_on_Goal_Home", "Shots_on_Goal_away", "Shots_off_Goal_Home", "Shots_off_Goal_away",
    "Corner_Kicks_Home", "Corner_Kicks_away",
]
# (home, away, home goals, away goals, date, home SoT, away SoT, home off, away off, home corners, away corners)
ROWS = [
    ("Everton", "Chelsea", 0, 2, "2024-08-24", 2, 6, 3, 4, 3, 7),
    ("Chelsea\n2", "Arsenal", 3, 0, "2024-08-10", 7, 2, 5, 3, 8, 2),
    ("Arsenal", "Everton", 1, 1, "2024-08-17", 4, 4, 6, 5, 5, 4),
    ("Chelsea ", "Arsenal", 9, 0, "2024-08-31", 12, 1, 6, 2, 10, 1),
    ("Arsenal", "Chelsea", 2, 1, "2024-09-07", 5, 3, 4, 4, 6, 5),
]


def _write_csv(path) -> None:
    """Write the fake dataset in the same column layout as PremierLeague.csv."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for home, away, hg, ag, date, hsot, asot, hoff, aoff, hc, ac in ROWS:
            writer.writerow(["Premier league", home, away, hg, ag, date, hsot, asot, hoff, aoff, hc, ac])


@pytest.fixture(autouse=True)
def fake_csv(tmp_path, monkeypatch):
    """Point the app at the fake CSV, and forget any dataset loaded by an earlier test."""
    path = tmp_path / "PremierLeague.csv"
    _write_csv(path)
    monkeypatch.setenv("PREMIER_LEAGUE_CSV", str(path))
    prematch.clear_cache()
    yield path
    prematch.clear_cache()
    model.load_model()  # back to "no model file" for the other tests


def _fixture_id(home: str, away: str, date: str) -> str:
    """Find a fixture's id in the list endpoint."""
    for f in client.get("/prematch/fixtures").json():
        if (f["home_team"], f["away_team"], f["date"]) == (home, away, date):
            return f["id"]
    raise AssertionError(f"{home} v {away} on {date} not listed")


def test_team_names_are_cleaned():
    """'Chelsea\\n2' and 'Chelsea ' are the same team as 'Chelsea'."""
    teams = set(prematch.get_data().team_log["team"])
    assert teams == {"Arsenal", "Chelsea", "Everton"}


def test_fixtures_newest_first_with_real_scores():
    """Only matches where both teams have earlier games are listed, newest first, with the score."""
    fixtures = client.get("/prematch/fixtures").json()
    dates = [f["date"] for f in fixtures]
    # 2024-08-10 is everyone's first game, and Everton's first game is 2024-08-17: no form yet.
    assert dates == ["2024-09-07", "2024-08-31", "2024-08-24"]
    assert fixtures[1]["home_team"] == "Chelsea"
    assert (fixtures[1]["home_score"], fixtures[1]["away_score"]) == (9, 0)
    assert fixtures[0]["season"] == "2024/2025"


def test_fixture_filters():
    """Team search is part of a name in any case; season must match exactly."""
    assert len(client.get("/prematch/fixtures", params={"team": "EVER"}).json()) == 1
    assert client.get("/prematch/fixtures", params={"season": "2023/2024"}).json() == []
    assert len(client.get("/prematch/fixtures", params={"limit": 2}).json()) == 2


def test_no_leakage_form_uses_only_earlier_games():
    """Chelsea 9-0 Arsenal: Chelsea's form going in is only its 2 earlier games (3 and 2 goals)."""
    fixture_id = _fixture_id("Chelsea", "Arsenal", "2024-08-31")
    forecast = client.get(f"/prematch/fixtures/{fixture_id}/forecast").json()
    form = forecast["features"]
    assert form["home_att_5"] == pytest.approx((3 + 2) / 2)  # not including the 9
    assert form["home_def_5"] == pytest.approx(0.0)
    assert form["away_att_5"] == pytest.approx((0 + 1) / 2)  # Arsenal: 0 v Chelsea, 1 v Everton
    # Total shots = on + off target: Chelsea had 7+5 and 6+4.
    assert form["home_shots_for_5"] == pytest.approx((12 + 10) / 2)
    assert forecast["form_as_of"] == "2024-08-31"
    assert forecast["fixture"]["home_score"] == 9


def test_fixture_forecast_with_fake_model(tmp_path):
    """With a model loaded: its numbers are used, probabilities add to 1, scorelines are sorted."""
    joblib.dump({"model": FakeModel(1.6, 1.1)}, tmp_path / "fake.joblib")
    model.load_model(str(tmp_path / "fake.joblib"))

    fixture_id = _fixture_id("Arsenal", "Chelsea", "2024-09-07")
    f = client.get(f"/prematch/fixtures/{fixture_id}/forecast").json()
    assert (f["home_xg"], f["away_xg"]) == (1.6, 1.1)
    assert f["trained_model_used"] is True
    assert f["model_label"] == model.TRAINED_MODEL_LABEL
    assert f["home_win_prob"] + f["draw_prob"] + f["away_win_prob"] == pytest.approx(1.0)
    probs = [s["prob"] for s in f["top_scorelines"]]
    assert len(probs) == 5 and probs == sorted(probs, reverse=True)
    assert (f["top_scorelines"][0]["home_goals"], f["top_scorelines"][0]["away_goals"]) == (1, 1)
    assert len(f["features"]) == 16


def test_fixture_forecast_without_model_says_fallback():
    """No model file (the test default): the labelled fallback is used and the response says so."""
    fixture_id = _fixture_id("Arsenal", "Chelsea", "2024-09-07")
    f = client.get(f"/prematch/fixtures/{fixture_id}/forecast").json()
    assert f["trained_model_used"] is False
    assert f["model_label"] == model.STAND_IN_LABEL
    # Fallback, home: (Arsenal scored 0, 1, 0 -> 1/3 a game + Chelsea conceded 0) / 2 = 0.17 -> 0.3.
    assert f["home_xg"] == pytest.approx(0.3)
    # Away: (Chelsea scored 3, 2, 9 -> 4.67 + Arsenal conceded 3, 1, 9 -> 4.33) / 2 = 4.5 -> 4.0.
    assert f["away_xg"] == pytest.approx(4.0)


def test_unknown_fixture_is_404():
    """An id that isn't in the list gives a readable 404."""
    response = client.get("/prematch/fixtures/99999/forecast")
    assert response.status_code == 404
    assert "No fixture" in response.json()["detail"]


def test_info_lists_seasons_and_dates():
    """/prematch/info says the dataset is loaded and gives the date range and seasons."""
    info = client.get("/prematch/info").json()
    assert info["available"] is True
    assert (info["date_from"], info["date_to"]) == ("2024-08-10", "2024-09-07")
    assert info["seasons"] == [{"season": "2024/2025", "fixtures": 3}]
    assert info["fixtures"] == 3
    assert info["accuracy_season"] is None  # no full season in 5 matches


def test_missing_csv_gives_clear_message(tmp_path, monkeypatch):
    """No CSV: /prematch/info explains, the other endpoints give 503, and the replay still works."""
    monkeypatch.setenv("PREMIER_LEAGUE_CSV", str(tmp_path / "nope.csv"))
    info = client.get("/prematch/info").json()
    assert info["available"] is False
    assert "dataset not available" in info["message"]

    response = client.get("/prematch/fixtures")
    assert response.status_code == 503
    assert "dataset not available" in response.json()["detail"]

    assert client.get("/matches").status_code == 200  # the live replay is unaffected


# ---------------------------------------------------------------------------
# Made-up matchups (Pick any two teams)
# ---------------------------------------------------------------------------


def test_teams_endpoint():
    """Cleaned display names, A to Z. The fake data is all one season, so both lists match."""
    assert client.get("/prematch/teams").json() == ["Arsenal", "Chelsea", "Everton"]
    assert client.get("/prematch/teams", params={"all": "true"}).json() == ["Arsenal", "Chelsea", "Everton"]


def test_matchup_uses_each_teams_latest_form():
    """Chelsea's last games: 3, 2, 9, 1 goals (all 4 it played); Everton's last game was 2024-08-24."""
    f = client.get("/prematch/forecast", params={"home": "chelsea", "away": "Everton"}).json()
    assert (f["home_team"], f["away_team"]) == ("Chelsea", "Everton")
    assert f["fixture"] is None
    assert f["features"]["home_att_5"] == pytest.approx((3 + 2 + 9 + 1) / 4)
    assert f["features"]["away_att_5"] == pytest.approx((1 + 0) / 2)  # Everton: 1 v Arsenal, 0 v Chelsea
    assert f["home_form_as_of"] == "2024-09-07"
    assert f["away_form_as_of"] == "2024-08-24"
    assert f["form_as_of"] == "2024-09-07"
    assert f["home_win_prob"] + f["draw_prob"] + f["away_win_prob"] == pytest.approx(1.0)


def test_matchup_home_and_away_columns_swap():
    """Swapping home and away swaps which team's form goes in the home_ columns."""
    a = client.get("/prematch/forecast", params={"home": "Chelsea", "away": "Arsenal"}).json()["features"]
    b = client.get("/prematch/forecast", params={"home": "Arsenal", "away": "Chelsea"}).json()["features"]
    assert a["home_att_5"] == b["away_att_5"]
    assert a["away_corners_against_5"] == b["home_corners_against_5"]


def test_matchup_bad_input_is_400():
    """Same team twice, or an unknown name, gives a clear 400; a missing name gives 422."""
    same = client.get("/prematch/forecast", params={"home": "Arsenal", "away": "ARSENAL"})
    assert same.status_code == 400
    assert "two different teams" in same.json()["detail"]

    unknown = client.get("/prematch/forecast", params={"home": "Arsenal", "away": "Narnia FC"})
    assert unknown.status_code == 400
    assert "Unknown team 'Narnia FC'" in unknown.json()["detail"]

    assert client.get("/prematch/forecast", params={"home": "Arsenal"}).status_code == 422


def test_matchup_missing_csv_is_503(tmp_path, monkeypatch):
    """No CSV: the matchup and team endpoints say the dataset is not available."""
    monkeypatch.setenv("PREMIER_LEAGUE_CSV", str(tmp_path / "nope.csv"))
    for url in ["/prematch/teams", "/prematch/forecast?home=Arsenal&away=Chelsea"]:
        response = client.get(url)
        assert response.status_code == 503
        assert "dataset not available" in response.json()["detail"]
