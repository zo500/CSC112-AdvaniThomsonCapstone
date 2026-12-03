"""Tests for the match endpoints, the stream and the page.

They run on the hand-made fixture bank that conftest.py builds:
- 3754217 Chelsea 2-0 Arsenal, replay ends at minute 98
- 9003    Liverpool 1-0 Everton, replay ends at minute 90
"""
import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

CHELSEA_ARSENAL = "3754217"   # final minute 98
LIVERPOOL_EVERTON = "9003"    # final minute 90


def _stream_minutes(match_id: str, params: dict) -> list:
    """Call a match's stream and return the list of minutes it sent."""
    response = client.get(f"/matches/{match_id}/stream", params=params)
    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    return [json.loads(line[len("data: "):])["minute"] for line in lines]


def test_root_and_health():
    """The welcome message points to the page, and /health answers."""
    assert "/ui" in client.get("/").json()["message"]
    assert client.get("/health").json() == {"status": "ok"}


def test_prediction_default_minute_is_full_time():
    """No minute given means the last minute: Chelsea won 2-0."""
    response = client.get(f"/matches/{CHELSEA_ARSENAL}/prediction")
    assert response.status_code == 200
    body = response.json()
    assert body["minute"] == 98
    assert (body["home_goals_now"], body["away_goals_now"]) == (2, 0)
    assert body["home_win_prob"] == 1.0


def test_prediction_at_a_minute():
    """Asking for minute 30 gives a forecast for minute 30."""
    response = client.get(f"/matches/{CHELSEA_ARSENAL}/prediction", params={"minute": 30})
    assert response.status_code == 200
    assert response.json()["minute"] == 30


def test_unknown_match_is_404():
    """A match id we don't have returns 404 with a clear message."""
    for url in ["/matches/999/prediction", "/matches/999/stream"]:
        response = client.get(url)
        assert response.status_code == 404
        assert "No match with id" in response.json()["detail"]


def test_bad_minute_is_rejected():
    """A negative minute gives 422 and a minute past full time gives 400."""
    url = f"/matches/{CHELSEA_ARSENAL}/prediction"
    assert client.get(url, params={"minute": -1}).status_code == 422
    assert client.get(url, params={"minute": 200}).status_code == 400


def test_bad_speed_is_rejected():
    """speed must be greater than 0."""
    url = f"/matches/{CHELSEA_ARSENAL}/stream"
    assert client.get(url, params={"speed": 0}).status_code == 422
    assert client.get(url, params={"speed": -2}).status_code == 422


def test_stream_sends_one_event_per_minute():
    """Liverpool v Everton lasts 90 minutes, so the stream sends minutes 0..90 (91 events)."""
    response = client.get(f"/matches/{LIVERPOOL_EVERTON}/stream", params={"speed": 0.001})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert _stream_minutes(LIVERPOOL_EVERTON, {"speed": 0.001}) == list(range(0, 91))


def test_stream_start_resumes_from_a_minute():
    """start=85 sends only minutes 85..90."""
    assert _stream_minutes(LIVERPOOL_EVERTON, {"speed": 0.001, "start": 85}) == [85, 86, 87, 88, 89, 90]


def test_stream_start_at_final_minute_sends_one_event():
    """start equal to the final minute is allowed and sends just that minute."""
    assert _stream_minutes(LIVERPOOL_EVERTON, {"speed": 0.001, "start": 90}) == [90]


def test_stream_bad_start_is_rejected():
    """A negative start gives 422 and a start past full time gives 400."""
    url = f"/matches/{LIVERPOOL_EVERTON}/stream"
    assert client.get(url, params={"start": -1}).status_code == 422
    response = client.get(url, params={"start": 91})
    assert response.status_code == 400
    assert "past the latest minute" in response.json()["detail"]


def test_ui_page_is_served():
    """/ui returns the HTML page, with the StatsBomb credit."""
    response = client.get("/ui")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Live Match Predictor" in response.text
    assert "github.com/statsbomb/open-data" in response.text


def test_removed_endpoints_are_gone():
    """The cleanup removed /matches/live, /team-form and /predict/pre-match."""
    assert client.get("/matches/live").status_code == 404
    assert client.get("/team-form", params={"league": "x", "home_team": "a", "away_team": "b"}).status_code == 404
    assert client.get("/predict/pre-match").status_code == 404
