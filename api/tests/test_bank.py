"""Tests for the StatsBomb match bank (Phase 7). No download needed: they use
the hand-made fixture in statsbomb_fixture.py."""
import json

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.bank import BankSource
from app.model import STAND_IN_LABEL, predict_pre_match
from app.statsbomb import (
    add_form_features,
    build_match_record,
    build_timeline,
    classify,
    first_half_stoppage,
)
from tests.statsbomb_fixture import all_matches, chelsea_arsenal_events, shot

CHELSEA_ARSENAL = "3754217"


@pytest.fixture
def records():
    """All fixture matches turned into bank records, with form features."""
    built = [build_match_record(meta, events) for meta, events in all_matches()]
    add_form_features(built)
    return {r["id"]: r for r in built}


@pytest.fixture
def bank(tmp_path, records):
    """A BankSource loaded from a bank file written from the fixture."""
    path = tmp_path / "match_bank.json"
    path.write_text(json.dumps({"matches": list(records.values())}))
    return BankSource(str(path))


@pytest.fixture
def client(bank, monkeypatch):
    """A test client whose API uses this file's fixture bank (independent of conftest.py)."""
    monkeypatch.setattr(main, "source", bank)
    return TestClient(main.app)


# ---------- Turning events into a timeline ----------

def test_final_stats_match_the_real_chelsea_arsenal_numbers(records):
    """Chelsea 2-0 Arsenal: goals, shots on target, shots (no blocked) and corners."""
    stats = records[CHELSEA_ARSENAL]["final_stats"]
    assert stats["home"] == {"goals": 2, "shots_on_target": 6, "total_shots": 13, "corners": 5}
    assert stats["away"] == {"goals": 0, "shots_on_target": 2, "total_shots": 7, "corners": 5}


def test_blocked_shots_are_left_out_of_total_shots():
    """Chelsea took 23 shots including 10 blocked, so total_shots is 13."""
    events = chelsea_arsenal_events()
    chelsea_shots = [e for e in events if e["type"]["name"] == "Shot" and e["team"]["name"] == "Chelsea"]
    assert len(chelsea_shots) == 23
    timeline, _ = build_timeline(events, "Chelsea", "Arsenal")
    chelsea_kinds = [t["kind"] for t in timeline if t["team"] == "home"]
    assert chelsea_kinds.count("shot_on_target") + chelsea_kinds.count("goal") == 6
    assert chelsea_kinds.count("shot_off_target") == 7  # 13 - 6


def test_clock_handles_first_half_stoppage(records):
    """1st half ends at 48', so the 2nd half moves 3 minutes later on the replay clock."""
    events = chelsea_arsenal_events()
    assert first_half_stoppage(events) == 3
    timeline = records[CHELSEA_ARSENAL]["timeline"]
    goals = [(t["minute"], t["kind"]) for t in timeline if t["kind"] in ("goal", "own_goal")]
    assert goals == [(55, "goal"), (93, "own_goal")]  # real 52' and 90' of the 2nd half
    assert any(t["minute"] == 47 for t in timeline)      # 1st-half stoppage keeps its minute
    assert records[CHELSEA_ARSENAL]["final_minute"] == 98  # 95' + 3


def test_final_minute_is_at_least_90_and_no_stoppage_means_no_shift(records):
    """Arsenal v Liverpool: 1st half ends at 45', last event at 88'."""
    record = records["9001"]
    assert record["final_minute"] == 90
    assert [t["minute"] for t in record["timeline"] if t["kind"] == "shot_on_target"] == [60]


def test_rare_shot_outcomes_are_classified(records):
    """Saved to Post is on target; Saved Off Target and Post are off target; Blocked is ignored."""
    assert records["9001"]["final_stats"]["home"] == {
        "goals": 1, "shots_on_target": 2, "total_shots": 4, "corners": 1,
    }
    assert classify(shot("Arsenal", 1, 1, "Saved To Post")) == "shot_on_target"  # spec spelling
    assert classify(shot("Arsenal", 1, 1, "Blocked")) is None


def test_unknown_shot_outcome_raises():
    """A new outcome name must stop the build instead of being miscounted."""
    with pytest.raises(ValueError):
        classify(shot("Arsenal", 1, 1, "Into The Car Park"))


def test_own_goal_is_a_goal_but_not_a_shot(records):
    """The own goal gives Chelsea their 2nd goal but no extra shot; Own Goal Against is not counted."""
    timeline = records[CHELSEA_ARSENAL]["timeline"]
    own_goals = [t for t in timeline if t["kind"] == "own_goal"]
    assert own_goals == [{"minute": 93, "team": "home", "kind": "own_goal"}]


# ---------- Form features ----------

def test_form_features_use_only_earlier_matches(records):
    """Each team's first match has no features; later ones average earlier matches only."""
    assert records["9001"]["features"] is None
    assert records["9002"]["features"] is None

    f = records[CHELSEA_ARSENAL]["features"]
    # Chelsea's only earlier match: won 1-0 at Everton, 1 shot (on target), conceded 1 on target.
    assert f["home_att_5"] == 1 and f["home_def_5"] == 0
    assert f["home_sot_for_5"] == 1 and f["home_sot_against_5"] == 1
    assert f["home_shots_for_5"] == 1 and f["home_corners_for_5"] == 0
    # Arsenal's only earlier match: beat Liverpool 1-0 with 2 on target, 4 shots, 1 corner.
    assert f["away_att_5"] == 1 and f["away_def_5"] == 0
    assert f["away_sot_for_5"] == 2 and f["away_shots_for_5"] == 4
    assert f["away_shots_against_5"] == 1 and f["away_corners_for_5"] == 1
    assert len(f) == 16


def test_stand_in_model_uses_features_and_clamps():
    """(att + opponent def) / 2, kept inside 0.3..4.0; no features keeps the default 1.5 and 1.2."""
    assert predict_pre_match("PL", "A", "B") == (1.5, 1.2)
    features = {"home_att_5": 2.0, "away_def_5": 1.0, "away_att_5": 0.0, "home_def_5": 0.0}
    assert predict_pre_match("PL", "A", "B", features) == (1.5, 0.3)  # 0.0 clamped up to 0.3
    features["home_att_5"] = 9.0
    assert predict_pre_match("PL", "A", "B", features)[0] == 4.0


# ---------- BankSource ----------

def test_missing_bank_file_gives_an_empty_source(tmp_path, monkeypatch):
    """Before the bank is built, the API still starts and simply has no matches."""
    empty = BankSource(str(tmp_path / "not_built_yet.json"))
    assert empty.found is False
    assert empty.list_matches() == []
    monkeypatch.setattr(main, "source", empty)
    client = TestClient(main.app)
    assert client.get("/matches").json() == []
    assert client.get("/matches/seasons").json() == []
    assert client.get("/matches/random").status_code == 404
    assert client.get("/ui").status_code == 200


def test_bank_hides_matches_without_features(bank):
    """Only matches where both teams have earlier form are playable, newest first."""
    assert [m.id for m in bank.list_matches()] == ["9003", CHELSEA_ARSENAL]
    assert bank.get_match("9001") is None


def test_bank_state_counts_up_to_the_minute(bank):
    """Chelsea's goals appear at replay minutes 55 and 93."""
    assert bank.get_state(CHELSEA_ARSENAL, 54).home.goals == 0
    assert bank.get_state(CHELSEA_ARSENAL, 55).home.goals == 1
    assert bank.get_state(CHELSEA_ARSENAL, 92).home.goals == 1
    final = bank.get_state(CHELSEA_ARSENAL, 98)
    assert (final.home.goals, final.home.shots_on_target, final.home.total_shots, final.home.corners) == (2, 6, 13, 5)
    assert (final.away.goals, final.away.shots_on_target, final.away.total_shots, final.away.corners) == (0, 2, 7, 5)


# ---------- Endpoints with the fixture bank ----------

def test_matches_filters(client):
    """team, season, league and limit filters on GET /matches."""
    def ids(**params):
        response = client.get("/matches", params=params)
        assert response.status_code == 200
        return [m["id"] for m in response.json()]

    assert ids() == ["9003", CHELSEA_ARSENAL]
    assert ids(team="ARSENAL") == [CHELSEA_ARSENAL]
    assert ids(team="everton") == ["9003"]
    assert ids(season="2015/2016") == ["9003", CHELSEA_ARSENAL]
    assert ids(season="1999/2000") == []
    assert ids(league="Premier League", limit=1) == ["9003"]
    first = client.get("/matches").json()[0]
    assert first["date"] == "2015-09-26" and first["season"] == "2015/2016"
    assert "home_score" not in first  # no spoilers in the list


def test_matches_rejects_bad_limit(client):
    """limit must be 1..200."""
    assert client.get("/matches", params={"limit": 0}).status_code == 422
    assert client.get("/matches", params={"limit": 201}).status_code == 422


def test_seasons_and_random(client):
    """The dropdown list and the random pick."""
    assert client.get("/matches/seasons").json() == [
        {"league": "Premier League", "season": "2015/2016", "matches": 2},
    ]
    assert client.get("/matches/random").json()["id"] in ("9003", CHELSEA_ARSENAL)
    assert client.get("/matches/random", params={"team": "chelsea"}).json()["id"] == CHELSEA_ARSENAL
    assert client.get("/matches/random", params={"team": "nobody"}).status_code == 404


def test_prediction_and_stream_work_for_a_bank_match(client):
    """Bank matches use their own features and the labelled form-based estimate."""
    body = client.get(f"/matches/{CHELSEA_ARSENAL}/prediction").json()
    assert body["minute"] == 98
    assert (body["home_goals_now"], body["away_goals_now"]) == (2, 0)
    assert body["home_win_prob"] == 1.0
    details = body["details"]
    assert details["pre_match_model"] == STAND_IN_LABEL
    # (Chelsea att 1 + Arsenal def 0) / 2 and (Arsenal att 1 + Chelsea def 0) / 2
    assert details["pre_match_home_xg"] == pytest.approx(0.5)
    assert details["pre_match_away_xg"] == pytest.approx(0.5)
    # Expected SoT now comes from the match's own features: (1 + 0) / 2 for Chelsea.
    assert details["home"]["expected_sot_whole_match"] == pytest.approx(0.5)

    assert client.get(f"/matches/{CHELSEA_ARSENAL}/prediction", params={"minute": 55}).json()["home_goals_now"] == 1

    stream = client.get(f"/matches/{CHELSEA_ARSENAL}/stream", params={"speed": 0.001, "start": 96})
    minutes = [json.loads(line[6:])["minute"] for line in stream.text.splitlines() if line.startswith("data: ")]
    assert minutes == [96, 97, 98]
