"""Tests for the Kalshi comparison (app/kalshi.py, app/market.py, GET /market/compare).

The network is never used: urllib.request.urlopen is replaced by a fake that
returns hand-made Kalshi JSON (or raises the error we want to test). The team
form comes from the tiny fake CSV in test_prematch.py (Arsenal, Chelsea, Everton,
games in August/September 2024) and the model is the no-file fallback.
"""
import io
import json
import urllib.error
import urllib.request
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app import kalshi, market, prematch
from app.main import app
from tests.test_prematch import _write_csv

client = TestClient(app)

# Match dates in the ticker: 10 Sep 2024 is right after the fake data ends (fresh form),
# 1 Dec 2026 is two years later (stale form).
FRESH = "KXEPLGAME-24SEP10CHEARS"
STALE = "KXEPLGAME-26DEC01CHEARS"


def event_json(event_ticker: str, prices=None, status: str = "active", title: str = "Chelsea vs Arsenal") -> dict:
    """A Kalshi /events reply for Chelsea vs Arsenal. prices: outcome -> (bid, ask) as strings."""
    prices = prices or {"CHE": ("0.5000", "0.5100"), "TIE": ("0.2400", "0.2500"), "ARS": ("0.2400", "0.2500")}
    names = {"CHE": ("Chelsea wins", "Chelsea"), "TIE": ("Tie is the result", "Tie"), "ARS": ("Arsenal wins", "Arsenal")}
    markets = []
    for code, (bid, ask) in prices.items():
        title_text, sub = names[code]
        markets.append({
            "ticker": f"{event_ticker}-{code}", "title": title_text, "yes_sub_title": sub, "status": status,
            "yes_bid_dollars": bid, "yes_ask_dollars": ask, "last_price_dollars": ask,
        })
    return {"event": {"event_ticker": event_ticker, "title": title}, "markets": markets}


class FakeResponse(io.BytesIO):
    """What urlopen returns: something with read() that works in a `with` block."""


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    """Fake CSV, empty caches, and a recorder for the URLs our code asks for."""
    path = tmp_path / "PremierLeague.csv"
    _write_csv(path)
    monkeypatch.setenv("PREMIER_LEAGUE_CSV", str(path))
    prematch.clear_cache()
    kalshi.clear_cache()
    yield
    prematch.clear_cache()
    kalshi.clear_cache()


def serve(monkeypatch, reply=None, error=None) -> list:
    """Make urlopen return `reply` as JSON (or raise `error`). Returns the list of requests made."""
    requests = []

    def fake_urlopen(request, timeout=None):
        requests.append(request)
        if error is not None:
            raise error
        return FakeResponse(json.dumps(reply).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return requests


def _row(body: dict, outcome: str) -> dict:
    """The table row for "home", "draw" or "away"."""
    return next(o for o in body["outcomes"] if o["outcome"] == outcome)


# ---------------------------------------------------------------------------
# Parsing prices
# ---------------------------------------------------------------------------


def test_prices_parse_to_decimal():
    """Price strings become exact Decimals; missing, empty, junk or out-of-range ones become None."""
    assert kalshi.parse_price("0.4500") == Decimal("0.45")
    assert isinstance(kalshi.parse_price("0.4500"), Decimal)
    assert kalshi.parse_price("0.1") + kalshi.parse_price("0.2") == Decimal("0.3")  # exact, unlike float
    for bad in [None, "", "  ", "abc", "1.5", "-0.1"]:
        assert kalshi.parse_price(bad) is None


def test_market_with_no_bids_does_not_crash():
    """A $0 bid (nobody bidding) or a missing field is treated as "no price"."""
    m = kalshi.parse_market({"ticker": "X", "yes_bid_dollars": "0.0000", "yes_ask_dollars": "1.0000"})
    assert (m.yes_bid, m.yes_ask, m.last_price) == (None, None, None)
    assert kalshi.parse_market({}).status == "unknown"


def test_event_ticker_of():
    """A market ticker loses its outcome part; an event ticker stays; junk gives a readable error."""
    assert kalshi.event_ticker_of("kxeplgame-26dec01covips-cov") == "KXEPLGAME-26DEC01COVIPS"
    assert kalshi.event_ticker_of("KXEPLGAME-26DEC01COVIPS") == "KXEPLGAME-26DEC01COVIPS"
    with pytest.raises(ValueError):
        kalshi.event_ticker_of("hello")


def test_title_and_date_reading():
    """'A vs B' assumes A is home; 'B at A' confirms it. The ticker gives the match date."""
    assert market.split_title("Coventry vs Ipswich Town") == ("Coventry", "Ipswich Town", False)
    assert market.split_title("Ipswich Town at Coventry") == ("Coventry", "Ipswich Town", True)
    assert str(market.match_date_from_ticker("KXEPLGAME-26DEC01COVIPS")) == "2026-12-01"


def test_kalshi_names_map_to_dataset_names():
    """Aliases and model.py's map turn Kalshi spellings into ours."""
    data = prematch.get_data()
    assert market.dataset_team_name(data, "chelsea") == "Chelsea"
    assert market.ALIASES["Ipswich Town"] == "Ipswich"
    assert market.dataset_team_name(data, "Narnia FC") is None


# ---------------------------------------------------------------------------
# The signal rule
# ---------------------------------------------------------------------------


def test_signal_buy_sell_hold_at_the_edges():
    """Exactly at the threshold is HOLD; one point past it is BUY or SELL."""
    t = Decimal("0.05")
    bid, ask = Decimal("0.40"), Decimal("0.41")
    assert signal_of(0.46, bid, ask, t) == "HOLD"        # 0.46 == ask + 0.05
    assert signal_of(0.4601, bid, ask, t) == "BUY YES"
    assert signal_of(0.35, bid, ask, t) == "HOLD"        # 0.35 == bid - 0.05
    assert signal_of(0.3499, bid, ask, t) == "SELL YES"
    assert signal_of(0.405, bid, ask, t) == "HOLD"


def signal_of(p, bid, ask, t) -> str:
    """Just the signal from market.signal_for."""
    return market.signal_for(p, bid, ask, t)[0]


def test_signal_edge_and_reason():
    """The edge uses the ask for buying and the bid for selling; the reason says it in words."""
    signal, edge, reason = market.signal_for(0.52, Decimal("0.40"), Decimal("0.41"), Decimal("0.05"))
    assert (signal, edge) == ("BUY YES", Decimal("0.11"))
    assert reason == "Model says 52%, Kalshi asks 41 cents: buying YES is cheap by 11 cents if the model is right."
    signal, edge, reason = market.signal_for(0.20, Decimal("0.33"), Decimal("0.35"), Decimal("0.05"))
    assert (signal, edge) == ("SELL YES", Decimal("0.13"))
    assert "buying NO" in reason


def test_signal_with_missing_prices():
    """No ask: no BUY is possible. No prices at all: HOLD with an explanation."""
    assert signal_of(0.99, Decimal("0.40"), None, Decimal("0.05")) == "HOLD"
    signal, edge, reason = market.signal_for(0.5, None, None, Decimal("0.05"))
    assert (signal, edge) == ("HOLD", None)
    assert "no bid or ask" in reason


# ---------------------------------------------------------------------------
# The endpoint
# ---------------------------------------------------------------------------


def test_compare_live_prices(monkeypatch):
    """Fresh form, model vs prices: one GET to /events, three rows, probabilities from the matchup forecast."""
    requests = serve(monkeypatch, event_json(FRESH))
    body = client.get("/market/compare", params={"ticker": FRESH + "-CHE"}).json()

    assert len(requests) == 1
    assert requests[0].get_method() == "GET"
    assert requests[0].full_url.endswith("/events/" + FRESH)
    assert body["source"] == market.LIVE_LABEL and body["is_sample"] is False
    assert (body["home_team"], body["away_team"]) == ("Chelsea", "Arsenal")
    assert [o["outcome"] for o in body["outcomes"]] == ["home", "draw", "away"]

    forecast = client.get("/prematch/forecast", params={"home": "Chelsea", "away": "Arsenal"}).json()
    home = _row(body, "home")
    assert home["model_prob"] == pytest.approx(forecast["home_win_prob"])
    assert (home["yes_bid"], home["yes_ask"], home["spread"]) == (0.5, 0.51, pytest.approx(0.01))
    # Fallback model: Chelsea scores a lot in the fake data, so its win chance is far above 51 cents.
    assert home["signal"] == "BUY YES"
    assert body["headline"].startswith("Biggest edge: Chelsea win, BUY YES")
    assert not any("out of date" in w for w in body["warnings"])
    assert any("Home/away order assumed" in w for w in body["warnings"])


def test_cache_avoids_a_second_call(monkeypatch):
    """Two page refreshes within 3 seconds ask Kalshi only once."""
    requests = serve(monkeypatch, event_json(FRESH))
    client.get("/market/compare", params={"ticker": FRESH})
    client.get("/market/compare", params={"ticker": FRESH})
    assert len(requests) == 1


def test_stale_form_downgrades_to_low_confidence(monkeypatch):
    """A match two years after our data ends: warn, and every BUY/SELL becomes LOW CONFIDENCE."""
    serve(monkeypatch, event_json(STALE))
    body = client.get("/market/compare", params={"ticker": STALE}).json()
    assert "Our team form data is out of date for Chelsea; treat this as weak." in body["warnings"]
    assert "Our team form data is out of date for Arsenal; treat this as weak." in body["warnings"]
    assert _row(body, "home")["signal"] == "LOW CONFIDENCE: BUY YES"


def test_threshold_changes_the_signal(monkeypatch):
    """A big enough threshold turns the BUY into HOLD."""
    serve(monkeypatch, event_json(FRESH))
    edge = _row(client.get("/market/compare", params={"ticker": FRESH}).json(), "home")["edge_cents"]
    high = client.get("/market/compare", params={"ticker": FRESH, "threshold": round(edge / 100 + 0.01, 2)}).json()
    assert _row(high, "home")["signal"] == "HOLD"


def test_closed_market_and_price_warnings(monkeypatch):
    """Settled markets give HOLD and a warning; wide spreads, missing bids and a bad total are flagged."""
    prices = {"CHE": ("0.3000", "0.5000"), "TIE": ("0.0000", "0.2000"), "ARS": ("0.1000", "0.1500")}
    serve(monkeypatch, event_json(FRESH, prices=prices, status="settled"))
    body = client.get("/market/compare", params={"ticker": FRESH}).json()
    assert all(o["signal"] == "HOLD" for o in body["outcomes"])
    assert "not open" in _row(body, "home")["reason"]
    warnings = " | ".join(body["warnings"])
    assert "The home win market is not open (status: settled)." in warnings
    assert "Wide spread on the home win market" in warnings
    assert "The draw market has no bid or no ask" in warnings
    assert "add up to" in warnings


def test_unknown_ticker_is_404_and_bad_ticker_is_400(monkeypatch):
    """Kalshi's 404 is passed on (not hidden by sample data); a malformed ticker never calls Kalshi."""
    error = urllib.error.HTTPError("url", 404, "Not Found", {}, None)
    serve(monkeypatch, error=error)
    response = client.get("/market/compare", params={"ticker": "KXEPLGAME-NOPE-XYZ"})
    assert response.status_code == 404
    assert "no market or event" in response.json()["detail"]

    requests = serve(monkeypatch, event_json(FRESH))
    response = client.get("/market/compare", params={"ticker": "not a ticker"})
    assert response.status_code == 400
    assert requests == []


def test_unknown_team_gives_a_message(monkeypatch):
    """A team that is not in our dataset gives a readable 400, not a crash."""
    serve(monkeypatch, event_json(FRESH, title="Chelsea vs Narnia FC"))
    response = client.get("/market/compare", params={"ticker": FRESH})
    assert response.status_code == 400
    assert "'Narnia FC'" in response.json()["detail"]


def test_network_failure_falls_back_to_sample(monkeypatch, tmp_path):
    """No internet: the saved sample is shown and clearly labelled."""
    serve(monkeypatch, error=urllib.error.URLError("no internet"))
    sample = event_json(STALE)
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample))
    monkeypatch.setattr(kalshi, "SAMPLE_PATH", path)

    body = client.get("/market/compare", params={"ticker": FRESH}).json()
    assert body["is_sample"] is True
    assert body["source"] == "SAMPLE DATA, not live"
    assert any("Live prices unavailable" in w for w in body["warnings"])


def test_demo_uses_the_saved_sample_without_network(monkeypatch):
    """demo=true never calls Kalshi and reads the real saved sample file (Coventry vs Ipswich Town)."""
    requests = serve(monkeypatch, error=AssertionError("network used"))
    sample = kalshi.load_sample()
    assert sample["event"]["title"] == "Coventry vs Ipswich Town"
    _, title, markets = kalshi.parse_event(sample)
    assert len(markets) == 3 and all(isinstance(m.yes_ask, Decimal) for m in markets)

    # The fake CSV has no Coventry, so the endpoint explains instead of crashing.
    response = client.get("/market/compare", params={"demo": "true"})
    assert response.status_code == 400
    assert "Coventry" in response.json()["detail"]
    assert requests == []


def test_missing_dataset_is_503(monkeypatch, tmp_path):
    """No CSV: the comparison says the dataset is not available."""
    monkeypatch.setenv("PREMIER_LEAGUE_CSV", str(tmp_path / "nope.csv"))
    response = client.get("/market/compare", params={"demo": "true"})
    assert response.status_code == 503
