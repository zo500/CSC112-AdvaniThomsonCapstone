"""Read-only client for Kalshi's public market data (prices of prediction-market contracts).

What this module does, and what it never does:
- It only makes GET requests to Kalshi's public market-data endpoint. No API key,
  no login, no orders, no POST requests. This app never trades.
- It turns Kalshi's JSON into small KalshiMarket records with prices as Decimal.
  Prices are money, so we avoid float rounding (0.1 + 0.2 != 0.3 in float).

A Kalshi YES price in dollars is the market's implied probability: a contract
that pays $1 if "Coventry wins" and costs $0.40 means the market thinks about 40%.

Tickers look like SERIES-EVENT-OUTCOME, e.g. KXEPLGAME-26DEC01COVIPS-COV:
the event (one match) is KXEPLGAME-26DEC01COVIPS and -COV is the market
"Coventry wins". One GET /events/{event_ticker} returns the match title and
all of its markets (home win, tie, away win) at once.
"""
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
DEFAULT_TICKER = "KXEPLGAME-26DEC01COVIPS-COV"
TIMEOUT_SECONDS = 10
CACHE_SECONDS = 3  # page refreshes within 3 s reuse the last answer instead of asking Kalshi again

# A real /events response saved on 2026-11-30, used for demo=true and when the network fails.
SAMPLE_PATH = Path(__file__).parent.parent / "tests" / "data" / "kalshi_sample_event.json"

# url -> (time fetched, parsed JSON)
_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


class KalshiError(Exception):
    """Kalshi could not be reached or sent something we could not read (network, timeout, bad JSON)."""


class KalshiNotFound(KalshiError):
    """Kalshi answered, but has no event or market with that ticker."""


@dataclass
class KalshiMarket:
    """One YES/NO contract, such as "Coventry wins", with its prices in dollars (None if missing)."""

    ticker: str
    title: str
    yes_sub_title: str
    status: str
    yes_bid: Optional[Decimal]
    yes_ask: Optional[Decimal]
    last_price: Optional[Decimal]


def base_url() -> str:
    """The Kalshi API address; the KALSHI_BASE_URL environment variable can change it."""
    return os.environ.get("KALSHI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def clear_cache() -> None:
    """Forget cached answers (used by the tests)."""
    _cache.clear()


def _get_json(path: str) -> Dict[str, Any]:
    """GET base_url() + path and return the JSON, using the 3-second cache.

    Raises KalshiNotFound for a 404 and KalshiError for any other problem.
    """
    url = base_url() + path
    cached = _cache.get(url)
    if cached is not None and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]

    # A plain GET with a generic client name. No keys or personal details are sent.
    request = urllib.request.Request(
        url, method="GET", headers={"Accept": "application/json", "User-Agent": "class-project-reader"}
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        if err.code == 404:
            raise KalshiNotFound("Kalshi has no market or event with that ticker.") from err
        raise KalshiError(f"Kalshi answered with HTTP {err.code}.") from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise KalshiError(f"Could not reach Kalshi ({err}).") from err
    except ValueError as err:  # the answer was not valid JSON
        raise KalshiError("Kalshi sent a reply that is not valid JSON.") from err

    _cache[url] = (time.time(), body)
    return body


def event_ticker_of(ticker: str) -> str:
    """The event (match) part of a ticker: KXEPLGAME-26DEC01COVIPS-COV -> KXEPLGAME-26DEC01COVIPS.

    An event ticker (two parts) is returned as it is. Raises ValueError for anything else.
    """
    parts = ticker.strip().upper().split("-")
    if len(parts) not in (2, 3) or not all(parts):
        raise ValueError(
            f"'{ticker}' does not look like a Kalshi match ticker (for example {DEFAULT_TICKER})."
        )
    return "-".join(parts[:2])


def parse_price(value: Any) -> Optional[Decimal]:
    """Turn a Kalshi price string such as "0.4500" into Decimal("0.4500"). Missing or bad -> None."""
    if value is None or str(value).strip() == "":
        return None
    try:
        price = Decimal(str(value))
    except InvalidOperation:
        return None
    if price < 0 or price > 1:
        return None  # a YES price must be between $0 and $1
    return price


def parse_market(raw: Dict[str, Any]) -> KalshiMarket:
    """One market from Kalshi's JSON as a KalshiMarket.

    A bid of $0 means nobody is bidding and an ask of $1 means nobody is selling,
    so both are treated as "no price" rather than as real prices.
    """
    bid = parse_price(raw.get("yes_bid_dollars"))
    ask = parse_price(raw.get("yes_ask_dollars"))
    return KalshiMarket(
        ticker=str(raw.get("ticker", "")),
        title=str(raw.get("title", "")),
        yes_sub_title=str(raw.get("yes_sub_title", "")),
        status=str(raw.get("status", "unknown")),
        yes_bid=None if bid == 0 else bid,
        yes_ask=None if ask == 1 else ask,
        last_price=parse_price(raw.get("last_price_dollars")),
    )


def parse_event(body: Dict[str, Any]) -> Tuple[str, str, List[KalshiMarket]]:
    """(event ticker, match title such as "Coventry vs Ipswich Town", its markets) from /events JSON."""
    event = body.get("event") or {}
    title = str(event.get("title", ""))
    if not title:
        raise KalshiError("Kalshi's reply has no event title.")
    markets = [parse_market(raw) for raw in body.get("markets") or []]
    return str(event.get("event_ticker", "")), title, markets


def fetch_event(ticker: str) -> Dict[str, Any]:
    """The live /events JSON for the match a ticker belongs to (title plus all its markets)."""
    return _get_json("/events/" + event_ticker_of(ticker))


def load_sample() -> Dict[str, Any]:
    """The saved sample /events JSON (Coventry vs Ipswich Town), for demos without internet."""
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
