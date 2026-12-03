"""Compare our model's pre-match probabilities with Kalshi's prices and SUGGEST buy, sell or hold.

Nothing here places a trade. It is a class-project comparison: "if our model
were right, which Kalshi price would look cheap or dear?"

Steps for one match:
1. Get the match's three markets from Kalshi (home win, tie, away win), or the
   saved sample if asked for (demo) or if Kalshi can't be reached.
2. Read the two team names and which is home from the match title, and find
   them in our dataset.
3. Ask the existing made-up-matchup forecast (prematch.py) for the model's
   home win / draw / away win probabilities.
4. For each outcome apply the signal rule (see signal_for) and add warnings.
"""
import datetime
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from app import kalshi
from app.kalshi import KalshiError, KalshiMarket
from app.model import TEAM_NAME_MAP
from app.prematch import PrematchData, find_team, matchup_forecast
from app.schemas import MarketComparison, MarketOutcome

DEFAULT_THRESHOLD = 0.05   # 5 cents: covers the spread, fees, and a model that is only a bit better than guessing
STALE_DAYS = 120           # form older than this before the match is "out of date"
WIDE_SPREAD = Decimal("0.10")
SUM_TOLERANCE = Decimal("0.10")
OPEN_STATUSES = {"active", "open"}  # Kalshi says "active" for a market you can trade

SAMPLE_LABEL = "SAMPLE DATA, not live"
LIVE_LABEL = "Live Kalshi prices"

# Kalshi's way of writing a team -> our dataset's spelling. Used together with model.TEAM_NAME_MAP.
ALIASES = {
    "Man United": "Manchester Utd",
    "Man Utd": "Manchester Utd",
    "Man City": "Manchester City",
    "Ipswich Town": "Ipswich",
    "Coventry City": "Coventry",
    "Nottingham Forest": "Nottingham",
    "Nott'm Forest": "Nottingham",
    "Wolverhampton": "Wolves",
    "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Spurs": "Tottenham",
    "Leeds United": "Leeds",
    "Sheffield United": "Sheffield Utd",
    "Luton Town": "Luton",
    "Cardiff City": "Cardiff",
    "Hull City": "Hull",
    "Derby County": "Derby",
    "Wigan Athletic": "Wigan",
    "Birmingham City": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton",
    "Huddersfield Town": "Huddersfield",
    "Queens Park Rangers": "QPR",
}

MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
          "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}

OUTCOME_NAMES = {"home": "home win", "draw": "draw", "away": "away win"}


# ---------------------------------------------------------------------------
# Reading the market
# ---------------------------------------------------------------------------


def split_title(title: str) -> Tuple[str, str, bool]:
    """(home name, away name, whether home/away is confirmed) from a match title.

    "Ipswich Town at Coventry" says clearly that Coventry is at home.
    "Coventry vs Ipswich Town" does not, so we assume the first team is home
    (the usual order in football) and say it is assumed.
    """
    if " at " in title:
        away, home = title.split(" at ", 1)
        return home.strip(), away.strip(), True
    for separator in [" vs. ", " vs ", " v "]:
        if separator in title:
            home, away = title.split(separator, 1)
            return home.strip(), away.strip(), False
    raise ValueError(f"Can't find two teams in the Kalshi title '{title}'.")


def outcome_of(market: KalshiMarket, home_name: str, away_name: str) -> Optional[str]:
    """Which result a market pays out on: "home", "draw" or "away" (None if we can't tell).

    Kalshi's yes_sub_title is the team name ("Coventry") or "Tie".
    """
    name = market.yes_sub_title.strip().lower()
    if name in ("tie", "draw"):
        return "draw"
    if name == home_name.lower():
        return "home"
    if name == away_name.lower():
        return "away"
    return None


def dataset_team_name(data: PrematchData, kalshi_name: str) -> Optional[str]:
    """Our dataset's name for a Kalshi team name (e.g. "Ipswich Town" -> "Ipswich"), or None."""
    for candidate in [kalshi_name, ALIASES.get(kalshi_name), TEAM_NAME_MAP.get(kalshi_name)]:
        if candidate:
            found = find_team(data, candidate)
            if found:
                return found
    return None


def match_date_from_ticker(event_ticker: str) -> Optional[datetime.date]:
    """The match date in an event ticker: KXEPLGAME-26DEC01COVIPS -> 2026-12-01. None if unreadable."""
    try:
        code = event_ticker.split("-")[1][:7]  # "26DEC01"
        return datetime.date(2000 + int(code[:2]), MONTHS[code[2:5]], int(code[5:7]))
    except (IndexError, KeyError, ValueError):
        return None


# ---------------------------------------------------------------------------
# The signal rule
# ---------------------------------------------------------------------------


def _cents(value: Decimal) -> str:
    """Decimal dollars as whole cents for messages, e.g. Decimal("0.41") -> "41"."""
    return str(int((value * 100).quantize(Decimal("1"))))


def signal_for(
    model_prob: float, bid: Optional[Decimal], ask: Optional[Decimal], threshold: Decimal
) -> Tuple[str, Optional[Decimal], str]:
    """(signal, edge in dollars, reason) for one YES contract.

    BUY YES  if model_prob > ask + threshold  (the market is cheaper than our model says)
    SELL YES if model_prob < bid - threshold  (the market is dearer than our model says)
    HOLD     otherwise (exactly at the threshold is still HOLD).
    We use the ask for buying and the bid for selling: that is what a trader
    would actually pay or receive.
    """
    p = Decimal(str(round(model_prob, 4)))  # Decimal, so the threshold comparison is exact
    pct = f"{float(p) * 100:.0f}%"

    if ask is not None and p > ask + threshold:
        edge = p - ask
        return "BUY YES", edge, (
            f"Model says {pct}, Kalshi asks {_cents(ask)} cents: buying YES is cheap by "
            f"{_cents(edge)} cents if the model is right."
        )
    if bid is not None and p < bid - threshold:
        edge = bid - p
        return "SELL YES", edge, (
            f"Model says {pct}, Kalshi bids {_cents(bid)} cents: selling YES is dear by "
            f"{_cents(edge)} cents if the model is right (with no shares, this is the same as buying NO)."
        )

    # HOLD: report the bigger of the two gaps (negative means the model sits inside the bid-ask range).
    gaps = []
    if ask is not None:
        gaps.append(p - ask)
    if bid is not None:
        gaps.append(bid - p)
    edge = max(gaps) if gaps else None
    if edge is None:
        reason = f"Model says {pct}, but Kalshi has no bid or ask, so there is nothing to compare."
    else:
        reason = (
            f"Model says {pct}, Kalshi bid {_price_text(bid)} / ask {_price_text(ask)}: "
            f"the gap is not bigger than the {_cents(threshold)}-cent threshold."
        )
    return "HOLD", edge, reason


def _price_text(price: Optional[Decimal]) -> str:
    """A price as cents for messages, or "none" if missing."""
    return "none" if price is None else f"{_cents(price)}c"


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def stale_teams(
    forecast_features: Dict[str, Optional[float]],
    home: str, away: str, home_as_of: str, away_as_of: str,
    match_date: datetime.date,
) -> List[str]:
    """Teams whose form is too old (over STALE_DAYS before the match) or has missing numbers."""
    stale = []
    for side, team, as_of in [("home", home, home_as_of), ("away", away, away_as_of)]:
        days_old = (match_date - datetime.date.fromisoformat(as_of)).days
        missing = any(v is None for k, v in forecast_features.items() if k.startswith(side + "_"))
        if days_old > STALE_DAYS or missing:
            stale.append(team)
    return stale


def _mid_price(market: KalshiMarket) -> Optional[Decimal]:
    """The middle of bid and ask, else the last traded price: the market's implied probability."""
    if market.yes_bid is not None and market.yes_ask is not None:
        return (market.yes_bid + market.yes_ask) / 2
    return market.last_price


def price_warnings(markets: Dict[str, KalshiMarket]) -> List[str]:
    """Warnings about the prices themselves: closed markets, wide spreads, a total far from $1."""
    warnings = []
    for outcome, m in markets.items():
        if m.status.lower() not in OPEN_STATUSES:
            warnings.append(f"The {OUTCOME_NAMES[outcome]} market is not open (status: {m.status}).")
        if m.yes_bid is not None and m.yes_ask is not None and m.yes_ask - m.yes_bid > WIDE_SPREAD:
            warnings.append(
                f"Wide spread on the {OUTCOME_NAMES[outcome]} market: bid {_cents(m.yes_bid)}c, "
                f"ask {_cents(m.yes_ask)}c."
            )
        if m.yes_bid is None or m.yes_ask is None:
            warnings.append(f"The {OUTCOME_NAMES[outcome]} market has no bid or no ask right now.")
    mids = [_mid_price(m) for m in markets.values()]
    if len(markets) == 3 and all(mid is not None for mid in mids):
        total = sum(mids)
        if abs(total - 1) > SUM_TOLERANCE:
            warnings.append(f"The three market prices add up to {float(total):.2f}, not about 1.00.")
    return warnings


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------


def _get_event(ticker: str, demo: bool) -> Tuple[Dict, str, List[str]]:
    """(Kalshi /events JSON, source label, warnings). Falls back to the sample if Kalshi can't be reached.

    An unknown ticker (KalshiNotFound) is NOT replaced by the sample: it is passed up as an error.
    """
    if demo:
        return kalshi.load_sample(), SAMPLE_LABEL, []
    try:
        return kalshi.fetch_event(ticker), LIVE_LABEL, []
    except kalshi.KalshiNotFound:
        raise
    except KalshiError as err:
        note = f"Live prices unavailable: {err} Showing {SAMPLE_LABEL}."
        return kalshi.load_sample(), SAMPLE_LABEL, [note]


def _headline(outcomes: List[MarketOutcome]) -> str:
    """One plain-English sentence about the biggest edge."""
    acting = [o for o in outcomes if o.signal != "HOLD" and o.edge_cents is not None]
    if not acting:
        return "No outcome clears the threshold: the model and the market roughly agree. Suggestion: HOLD."
    best = max(acting, key=lambda o: o.edge_cents)
    return f"Biggest edge: {best.label}, {best.signal} ({best.edge_cents:.0f} cents). {best.reason}"


def compare(data: PrematchData, ticker: str, threshold: float, demo: bool = False) -> MarketComparison:
    """Model vs market for one match, all three outcomes.

    Raises ValueError (a readable message) for a bad ticker or a team we don't know,
    and kalshi.KalshiNotFound if Kalshi has no such ticker.
    """
    kalshi.event_ticker_of(ticker)  # check the format before calling anyone
    body, source, warnings = _get_event(ticker, demo)
    event_ticker, title, market_list = kalshi.parse_event(body)

    home_name, away_name, confirmed = split_title(title)
    if not confirmed:
        warnings.append(f"Home/away order assumed from the market title ('{title}': first team at home).")

    home, away = dataset_team_name(data, home_name), dataset_team_name(data, away_name)
    for kalshi_name, ours in [(home_name, home), (away_name, away)]:
        if ours is None:
            raise ValueError(f"'{kalshi_name}' from the Kalshi title is not a team in our dataset.")

    markets: Dict[str, KalshiMarket] = {}
    for m in market_list:
        outcome = outcome_of(m, home_name, away_name)
        if outcome is not None:
            markets[outcome] = m
    if len(markets) < 3:
        warnings.append(f"Kalshi returned {len(markets)} of the 3 outcomes (home win, tie, away win).")

    forecast = matchup_forecast(data, home, away)
    model_probs = {"home": forecast.home_win_prob, "draw": forecast.draw_prob, "away": forecast.away_win_prob}

    match_date = match_date_from_ticker(event_ticker) or datetime.date.today()
    stale = stale_teams(forecast.features, home, away,
                        forecast.home_form_as_of, forecast.away_form_as_of, match_date)
    for team in stale:
        warnings.append(f"Our team form data is out of date for {team}; treat this as weak.")
    warnings.extend(price_warnings(markets))

    labels = {"home": f"{home_name} win", "draw": "Draw (tie)", "away": f"{away_name} win"}
    outcomes = [
        _one_outcome(key, labels[key], markets.get(key), model_probs[key], Decimal(str(threshold)), bool(stale))
        for key in ["home", "draw", "away"]
    ]

    return MarketComparison(
        ticker=ticker.strip().upper(),
        event_ticker=event_ticker,
        event_title=title,
        match_date=match_date.isoformat(),
        home_team=home,
        away_team=away,
        home_away_confirmed=confirmed,
        threshold=threshold,
        source=source,
        is_sample=(source == SAMPLE_LABEL),
        headline=_headline(outcomes),
        outcomes=outcomes,
        warnings=warnings,
        model_label=forecast.model_label,
        trained_model_used=forecast.trained_model_used,
        home_xg=forecast.home_xg,
        away_xg=forecast.away_xg,
        home_form_as_of=forecast.home_form_as_of,
        away_form_as_of=forecast.away_form_as_of,
    )


def _float(value: Optional[Decimal]) -> Optional[float]:
    """Decimal -> float for the JSON answer (None stays None)."""
    return None if value is None else float(value)


def _one_outcome(
    key: str, label: str, market: Optional[KalshiMarket], model_prob: float, threshold: Decimal, weak: bool
) -> MarketOutcome:
    """One table row: Kalshi's prices, our probability, the edge and the suggestion."""
    if market is None:
        return MarketOutcome(outcome=key, label=label, model_prob=model_prob, signal="HOLD",
                             reason="Kalshi has no market for this outcome.")

    signal, edge, reason = signal_for(model_prob, market.yes_bid, market.yes_ask, threshold)
    if market.status.lower() not in OPEN_STATUSES:
        signal, reason = "HOLD", f"The market is not open (status: {market.status}), so nothing can be traded."
    elif weak and signal != "HOLD":
        signal = "LOW CONFIDENCE: " + signal

    spread = None
    if market.yes_bid is not None and market.yes_ask is not None:
        spread = market.yes_ask - market.yes_bid
    return MarketOutcome(
        outcome=key,
        label=label,
        ticker=market.ticker,
        status=market.status,
        yes_bid=_float(market.yes_bid),
        yes_ask=_float(market.yes_ask),
        last_price=_float(market.last_price),
        spread=_float(spread),
        implied_prob=_float(_mid_price(market)),
        model_prob=model_prob,
        edge_cents=None if edge is None else float(edge * 100),
        signal=signal,
        reason=reason,
    )
