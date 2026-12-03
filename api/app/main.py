"""Soccer Live Prediction API: the web endpoints.

Each function below is one URL. The real work is done in other modules:
model.py (pre-match), live.py (the minute-by-minute update), bank.py
(real StatsBomb matches behind the MatchSource interface in sources.py), and
prematch.py (pre-match forecasts for any match in PremierLeague.csv).
"""
import asyncio
import json
import os
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse

from app import kalshi, market, prematch
from app.bank import BankSource
from app.live import predict_live
from app.model import model_status
from app.schemas import (
    HealthResponse,
    LivePrediction,
    MarketComparison,
    MatchSummary,
    MessageResponse,
    PrematchFixture,
    PrematchForecast,
    PrematchInfo,
    PrematchSeason,
    SeasonSummary,
)
from app.sources import MatchSource

app = FastAPI(
    title="Soccer Live Prediction API",
    description=(
        "Minute-by-minute goal predictions while replaying real top-5 league matches "
        "(CSC 112 capstone). Match events from StatsBomb open data "
        "(https://github.com/statsbomb/open-data)."
    ),
    version="0.8.0",
)

# Folder holding the web page (api/app/static).
STATIC_DIR = Path(__file__).parent / "static"

# The match bank made by scripts/build_match_bank.py (gitignored; see docs/data-sources.md).
DEFAULT_BANK_PATH = Path(__file__).parent.parent / "data" / "match_bank.json"

# Training metrics written by scripts/train_pl_model.py (MODEL_INFO_PATH can point elsewhere).
DEFAULT_MODEL_INFO_PATH = Path(__file__).parent.parent / "models" / "model_info.json"


def _load_source() -> MatchSource:
    """Load the StatsBomb match bank.

    The MATCH_BANK_PATH environment variable can point to another bank file
    (the tests use a small hand-made one). If the file does not exist yet, the
    source is empty and we print how to build it.
    """
    path = os.environ.get("MATCH_BANK_PATH") or str(DEFAULT_BANK_PATH)
    bank = BankSource(path)
    if not bank.found:
        print(f"No match bank at {path}. Build it first: see docs/data-sources.md")
    return bank


# The one place that picks the data source.
source: MatchSource = _load_source()


@app.get("/", response_model=MessageResponse)
def root():
    """Welcome message pointing people to the /docs page and the live page."""
    return {
        "message": "Soccer Live Prediction API is running. See /docs for the endpoints. "
        "Open the live page at /ui."
    }


@app.get("/ui", include_in_schema=False)
def ui():
    """The match replay web page (a single HTML file, no build step)."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health():
    """Tell the caller the server is running."""
    return {"status": "ok"}


@app.get("/model/info")
def model_info() -> Dict[str, Any]:
    """What the pre-match model is, how it was trained and how well it did (model_info.json).

    Also says whether the trained model is actually loaded right now. If it is
    not, forecasts use the simple form-based estimate instead.
    """
    path = Path(os.environ.get("MODEL_INFO_PATH") or str(DEFAULT_MODEL_INFO_PATH))
    info: Dict[str, Any] = {}
    if path.exists():
        info = json.loads(path.read_text(encoding="utf-8"))
    info["info_found"] = path.exists()
    info.update(model_status())
    return info


def _get_match_or_404(match_id: str) -> MatchSummary:
    """Look the match up, or stop with a 404 error the caller can read."""
    match = source.get_match(match_id)
    if match is None:
        raise HTTPException(status_code=404, detail=f"No match with id '{match_id}'.")
    return match


def _predict_at(match: MatchSummary, minute: int) -> LivePrediction:
    """Get the match state at `minute` and turn it into a prediction."""
    state = source.get_state(match.id, minute)
    # Each match carries its own rolling-form features, computed from earlier matches.
    features = source.get_features(match.id)
    return predict_live(match.league, match.home_team, match.away_team, state, features)


@app.get("/matches", response_model=List[MatchSummary])
def search_matches(
    team: Optional[str] = Query(None, description="Part of a team name, any case, e.g. 'arsenal'"),
    season: Optional[str] = Query(None, description="e.g. '2015/2016'"),
    league: Optional[str] = Query(None, description="e.g. 'Premier League'"),
    limit: int = Query(50, ge=1, le=200, description="How many matches to return (1-200)"),
):
    """Search the matches, newest first. The score is not shown, so replays stay a surprise."""
    return source.search_matches(team=team, season=season, league=league, limit=limit)


@app.get("/matches/seasons", response_model=List[SeasonSummary])
def list_seasons():
    """Each league and season in the match bank, with its number of matches."""
    return source.list_seasons()


@app.get("/matches/random", response_model=MatchSummary)
def random_match(
    team: Optional[str] = Query(None, description="Only pick from this team's matches"),
    season: Optional[str] = Query(None),
    league: Optional[str] = Query(None),
):
    """One random match (optionally filtered). 404 if nothing matches the filters."""
    match = source.random_match(team=team, season=season, league=league)
    if match is None:
        raise HTTPException(status_code=404, detail="No match fits those filters.")
    return match


@app.get("/matches/{match_id}/prediction", response_model=LivePrediction)
def match_prediction(
    match_id: str,
    minute: Optional[int] = Query(
        None, ge=0, description="Minute to predict at. Leave empty for the latest minute."
    ),
):
    """The forecast for one match at a given replay minute."""
    match = _get_match_or_404(match_id)
    if minute is None:
        minute = match.minute
    if minute > match.minute:
        raise HTTPException(
            status_code=400,
            detail=f"Minute {minute} is past the latest minute ({match.minute}) for this match.",
        )
    return _predict_at(match, minute)


@app.get("/matches/{match_id}/stream")
async def match_stream(
    match_id: str,
    speed: float = Query(1.0, gt=0, description="Real seconds to wait between match minutes."),
    start: int = Query(0, ge=0, description="Minute to start from (used to resume after pause)."),
):
    """Server-Sent Events: one LivePrediction (as JSON) per match minute until full time."""
    # Check everything BEFORE starting the stream, so errors get a normal 404/400.
    match = _get_match_or_404(match_id)
    if start > match.minute:
        raise HTTPException(
            status_code=400,
            detail=f"start {start} is past the latest minute ({match.minute}) for this match.",
        )

    async def events() -> AsyncIterator[str]:
        """Yield one SSE message per minute, pausing `speed` seconds between them."""
        for minute in range(start, match.minute + 1):
            prediction = _predict_at(match, minute)
            # SSE format: a "data:" line followed by a blank line.
            yield f"data: {prediction.model_dump_json()}\n\n"
            if minute < match.minute:
                await asyncio.sleep(speed)

    return StreamingResponse(events(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Pre-match forecasts for any Premier League match in PremierLeague.csv
# ---------------------------------------------------------------------------


def _prematch_data_or_503() -> prematch.PrematchData:
    """The loaded dataset, or stop with a 503 that says the dataset is not available."""
    data = prematch.get_data()
    if not data.available:
        raise HTTPException(status_code=503, detail=data.message)
    return data


@app.get("/prematch/info", response_model=PrematchInfo)
def prematch_info():
    """Is the dataset loaded? Its dates, seasons, the model label and a season accuracy summary."""
    data = prematch.get_data()
    label, trained = prematch.current_label()
    if not data.available:
        return PrematchInfo(available=False, message=data.message, model_label=label, trained_model_used=trained)
    accuracy = prematch.season_accuracy(data)
    return PrematchInfo(
        available=True,
        model_label=label,
        trained_model_used=trained,
        date_from=data.matches["Time_Date"].min().strftime("%Y-%m-%d"),
        date_to=data.matches["Time_Date"].max().strftime("%Y-%m-%d"),
        fixtures=len(data.fixtures),
        seasons=[PrematchSeason(season=s, fixtures=n) for s, n in prematch.season_counts(data)],
        accuracy_season=accuracy["season"],
        accuracy_matches=accuracy["matches"],
        accuracy_correct=accuracy["correct"],
    )


@app.get("/prematch/fixtures", response_model=List[PrematchFixture])
def prematch_fixtures(
    team: Optional[str] = Query(None, description="Part of a team name, any case, e.g. 'arsenal'"),
    season: Optional[str] = Query(None, description="e.g. '2024/2025'"),
    limit: int = Query(50, ge=1, le=500, description="How many matches to return (1-500)"),
):
    """Real matches that can be forecast (all 16 form numbers known), newest first, with the real score."""
    return prematch.list_fixtures(_prematch_data_or_503(), team=team, season=season, limit=limit)


@app.get("/prematch/fixtures/{fixture_id}/forecast", response_model=PrematchForecast)
def prematch_fixture_forecast(fixture_id: str):
    """The model's forecast for one real match, using only the games before it."""
    forecast = prematch.fixture_forecast(_prematch_data_or_503(), fixture_id)
    if forecast is None:
        raise HTTPException(status_code=404, detail=f"No fixture with id '{fixture_id}'.")
    return forecast


@app.get("/prematch/teams", response_model=List[str])
def prematch_teams(
    all: bool = Query(False, description="true = every team in the dataset; false = the newest season's teams"),
):
    """Team names as the dataset spells them, A to Z, for the made-up matchup dropdowns."""
    return prematch.team_names(_prematch_data_or_503(), include_all=all)


@app.get("/prematch/forecast", response_model=PrematchForecast)
def prematch_matchup_forecast(
    home: str = Query(..., description="Home team, e.g. 'Arsenal' (see /prematch/teams)"),
    away: str = Query(..., description="Away team, e.g. 'Chelsea'"),
):
    """Forecast a made-up match between any two teams, from each team's last 5 games in the data."""
    data = _prematch_data_or_503()
    try:
        return prematch.matchup_forecast(data, home, away)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))


# ---------------------------------------------------------------------------
# Market comparison (Kalshi). Read-only GETs to Kalshi's public prices; no orders, ever.
# ---------------------------------------------------------------------------


@app.get("/market/compare", response_model=MarketComparison)
def market_compare(
    ticker: str = Query(kalshi.DEFAULT_TICKER, description="A Kalshi match market or event ticker"),
    threshold: float = Query(
        market.DEFAULT_THRESHOLD, ge=0, le=0.5, description="Edge needed before suggesting BUY or SELL, in dollars"
    ),
    demo: bool = Query(False, description="true = use the saved sample prices instead of calling Kalshi"),
):
    """Our model's home/draw/away probabilities next to Kalshi's prices, with a BUY/SELL/HOLD suggestion.

    Suggestions only, for a class project. If Kalshi can't be reached, the saved
    sample is used and the answer says "SAMPLE DATA, not live".
    """
    data = _prematch_data_or_503()
    try:
        return market.compare(data, ticker, threshold, demo)
    except kalshi.KalshiNotFound as err:
        raise HTTPException(status_code=404, detail=f"{err} Ticker: '{ticker}'.")
    except (ValueError, kalshi.KalshiError) as err:
        raise HTTPException(status_code=400, detail=str(err))
