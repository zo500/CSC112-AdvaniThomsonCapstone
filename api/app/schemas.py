"""Data shapes (the "contract") for the Soccer Live Prediction API.

Pydantic checks incoming and outgoing data against these shapes, and FastAPI
uses them to build the /docs page. Wrong or missing fields are rejected with
a clear error instead of crashing later.
"""
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class MessageResponse(BaseModel):
    """A simple text message, used by the root endpoint."""

    message: str


class HealthResponse(BaseModel):
    """Reply from /health so we can check the server is up."""

    status: str


class TeamLiveStats(BaseModel):
    """One team's numbers so far, at the current replay minute."""

    goals: int = Field(0, ge=0, description="Goals scored so far")
    shots_on_target: int = Field(0, ge=0, description="Shots on target so far")
    total_shots: int = Field(
        0, ge=0, description="Shots on target + shots off target (blocked shots excluded)"
    )
    corners: int = Field(0, ge=0, description="Corner kicks so far")


class LiveMatchState(BaseModel):
    """A match's numbers at one replay minute (counted from the match bank's timeline)."""

    minute: int = Field(..., ge=0, le=130, description="Minutes played (includes stoppage time)")
    home: TeamLiveStats
    away: TeamLiveStats


class LiveTeamDetails(BaseModel):
    """One team's numbers inside the live formula, so the page can show the working."""

    goals: int
    shots_on_target: int
    total_shots: int
    corners: int
    expected_sot_whole_match: float = Field(..., description="(own sot_for + opponent sot_against) / 2")
    expected_sot_so_far: float = Field(..., description="expected_sot_whole_match x fraction done")
    expected_shots_whole_match: float = Field(..., description="(own shots_for + opponent shots_against) / 2")
    expected_shots_so_far: float = Field(..., description="expected_shots_whole_match x fraction done")
    expected_corners_whole_match: float = Field(..., description="(own corners_for + opponent corners_against) / 2")
    expected_corners_so_far: float = Field(..., description="expected_corners_whole_match x fraction done")
    pace_sot: float = Field(..., description="(shots on target + 2) / (expected so far + 2)")
    pace_shots: float = Field(..., description="(total shots + 4) / (expected so far + 4)")
    pace_corners: float = Field(..., description="(corners + 2) / (expected so far + 2)")
    pace_blended: float = Field(..., description="0.5 x pace_sot + 0.3 x pace_shots + 0.2 x pace_corners")
    pace_adjustment: float = Field(..., description="pace_blended clamped to 0.75..1.25")
    remaining_xg: float = Field(..., description="pre-match xG x time left x pace adjustment")
    expected_goals_so_far: float = Field(..., description="pre-match xG x fraction done")


class LiveDetails(BaseModel):
    """The model's working for one live prediction."""

    pre_match_model: str = Field(..., description="Which pre-match method made the forecast")
    pre_match_home_xg: float
    pre_match_away_xg: float
    pre_match_home_win_prob: float
    pre_match_draw_prob: float
    pre_match_away_win_prob: float
    time_left_fraction: float
    recent_form: Dict[str, float] = Field(
        default_factory=dict,
        description="The 16 last-5-games form numbers that fed the pre-match forecast (e.g. home_att_5)",
    )
    home: LiveTeamDetails
    away: LiveTeamDetails


class LivePrediction(BaseModel):
    """The updated forecast during a match (built in phase 5)."""

    minute: int
    home_goals_now: int
    away_goals_now: int
    home_expected_final_goals: float
    away_expected_final_goals: float
    home_win_prob: float = Field(..., ge=0, le=1)
    draw_prob: float = Field(..., ge=0, le=1)
    away_win_prob: float = Field(..., ge=0, le=1)
    details: Optional[LiveDetails] = Field(None, description="The model's working (phase 9b)")


class MatchSummary(BaseModel):
    """One line in the list of matches we can predict."""

    id: str
    league: str
    home_team: str
    away_team: str
    status: str = Field(..., description='Always "replay": every match is replayed from the bank')
    minute: int = Field(..., ge=0, description="Final minute of the replay (full time)")
    season: Optional[str] = Field(None, description='e.g. "2015/2016"')
    date: Optional[str] = Field(None, description='Match date, e.g. "2015-09-19"')


class SeasonSummary(BaseModel):
    """One league-season in the match bank, for the page's dropdown."""

    league: str
    season: str
    matches: int


# ---------------------------------------------------------------------------
# Pre-match forecasts for any Premier League match in PremierLeague.csv
# ---------------------------------------------------------------------------


class PrematchFixture(BaseModel):
    """One real match from the dataset that has all 16 form numbers."""

    id: str = Field(..., description="Fixture id, used by /prematch/fixtures/{id}/forecast")
    date: str = Field(..., description='e.g. "2024-12-26"')
    season: str = Field(..., description='e.g. "2024/2025" (seasons start in July)')
    home_team: str
    away_team: str
    home_score: int
    away_score: int


class Scoreline(BaseModel):
    """One possible final score and how likely the model thinks it is."""

    home_goals: int
    away_goals: int
    prob: float = Field(..., ge=0, le=1)


class PrematchForecast(BaseModel):
    """The model's forecast before kickoff, for a real fixture or a made-up matchup."""

    home_team: str
    away_team: str
    fixture: Optional[PrematchFixture] = Field(
        None, description="The real match (with its final score), or null for a made-up matchup"
    )
    form_as_of: str = Field(
        ..., description="Date the form numbers are as of: the match date for a real fixture "
        "(only earlier games count), or the latest game in the data for a made-up matchup"
    )
    home_form_as_of: str = Field(..., description="Date of the home team's last game counted")
    away_form_as_of: str = Field(..., description="Date of the away team's last game counted")
    home_xg: float
    away_xg: float
    home_win_prob: float = Field(..., ge=0, le=1)
    draw_prob: float = Field(..., ge=0, le=1)
    away_win_prob: float = Field(..., ge=0, le=1)
    top_scorelines: List[Scoreline] = Field(..., description="The 5 most likely final scores")
    features: Dict[str, Optional[float]] = Field(
        ..., description="The 16 form numbers (null if the data has no shot or corner stats)"
    )
    model_label: str = Field(..., description="Which pre-match method made the forecast")
    trained_model_used: bool


class PrematchSeason(BaseModel):
    """One season in the dataset and how many fixtures in it can be forecast."""

    season: str
    fixtures: int


class PrematchInfo(BaseModel):
    """Whether the dataset is loaded, plus what the page needs to describe it."""

    available: bool
    message: Optional[str] = Field(None, description="Why the dataset is not available")
    model_label: str
    trained_model_used: bool
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    fixtures: int = Field(0, description="Matches with all 16 form numbers")
    seasons: List[PrematchSeason] = []
    accuracy_season: Optional[str] = Field(None, description="Newest full season in the data")
    accuracy_matches: Optional[int] = None
    accuracy_correct: Optional[int] = Field(
        None, description="Matches where the model's most likely result (home/draw/away) happened"
    )


class MarketOutcome(BaseModel):
    """One row of the Kalshi comparison: one outcome's prices, our probability and the suggestion."""

    outcome: str = Field(..., description='"home", "draw" or "away"')
    label: str = Field(..., description='e.g. "Coventry win"')
    ticker: Optional[str] = None
    status: Optional[str] = Field(None, description='Kalshi market status, "active" when open')
    yes_bid: Optional[float] = Field(None, description="Best price someone will pay for YES, in dollars")
    yes_ask: Optional[float] = Field(None, description="Best price someone will sell YES for, in dollars")
    last_price: Optional[float] = None
    spread: Optional[float] = Field(None, description="ask minus bid, in dollars")
    implied_prob: Optional[float] = Field(None, description="Middle of bid and ask (else last price)")
    model_prob: float = Field(..., ge=0, le=1)
    edge_cents: Optional[float] = Field(
        None, description="How far the model is past the price a trader would get (negative: inside the spread)"
    )
    signal: str = Field(..., description='BUY YES, SELL YES, HOLD, or "LOW CONFIDENCE: ..."')
    reason: str


class MarketComparison(BaseModel):
    """Model vs Kalshi for one match. Suggestions only: nothing is ever traded."""

    ticker: str
    event_ticker: str
    event_title: str
    match_date: str
    home_team: str = Field(..., description="Home team as our dataset spells it")
    away_team: str
    home_away_confirmed: bool = Field(..., description="False if the order was assumed from the title")
    threshold: float
    source: str = Field(..., description='"Live Kalshi prices" or "SAMPLE DATA, not live"')
    is_sample: bool
    headline: str
    outcomes: List[MarketOutcome]
    warnings: List[str]
    model_label: str
    trained_model_used: bool
    home_xg: float
    away_xg: float
    home_form_as_of: str
    away_form_as_of: str
