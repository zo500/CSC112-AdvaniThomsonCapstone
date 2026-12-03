"""Where match data comes from.

`MatchSource` is the "plug shape" every data source must fit. The rest of the
API only talks to a MatchSource, so the endpoints do not care where matches
come from. Today the only source is BankSource (StatsBomb replays, bank.py).

A source must fill in list_matches, get_match, get_state and get_features.
The search, season and random helpers below are written once here, on top of
list_matches, so every source gets them for free.
"""
import random
from typing import Dict, List, Optional

from app.schemas import LiveMatchState, MatchSummary, SeasonSummary


class MatchSource:
    """Base class for data sources."""

    def list_matches(self) -> List[MatchSummary]:
        """Return every match this source knows about."""
        raise NotImplementedError

    def get_match(self, match_id: str) -> Optional[MatchSummary]:
        """Return one match's summary, or None if the id is unknown."""
        raise NotImplementedError

    def get_state(self, match_id: str, minute: int) -> LiveMatchState:
        """Return the match's numbers (goals, shots, corners) at the given minute."""
        raise NotImplementedError

    def get_features(self, match_id: str) -> Dict[str, float]:
        """The match's own 16 rolling-form numbers (e.g. home_att_5), used by the model."""
        raise NotImplementedError

    # ---------- Helpers shared by every source ----------

    def search_matches(
        self,
        team: Optional[str] = None,
        season: Optional[str] = None,
        league: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[MatchSummary]:
        """Matches whose home or away team contains `team` (any case), filtered by season/league."""
        results = []
        for match in self.list_matches():
            if team and team.strip().lower() not in (match.home_team + " " + match.away_team).lower():
                continue
            if season and match.season != season:
                continue
            if league and match.league != league:
                continue
            results.append(match)
        if limit is not None:
            results = results[:limit]
        return results

    def list_seasons(self) -> List[SeasonSummary]:
        """Each (league, season) pair with how many matches it has. Matches without a season are skipped."""
        counts: Dict[tuple, int] = {}
        for match in self.list_matches():
            if match.season:
                key = (match.league, match.season)
                counts[key] = counts.get(key, 0) + 1
        return [
            SeasonSummary(league=league, season=season, matches=count)
            for (league, season), count in sorted(counts.items())
        ]

    def random_match(
        self,
        team: Optional[str] = None,
        season: Optional[str] = None,
        league: Optional[str] = None,
    ) -> Optional[MatchSummary]:
        """A random match matching the filters, or None if nothing matches."""
        candidates = self.search_matches(team=team, season=season, league=league)
        if not candidates:
            return None
        return random.choice(candidates)
