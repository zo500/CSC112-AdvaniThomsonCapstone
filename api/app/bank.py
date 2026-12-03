"""BankSource: real matches from the StatsBomb match bank.

The bank is a JSON file made by scripts/build_match_bank.py. Each match has a
short timeline of events (minute, home/away, kind), its final stats and its
16 rolling-form features. The state at any minute is found by counting the
timeline up to that minute.

If the bank file has not been built yet, the source is simply empty: the API
still starts, and the page tells you to build the bank (docs/data-sources.md).

Data: StatsBomb open data, https://github.com/statsbomb/open-data
"""
import json
import os
from typing import Dict, List, Optional

from app.schemas import LiveMatchState, MatchSummary, TeamLiveStats
from app.sources import MatchSource
from app.statsbomb import count_side


class BankSource(MatchSource):
    """A MatchSource that replays real matches from the match bank file."""

    def __init__(self, path: str):
        """Load the bank once at startup. Matches without form features are left out.

        A missing file gives an empty source instead of an error, so the API
        and its /docs page still work before the bank is built.
        """
        self.found = os.path.exists(path)
        all_matches = []
        if self.found:
            with open(path, encoding="utf-8") as f:
                all_matches = json.load(f)["matches"]
        # A team's first match has no earlier form, so the model can't use it.
        playable = [m for m in all_matches if m.get("features")]
        # Newest first, which is what people usually want to see in a list.
        playable.sort(key=lambda m: (m["date"], m.get("kick_off", "")), reverse=True)
        self._matches: List[Dict] = playable
        self._by_id: Dict[str, Dict] = {m["id"]: m for m in playable}

    def _summary(self, match: Dict) -> MatchSummary:
        """Turn a raw bank record into the MatchSummary the API returns (no score, no spoilers)."""
        return MatchSummary(
            id=match["id"],
            league=match["league"],
            home_team=match["home_team"],
            away_team=match["away_team"],
            status="replay",
            minute=match["final_minute"],
            season=match["season"],
            date=match["date"],
        )

    def list_matches(self) -> List[MatchSummary]:
        """Every playable match, newest first."""
        return [self._summary(m) for m in self._matches]

    def get_match(self, match_id: str) -> Optional[MatchSummary]:
        """One match's summary, or None if the id is not in the bank."""
        match = self._by_id.get(match_id)
        return None if match is None else self._summary(match)

    def get_state(self, match_id: str, minute: int) -> LiveMatchState:
        """Count the timeline up to `minute`. Raises KeyError for an unknown id."""
        timeline = self._by_id[match_id]["timeline"]
        return LiveMatchState(
            minute=minute,
            home=TeamLiveStats(**count_side(timeline, "home", minute)),
            away=TeamLiveStats(**count_side(timeline, "away", minute)),
        )

    def get_features(self, match_id: str) -> Dict[str, float]:
        """The match's own rolling-form features, computed from its earlier matches.

        Raises KeyError for an unknown id (the endpoints check the id first).
        """
        return self._by_id[match_id]["features"]
