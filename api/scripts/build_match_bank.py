"""Build the match bank from StatsBomb open data.

Usage (run from the api/ folder):
    .venv/bin/python scripts/build_match_bank.py 2 27 data/match_bank.json --limit 40
    .venv/bin/python scripts/build_match_bank.py 2 27 data/match_bank.json

Arguments: competition id, season id, output path, optional --limit N (first N
matches by date). Premier League 2015/16 is competition 2, season 27.

It downloads each match's events, keeps only what the replay needs (a short
timeline, final stats, and rolling-form features), and never saves the raw
files. Running it for another competition ADDS that competition to the same
output file, then recomputes every match's form features.

Data: StatsBomb open data, https://github.com/statsbomb/open-data
Please read their user agreement (LICENSE.pdf in that repo). It does not allow
redistributing the data, so the output file is gitignored and not committed.
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Dict, List

# Let this script import the app package when run as scripts/build_match_bank.py.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from app.statsbomb import add_form_features, build_match_record  # noqa: E402

BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"


def download_json(url: str, tries: int = 3):
    """Download and parse a JSON file, retrying a couple of times on network errors."""
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except OSError as err:
            if attempt == tries:
                raise
            print(f"  retrying ({err})")
            time.sleep(2 * attempt)


def load_existing(path: str) -> List[Dict]:
    """Return the matches already in the output file, or [] if there is none."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)["matches"]


def main() -> None:
    """Download, process and save one competition-season."""
    parser = argparse.ArgumentParser(description="Build the match bank from StatsBomb open data.")
    parser.add_argument("competition_id", type=int)
    parser.add_argument("season_id", type=int)
    parser.add_argument("output", help="e.g. data/match_bank.json")
    parser.add_argument("--limit", type=int, default=None, help="only the first N matches by date")
    args = parser.parse_args()

    matches = download_json(f"{BASE_URL}/matches/{args.competition_id}/{args.season_id}.json")
    # Oldest first, so --limit takes the start of the season (form needs earlier matches).
    matches.sort(key=lambda m: (m["match_date"], m.get("kick_off") or "", m["match_id"]))
    if args.limit:
        matches = matches[: args.limit]
    print(f"{len(matches)} matches to process")

    new_records = []
    start = time.time()
    for number, match in enumerate(matches, start=1):
        events = download_json(f"{BASE_URL}/events/{match['match_id']}.json")
        record = build_match_record(match, events)
        new_records.append(record)

        # Sanity check: our goal count should equal the official score.
        stats = record["final_stats"]
        if (stats["home"]["goals"], stats["away"]["goals"]) != (record["home_score"], record["away_score"]):
            print(f"  WARNING score mismatch in {record['id']}: counted "
                  f"{stats['home']['goals']}-{stats['away']['goals']}, "
                  f"official {record['home_score']}-{record['away_score']}")
        if number % 10 == 0 or number == len(matches):
            print(f"  {number}/{len(matches)} done, {time.time() - start:.0f}s")

    # Keep matches from OTHER competitions/seasons already in the file, replace this one.
    new_keys = {(r["league"], r["season"]) for r in new_records}
    kept = [r for r in load_existing(args.output) if (r["league"], r["season"]) not in new_keys]
    all_records = kept + new_records
    add_form_features(all_records)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({
            "source": "StatsBomb open data (https://github.com/statsbomb/open-data)",
            "matches": all_records,
        }, f)

    playable = sum(1 for r in all_records if r["features"] is not None)
    print(f"Saved {len(all_records)} matches ({playable} with form features) to {args.output}")


if __name__ == "__main__":
    main()
