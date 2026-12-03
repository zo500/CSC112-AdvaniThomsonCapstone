# Data sources

## StatsBomb open data (real matches)

The live page replays **real matches** using event data from
**StatsBomb open data**: <https://github.com/statsbomb/open-data>.
Data provided by StatsBomb. Thank you to StatsBomb for making it freely available.

### What the licence says (read before sharing anything)

The repo's `LICENSE.pdf` is the *StatsBomb Public Data User Agreement*
(last updated 8 September 2023). In short:

- The data is for analysis and research. You may share **analysis and conclusions** publicly.
- **§1.2.1:** you may not "edit, distort, distribute, reproduce, sell or in any way provide
  the data to any external or third party".
- **§7:** the data is StatsBomb's property. You may not modify, transfer or distribute it
  without their written consent.
- **§1.4 and the README:** anything you publish that uses the data must credit StatsBomb as
  the source **and use the StatsBomb logo** (from their Media Pack:
  <https://statsbomb.com/media-pack/>).
- StatsBomb asks users to register at <https://www.statsbomb.com/resource-centre>.

**What this means for this project:** our match bank is built *from* their data, so it is
**not committed to git** (`/api/data/` is gitignored). Everyone rebuilds it themselves with the
script below. The page and the API description credit StatsBomb with a link. If this project
is published or presented outside the course, add the StatsBomb logo as §1.4 requires.

### Rebuilding the match bank

From the `api/` folder:

```bash
# Quick test: first 40 Premier League 2015/16 matches by date (about 15 seconds)
.venv/bin/python scripts/build_match_bank.py 2 27 data/match_bank.json --limit 40

# Full Premier League 2015/16 (380 matches, about 2-3 minutes)
.venv/bin/python scripts/build_match_bank.py 2 27 data/match_bank.json
```

The arguments are the competition id, the season id, the output file, and an optional `--limit N`.
Running the script for another competition **adds** that competition to the same file and then
recomputes every match's form features. Other 2015/16 leagues:

| League | competition id | season id | matches |
|---|---|---|---|
| Premier League | 2 | 27 | 380 |
| La Liga | 11 | 27 | 380 |
| Serie A | 12 | 27 | 380 |
| Ligue 1 | 7 | 27 | 377 |
| 1. Bundesliga | 9 | 27 and 281 | 34 each |

Restart the API after rebuilding. It loads `data/match_bank.json` at startup. The bank is the
**only** source of matches; there are no made-up matches. If the file is missing, the API still
starts with an empty match list, and the page says to build the bank. To use a different file,
set the `MATCH_BANK_PATH` environment variable (the tests do this with a small hand-made bank).

### How events become our stats

The definitions match the partner's training data (`Datasets/PremierLeague.csv`, where total
shots = shots on goal + shots off goal):

- **Shots on target** are shots whose outcome is *Goal*, *Saved* or *Saved To Post*.
- **Total shots** are shots on target plus off target (*Off T*, *Wayward*, *Post*,
  *Saved Off Target*). **Blocked shots are not counted.**
- **Goals** are *Goal* shots plus *Own Goal For* events. An own goal is not a shot.
  *Own Goal Against* is the same goal seen from the other team, so it is skipped.
- **Corners** are *Pass* events whose pass type is *Corner*.
- **Replay clock:** StatsBomb restarts the second half at minute 45, so first-half stoppage time
  overlaps it. We add the first-half stoppage length to every second-half minute. The match
  ends at its last event, and never before minute 90.
- **Form features:** for each match, each team's average over its previous (up to) 5 matches in
  the bank. This uses the same method as the partner's notebook:
  `shift(1).rolling(5, min_periods=1).mean()`. A team's first match has no form, so that match
  is not offered.

Note: the real files do not always use the spec's spelling. For example, the files say
"Saved to Post" and "Saved Off Target". The code compares outcome names in lower case, and it
stops with an error on any outcome it does not recognise.
