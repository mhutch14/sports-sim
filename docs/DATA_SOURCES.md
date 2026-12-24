# Data sources

## MLB Stats API (main source)

JSON at `https://statsapi.mlb.com/api/v1/`, downloaded by `src/sportsim/mlb/scrapers/mlbstats.py`: about 75 requests per season (including Baseball Savant's), plus 360 for rosters, 185 for daily pitcher workloads and 15 for fielding positions in seasons since 2021. List endpoints return only 50 rows unless you pass `limit`.

It is the main source because it has what the sim needs and Baseball-Reference's season tables don't: stats up to any date (no peeking in backtests), starting lineups, rosters, splits, and results. `python -m sportsim.mlb.crosscheck` compares the two; their 2026 batting totals are identical.

`src/sportsim/mlb/sim/transitions.csv` (how runners advance) was counted from the play-by-play of 900 randomly chosen 2024 games.

## Baseball Savant (pitch quality, form, fielding, base-running)

Five CSVs per season from MLB's Statcast site, downloaded by `scrapers/savant.py` as part of `mlbstats`: velocity, whiffs, chases, ground balls and contact quality for each pitcher; expected results, exit velocity, whiffs and pitch speed up to the start of each month for everyone (form); runs saved and outs at each position for each fielder; base-running runs for each runner; each team's home and road totals by the side the batter stood on (for park factors). Those totals match the MLB Stats API's exactly for 2023, and all but 14 of about 90,000 plate appearances for 2018.

## Betting lines

| Source | Verdict |
|---|---|
| [Bet Better on Mendeley Data](https://data.mendeley.com/datasets/5mygfmbjsj/1) | **Used.** Free, CC BY 4.0 (credit Bet Better, doi:10.17632/5mygfmbjsj.1). MLB closing odds for 2026 only, margin removed. |
| [The Odds API](https://the-odds-api.com/historical-odds-data/) | Best paid option: history from mid-2020. Its terms allow storing and analysing the data, not reselling it. |
| Kalshi, Polymarket | Not used: terms look restrictive for this purpose. |
| Scraped sportsbook sites | Not used: no clear right to the data. |

## Baseball-Reference (cross-check)

| | |
|---|---|
| Site | https://www.baseball-reference.com |
| Code | `src/sportsim/mlb/scrapers/bref.py` |
| Rate limit | 20 requests/minute (Sports Reference bot policy). Going over can block you for up to a day. |
| Our setting | 1 request every 4 s (15/min) + local page cache |
| Policies | https://www.sports-reference.com/bot-traffic.html · https://www.sports-reference.com/data_use.html |

**Pages used per season**

| Page | URL pattern | Tables |
|---|---|---|
| League | `/leagues/majors/<season>.shtml` | team standard batting / pitching, list of team abbreviations |
| Team | `/teams/<ABBR>/<season>.shtml` | player standard batting / pitching |
| Roster | `/teams/<ABBR>/<season>-roster.shtml` | 40-man roster (`the40man`) |

**Quirks the scraper handles**
- Many tables are hidden inside HTML comments; the scraper parses those too.
- Table ids get renamed from time to time. The scraper tries known ids first, then falls back to any `*standard*batting` / `*standard*pitching` table. If something comes back empty, check `data/mlb/<season>/table_ids_seen.txt`.
- Repeated header rows and "Team Totals" / "League Average" rows are dropped.

**Why the data isn't in git:** Sports Reference licenses much of its data from third parties and limits redistribution, and this repo is public. Each machine scrapes its own copy into the git-ignored `data/` folder.
