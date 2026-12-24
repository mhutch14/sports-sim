# Architecture

## Data flow

```mermaid
flowchart TD
    subgraph Collect["1. Collect (src/sportsim/mlb/scrapers)"]
        BR[Baseball-Reference pages] --> BREF[bref.py]
        BREF --> CACHE[(data/cache/*.html)]
    end
    subgraph Store["2. Store (data/mlb/SEASON)"]
        BREF --> CSV[(teams_*.csv, players_*.csv, rosters_*.csv)]
    end
    subgraph DB["3. Database (src/sportsim/mlb/db.py)"]
        CSV --> SQL[(data/sportsim.db)]
    end
    subgraph Model["4. Model (src/sportsim/mlb/sim)"]
        SQL --> RATE[Outcome rates per player]
        RATE --> PA[Plate appearance]
        PA --> GAME[Game]
        GAME --> SEASON[Series / season]
    end
```

## Key ideas

| Concept | Where | Notes |
|---|---|---|
| `player_id` | every player CSV | Baseball-Reference ID (e.g. `judgeaa01`). The join key across all tables. |
| `team` | player CSVs | Baseball-Reference abbreviation (e.g. `NYY`, `ATH`). |
| Ratings | `batting_ratings`, `pitching_ratings` | Chance of each PA outcome (`p_so` … `p_out`), sums to 1, regressed to league average, park-neutral. See DATABASE.md. |
| Database | `data/sportsim.db` | SQLite. `batting_totals` / `pitching_totals` = one row per player-season. See DATABASE.md. |
| Page cache | `data/cache/` | Re-running the scraper is free; use `--refresh` to re-download. |
| One package, many sports | `src/sportsim/<sport>/` | Each sport gets its own `scrapers/` and `sim/`. Shared code can go in `src/sportsim/common/` later. |

## Folder → responsibility

```
src/sportsim/
├── __init__.py
└── mlb/
    ├── scrapers/
    │   ├── bref.py      fetch + parse + save CSVs
    │   ├── mlbstats.py  MLB Stats API: stats, games, lineups, rosters
    │   └── savant.py    Baseball Savant: pitch quality, form, fielding, base-running
    ├── db.py            CSVs → SQLite, season totals, query helper
    ├── parks.py         home/road splits → park factors; neutralize ratings, apply a park
    ├── ratings.py       season totals → per-PA outcome rates (league_rates, *_ratings tables)
    ├── projections.py   3 past seasons + this one so far → expected rates per player
    ├── matchup.py       batter × pitcher × handedness → chances for one plate appearance
    ├── defense.py       fielding and base-running → runs per game for a lineup
    ├── rosters.py       monthly rosters + daily moves → who is active on a given day
    ├── fatigue.py       last three days' pitches → which relievers are available
    ├── weather.py       temperature and wind → multiplier per outcome
    ├── playing_time.py  40-man rosters, injuries, past use → who plays the rest of the season
    ├── season.py        rest of the schedule → standings and playoff odds
    ├── backtest.py      judge probabilities against real games (see BACKTEST.md)
    ├── crossval.py      the same on 2021-2024, refitting without the season being scored
    ├── season_crossval.py   the same for projected standings
    ├── daily.py         log win odds before each game, score them later (see DAILY_LOG.md)
    ├── odds.py          sportsbooks' closing odds, matched to games
    ├── crosscheck.py    Stats API vs Baseball-Reference totals
    └── sim/
        ├── setup.py     who plays: lineups, starters, bullpens, park, home field
        ├── engine.py    plays the games
        ├── boxscore.py  what each batter and pitcher did in them (only when asked for)
        └── transitions.csv   how runners move on each outcome, counted from 900 real games
```
