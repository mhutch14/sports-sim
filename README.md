# Sports Sim

A game simulator for different sports, driven by real player and team data. **MLB comes first**; other sports will be added later under the same package.

## Status

| Area | Status |
|---|---|
| Data: MLB Stats API (main source) | ✅ Player stats, splits, lineups, rosters, results |
| Data: Baseball-Reference | ✅ Cross-check, and `ratings.py` |
| Park factors, handedness, projections, fielding, base-running, weather | ✅ Working |
| Game engine with lineups and bullpens | ✅ Working |
| Backtest | ✅ Well calibrated; sim + Elo beats Elo alone on 2025-26 ([results](docs/BACKTEST.md)) |
| Season simulation: standings and playoff odds | ✅ Working |
| Daily log of win odds, scored afterwards | ✅ Ready for 2027 ([how](docs/DAILY_LOG.md)) |
| Box scores | ✅ Working (bullpen as one line) |
| Other sports | 💭 Later |

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full plan.

## How it fits together

```mermaid
flowchart LR
    A[MLB Stats API] -->|scrapers/mlbstats.py| B[(data/mlb/SEASON/*.csv)]
    X[Baseball-Reference] -.->|cross-check| B
    B -->|db.py build| DB[(data/sportsim.db)]
    DB --> P[projections.py + parks.py]
    P --> S[sim/setup.py: lineups, starters, bullpens, matchup.py]
    S --> E[sim/engine.py]
    E --> R[win probability]
    R --> T[backtest.py]
```

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

```bash
git clone https://github.com/mhutch14/sports-sim.git
cd sports-sim
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Simulate a game

```bash
python -m sportsim.mlb.scrapers.mlbstats --years 9     # download 2018-2026, ~30 minutes, once
python -m sportsim.mlb.db build
python -m sportsim.mlb.sim NYY BOS                     # away team first, then home
python -m sportsim.mlb.sim NYY BOS --date 2026-08-15   # as things stood on that date
python -m sportsim.mlb.sim NYY BOS --box               # plus the box score of one simulated game
python -m sportsim.mlb.sim NYY BOS --temp 88 --wind "12 mph, Out To CF"
```

During a season, add `--refresh --years 1` to the download to get the latest stats. The date defaults to the day after the last game loaded.

## Project the standings

```bash
python -m sportsim.mlb.season --date 2026-07-01        # wins, playoff and title odds from that day on
```

## Log the odds every day

```bash
python -m sportsim.mlb.daily run --watch 20            # updates the data, then logs each game once its lineups are posted
python -m sportsim.mlb.daily score                     # how the log is doing, next to Elo and the home win rate
```

See [docs/DAILY_LOG.md](docs/DAILY_LOG.md).

## Put it on the website

```bash
python -m sportsim.mlb.website --season 2027 --update --out ../mhutch14.github.io/pages/ballpark-data
```

Writes the data for the Ballpark page, which has its own copy of the engine in JavaScript. If you change the engine or `setup.py`, change `pages/ballpark-core.js` there too, and add `--check ../mhutch14.github.io/tests/unit/fixtures/ballpark-check.json` to test one against the other.

## Check how good it is

```bash
python -m sportsim.mlb.backtest games
```

See [docs/BACKTEST.md](docs/BACKTEST.md) for the results and how to read them.

## Baseball-Reference (optional)

```bash
python -m sportsim.mlb.scrapers.bref              # 2026 season, ~2 minutes
python -m sportsim.mlb.db build
python -m sportsim.mlb.crosscheck                 # do the two sources agree?
```

The CSVs go to `data/mlb/<season>/` and the database to `data/sportsim.db`; see [docs/DATABASE.md](docs/DATABASE.md) for the tables. Data is **not committed to git**; each machine downloads its own copy (see [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)).

## Run the tests

```bash
pytest
```

Tests also run automatically on GitHub every time you push.

## Project layout

```
sports-sim/
├── src/sportsim/          # the Python package
│   └── mlb/
│       ├── scrapers/      # data collection (mlbstats.py, savant.py, bref.py)
│       ├── db.py          # CSV → SQLite loader + query helper
│       ├── parks.py       # home/road splits → park factors
│       ├── projections.py # what each player is expected to do next
│       ├── matchup.py     # batter vs pitcher, handedness
│       ├── defense.py     # fielding and base-running
│       ├── fatigue.py     # tired relievers
│       ├── weather.py     # temperature and wind
│       ├── season.py      # projected standings
│       ├── backtest.py    # is it any good?
│       ├── daily.py       # logs win odds before each game, scores them later
│       ├── website.py     # data files for the web page
│       ├── ratings.py     # season totals → per-PA outcome rates
│       └── sim/           # setup.py (who plays), engine.py (the game), boxscore.py
├── tests/                 # pytest tests (offline, no network)
├── predictions/           # the daily log (kept in git)
├── data/                  # scraped data + page cache (git-ignored)
├── docs/                  # roadmap, architecture, database, data sources, git guide
├── .github/workflows/     # automatic tests on push
├── pyproject.toml         # package + dependencies
└── CHANGELOG.md           # what changed, by date
```

## Working on it

Day-to-day git commands are in [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md).
