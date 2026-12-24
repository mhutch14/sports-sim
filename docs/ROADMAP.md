# Roadmap

```mermaid
flowchart LR
    P1[1 - Scrape data] --> P2[2 - SQLite database] --> P3[3 - Key stats / ratings] --> P4[4 - Sim engine] --> P5["5 - main.py to run sims"]
    style P1 fill:#9f9,stroke:#333
    style P2 fill:#9f9,stroke:#333
    style P3 fill:#9f9,stroke:#333
```

## Phase 1: Data ✅
- [x] Baseball-Reference scraper: team + player season stats
- [x] 40-man rosters (`--rosters`)
- [x] MLB Stats API client for live rosters / depth charts / transactions
- [x] Combine traded players' rows by `player_id` (in the database)
- [x] Platoon splits (stats vs LHP / RHP)

## Phase 2: Database (SQLite, free and built into Python) ✅
- [x] Load the scraped CSVs into `data/sportsim.db` (tables: teams, players, batting, pitching, rosters)
- [x] `player_id` / `team` as keys so tables join cleanly
- [x] One command to rebuild the database after each scrape (`python -m sportsim.mlb.db build`)
- [x] Season totals with traded players combined (`batting_totals`, `pitching_totals`)
- [x] Handedness (bats / throws) from Baseball-Reference name markers

## Phase 3: Which stats matter (ratings) ✅
- [x] Turn season stats into per-plate-appearance outcome rates (K, BB, HBP, 1B, 2B, 3B, HR, out) (`ratings.py`)
- [x] Regress small samples toward league average (per-outcome stabilization points)
- [x] Park factors per outcome, divided out of ratings (`parks.py`)
- [x] Park factors by batter handedness (small, no measurable gain in win odds)

## Phase 4: Simulation engine
- [x] Batter-vs-pitcher matchup model (e.g. log5 / odds-ratio)
- [x] Base-running & out logic, innings, extras
- [x] Lineups and starting pitcher / bullpen usage
- [x] Box score output (`boxscore.py`, `--box`)
- [ ] Individual relievers in box scores (the engine plays the bullpen as a whole)

- [x] Monte Carlo: run a matchup N times → win probability, score distribution
- [x] Full schedule → standings and playoff odds (`python -m sportsim.mlb.season`)

## Phase 5: `main.py` to run simulations
- [x] `python -m sportsim.mlb.sim NYY BOS --date 2026-08-15`
- [x] Print win probability summary

## Done along the way
- [x] MLB Stats API as main data source, Baseball-Reference as cross-check (`crosscheck.py`: identical 2026 totals)
- [x] Backtest that judges probabilities, with Elo and home-field baselines ([BACKTEST.md](BACKTEST.md))
- [x] Multi-year projections with aging and newcomer priors (`projections.py`)

## Ideas, best first
- [x] Compare with betting lines ([BACKTEST.md](BACKTEST.md))
- [x] Better pitcher projections (pitch-level data)
- [x] Fielding and base-running (`defense.py`)
- [x] Bullpen availability: who pitched in the last three days (`fatigue.py`)
- [x] Real fielding positions (made no measurable difference)
- [x] Weather (`weather.py`)
- [x] Hitters' contact quality and in-season form (`projections.py`)
- [x] Playing time and depth in the season sim: injuries, backups, more than five starters (`playing_time.py`)
- [x] Fix overconfidence: pitchers pulled toward average
- [x] Minor-league stats (tried, no better predictions; on the `minor-leagues` branch)
- [x] Score on 2021-2024 too, fairly (`crossval.py`)
- [x] Bullpens from day-by-day rosters (`rosters.py`; truer, but no better win odds)
- [x] Better starting pitcher workloads in the season sim (clearly better starters, win totals unchanged)
- [x] Mix sim and Elo by time of year in the season sim (tried on 2021-2024 with `season_crossval.py`, no gain; left as it is)
- [x] Log predictions before each 2027 game, then score them (`daily.py`, [DAILY_LOG.md](DAILY_LOG.md)); run it from Opening Day, March 24

## Later: Other sports
- [ ] Reuse the same layout: `sportsim/<sport>/scrapers`, `sportsim/<sport>/sim`
