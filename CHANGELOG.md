# Changelog

Newest first. Add a line here whenever you finish something worth remembering.

## 2026-12-24
- Added the data files for Ballpark, a web page that plays games in the browser (`python -m sportsim.mlb.website --season 2027 --update --out FOLDER`): each player's projected chances, likely lineups and bullpens, projected standings, the schedule and the daily log. `--check FILE` writes games that test the browser's copy of the engine against this one. Model and odds are unchanged.
- `website` can run every day by itself: next season from November on, today's injured list, injured players out of the likely lineup, and `--log-only`. A GitHub job in the website's repository runs it and the daily log.
- The downloader now works months before a season: 40-man rosters are read as of today, and having no roster moves yet is fine.
- Projected standings now tell starters from relievers better (`starter_features` in `playing_time.py`): starts given to the wrong pitcher fell from 33.9% to 30.2% on unseen 2025-26. Win totals don't get measurably better (+0.01, -0.02 to +0.04), and even knowing every future start would gain only about 0.1 wins. No new data needed.
- Tried tuning the season forecast separately from single games: different weights for sim and Elo by time of year, and a different spread. Fitted on the other seasons of 2021-2024, no version beats today's settings, and even fitting on the seasons being scored gains only 0.04 wins. Left as it was.
- Fixed preseason projected standings: with the day's change to Elo, ratings were pulled toward average twice before a season's first game.
- Added a bigger, fair test for projected standings (`python -m sportsim.mlb.season_crossval`, about 5 minutes): 2021-2024, six dates a season, each season projected by a model fitted without it. Use `--save` and `--against` to try ideas.
- Added a daily log of win odds for 2027 (`python -m sportsim.mlb.daily run`): updates the data, simulates each game once its lineups are posted, and saves the odds with the time and model version in `predictions/`. Saved lines never change. `daily score` compares them with Elo and the home win rate, `daily replay` runs past days as if live. See docs/DAILY_LOG.md.
- The downloader and Elo now work in the first days of a season: teams without home or road games yet, rosters before April 1, and Elo's pull toward average before the first game. "Today" now means the date in New York, also on machines set to UTC.
- Added box scores (`python -m sportsim.mlb.sim NYY BOS --box`, or `box=BoxScore()` in `engine.simulate`): runs by inning, and what each batter, the starters and the bullpens did. Win odds and scores are unchanged. Relievers share one line, and there are no earned runs, because the engine doesn't model individual relievers or errors.
- Park factors are now split by the side the batter stands on (`pf_hr_l`, `pf_hr_r`...), shrunk toward the overall factor. No measurable gain in win odds on 2021-2024: +0.2 log loss x1000 for the sim (-0.1 to +0.6), +0.1 for sim + Elo (-0.1 to +0.3). Needs new data: rerun the `mlbstats` download (a few minutes) and `db build`, then `sportsim.mlb.odds` if you use it. Without it everything runs as before.
- Bullpens now use day-by-day rosters (`rosters.py`): injuries, call-ups and trades count from the day they happen. They cover 99% of real relief appearances, up from 83%, but win odds don't get measurably better. Needs new data: rerun the `mlbstats` download (a minute or two) and `db build`, then `sportsim.mlb.odds` if you use it.
- `mlbstats --only` downloads just the files you name, for a quick update each morning.
- Retested minor-league stats on 9,718 games of 2021-2024: slightly better hitter projections, no gain in win odds (-0.1 log loss x1000, -0.7 to +0.4). Still left out.
- Added a bigger, fair test on 2021-2024 (`python -m sportsim.mlb.crossval`): 9,718 games, each season scored by a model fitted without it. Sim + Elo now clearly beats Elo (+3.7 log loss x1000, +2.1 to +5.4). Use it to choose between ideas and save 2025-2026 for final checks. Needs new data for 2021-22: rerun the `mlbstats` download and `db build`, then `sportsim.mlb.odds` if you use it.
- 2021 is played by its own rules: 7-inning doubleheaders, and pitchers who bat like pitchers.
- Less overconfident: pitcher projections were too far apart and are now pulled toward average (`SPREAD` in `projections.py`). Calibration slope on unseen 2025-26 games went from 0.81 to 0.89 for the sim and 0.93 to 0.97 for sim + Elo (1 is perfect). No measurable change in how well games or standings are predicted.
- Tried minor-league stats and left them out: better hitter projections, but no better win odds or standings. Kept on the `minor-leagues` branch.
- Projected standings now account for playing time and depth (`playing_time.py`): injuries, returns, backups and spare starters, from 40-man rosters. Typical miss on unseen 2025-26: 8.38 to 8.28 wins from April 1, 6.42 to 6.25 from June 1, no change from August 1. Needs new data: rerun the `mlbstats` download and `db build`, then `sportsim.mlb.odds` if you use it.
- Projections now use form during the season: expected vs actual results, exit velocity, whiffs and pitch speed so far, from Baseball Savant. Rest-of-season projections improved in 11 of 12 checks (not hitters in 2026); no measurable change in win odds or standings. Hitters' contact quality from past seasons didn't help and was left out. To get the new data, rerun the `mlbstats` download and `db build`, then `sportsim.mlb.odds` if you use it.
- Added projected standings with playoff and title odds (`python -m sportsim.mlb.season`). Much closer than going by the record so far, about equal to Elo alone.
- Added weather (`weather.py`, and `--temp` / `--wind` for single games) and corrected the sim's run level: 9.06 runs per game on 2025-26, down from 9.21 (real: 8.93), and totals are predicted better. No gain in win odds.
- Past games now use real fielding positions instead of inferred ones. No measurable difference.
- Added fielding (including catcher framing), base-running and tired bullpens to the sim (`defense.py`, `fatigue.py`), from Baseball Savant and daily pitch counts. Small gain on unseen 2025-26 games: +0.8 log loss x1000 for the sim (-0.1 to +1.8). See docs/BACKTEST.md. To get the new data, rerun the `mlbstats` download and `db build`.
- Pitcher projections now use pitch quality (velocity, whiffs, ground balls...) from Baseball Savant. Error on 2025-2026 is 1.3 and 2.6 wOBA points lower; no measurable change in game predictions.
- Added a comparison with sportsbooks' closing odds (`sportsim.mlb.odds`, `backtest market`). On 1,614 games of 2026 the books lead sim + Elo narrowly (log loss 0.6794 vs 0.6809). The odds file must be downloaded by hand, see docs/BACKTEST.md.
- Added the game simulator (`python -m sportsim.mlb.sim NYY BOS`): multi-year projections with aging, batter-vs-pitcher matchups with handedness, real lineups, starters and active bullpens, and an engine whose base-running was measured from 900 real games.
- Added a backtest that judges win probabilities on unseen seasons, against Elo and home-field baselines. See docs/BACKTEST.md.
- The MLB Stats API is now the main data source. Baseball-Reference is a cross-check.
- Added park factors (`sportsim.mlb.parks`) from MLB Stats API home/road splits (`scrapers.mlbstats`): per outcome, up to 3 seasons, aware of venue changes and moved fences, shrunk by measured noise. `batting_ratings` / `pitching_ratings` are now park-neutral.

## 2026-12-20
- Added outcome ratings (`sportsim.mlb.ratings`): per-plate-appearance chances of SO, BB, HBP, 1B, 2B, 3B, HR and in-play out for every batter and pitcher, regressed toward league average with per-outcome stabilization points. Writes `league_rates`, `batting_ratings`, `pitching_ratings`; runs automatically at the end of `db build`. See docs/DATABASE.md.

## 2026-11-23
- Added SQLite database (`sportsim.mlb.db`): loads scraped CSVs into `data/sportsim.db`, combines traded players into season totals with recomputed rate stats, extracts bats/throws, CLI for build / tables / query. See docs/DATABASE.md.
- Project set up: package layout, docs, tests, GitHub Actions.
- Added Baseball-Reference scraper (`sportsim.mlb.scrapers.bref`): team batting/pitching, player batting/pitching, optional 40-man rosters. Rate-limited to 15 requests/min with a local page cache.
