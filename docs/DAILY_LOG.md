# Daily log of win odds

A backtest can always be doubted: did something from after the game slip in? A log written **before** each game can't be. From Opening Day 2027 (March 24), `daily.py` saves the odds of every regular-season game once its lineups are posted, and scores them later.

```bash
python -m sportsim.mlb.daily run --watch 20    # start late morning, leave it on: looks again every 20 minutes until the last game
python -m sportsim.mlb.daily run               # or: one look now. Run it several times a day
python -m sportsim.mlb.daily score             # the season so far
git add predictions && git commit -m "Predictions" && git push      # each day
```

## What happens in a `run`
1. **Update the data**, once a day: results, roster moves and pitch counts. New stats and rosters at the start of each month, the same snapshots the backtest uses. About 3 minutes late in the season.
2. **Find the games** that haven't started and have both lineups and starters announced, usually 3 to 4 hours before first pitch.
3. **Simulate** each 20,000 times and mix with Elo.
4. **Add one line per game** to `predictions/2027.csv`.

## What is saved

| Column | |
|---|---|
| `logged_at`, `start` | when it was saved and when the game was due to start (UTC) |
| `p_final` | **the prediction**: chance that the home team wins, sim + Elo |
| `p_sim`, `p_elo`, `p_home_rate` | the sim and Elo alone, and the home win rate of the three seasons before |
| `runs` | average total runs in the sim |
| `model` | fingerprint of the code and weights behind the odds. Any change to them gives a new one |
| `commit` | the git commit to find that code; `+` means there were uncommitted changes |
| `away_sp`, `home_sp`, lineups, `temp`, `wind`, `wind_to`, `stats_as_of` | what the odds were based on |
| `mode` | `live` or `replay` |

## Rules
- **Saved odds never change.** A game is logged once. If a starter is scratched afterwards, the line stays and `score` says how many games that happened to. `run` and `score` stop if a line that was committed has been changed or removed.
- **Commit and push every day.** The time on GitHub is what proves the odds came first.
- **Nothing after first pitch.** The clock is checked before and after simulating. Second games of doubleheaders and games without a set time only need MLB's status to say they haven't begun, because their listed times aren't real.
- **Postponed games** aren't scored, and are logged again on the new date.
- **Missed games** can't be added later. `score` counts them.

## On a computer or in the cloud
Both work and need no account or key. Pick **one** place to run it.

- **Computer:** keep the `data` folder. If it is missing, the first run downloads just what the odds need (8 to 9 minutes) and builds the database.
- **Cloud machine that starts empty:** do `git pull` and `pip install -e .` first and push `predictions/` afterwards, or the log is lost with the machine. Every start repeats that download, so one long `--watch` run beats several short ones.

**It is scheduled** from Opening Day 2027, once the Ballpark page is live: a GitHub job in the website's repository ([ballpark.yml](https://github.com/mhutch14/mhutch14.github.io/blob/master/.github/workflows/ballpark.yml)) looks every 20 minutes on game days. Its log is in that repository, in `ballpark-log/2027.csv`, where the page reads it. To score it, copy it to a folder and run `python -m sportsim.mlb.daily score --log 2027.csv`, or look at the page's Track record tab. Don't also run it here, or there will be two logs.

## Dry run: July 20 to August 2, 2026

`daily replay` ran these 14 days as if live, looking at 12, 3, 6 and 9 PM ET. The point was to check that everything runs, **not** to judge or tune the model: nothing was changed because of these scores. It used the model from before park factors were split by batter side (version 606370e475). The log is [predictions/dry-run-2026.csv](../predictions/dry-run-2026.csv).

- **186 of 192 games logged and scored.** The other 6 lineups were posted after one look and the game began before the next. `--watch 20` closes that gap.
- **Nothing leaked in:** on the two days checked (31 games), odds from the cut-down replay database are identical to those from the full one.

| | Log loss | Brier | Winners picked |
|---|---|---|---|
| **sim + Elo** | **0.6851** | **0.2460** | 55.9% |
| Elo | 0.6854 | 0.2462 | 53.2% |
| sim | 0.6880 | 0.2475 | 53.8% |
| home win rate | 0.6929 | 0.2499 | 51.6% |

Gain of sim + Elo in log loss x1000: +0.3 over Elo (-9.2 to +10.3) and +7.8 over the home win rate (-1.5 to +18.7). **Both could be luck.** Two weeks can't separate the models; most of a season is needed.

One difference from real life: MLB keeps only a few versions of each game's page, and no lineup in the replay changed after logging. Expect some late scratches in 2027.
