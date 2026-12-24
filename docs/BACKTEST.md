# Is the sim any good?

The sim is judged on its **probabilities**, not on how many winners it picks. Single baseball games are close to coin flips, so a model can pick 55% of winners and still be badly wrong about how sure it is.

```bash
python -m sportsim.mlb.scrapers.mlbstats --years 9    # once: 2018-2026, ~20 minutes
python -m sportsim.mlb.db build
python -m sportsim.mlb.backtest games                 # the scoreboard, ~1 minute
python -m sportsim.mlb.backtest market                # against sportsbooks; needs odds, see below
python -m sportsim.mlb.backtest features --seasons 2023 2024    # what each feature adds
python -m sportsim.mlb.backtest projections           # player projections alone
```

## Ground rules
- **No peeking.** A game is predicted from past seasons plus the latest start-of-month snapshot. Park factors, handedness and home-field effects come from earlier seasons.
- **Lineups and starters are the real ones.** They are announced a few hours before a game, so results describe predictions made at that point, not days ahead.
- **Tune on old seasons, test on new ones.** Projection constants were fitted on 2021-2024, and the Elo blend on 2023-2024. 2025 and 2026 have been scored three times: for the first version, after adding pitch quality, and after adding fielding, running and tired bullpens. If you change the model, compare on 2023-2024 first. Every time you tune against 2025-2026, they become less of a test.

## Results on 2025-2026 (4,859 games)

| | Log loss | Brier | Winners picked |
|---|---|---|---|
| **sim + Elo** | **0.6790** | **0.2431** | 55.6% |
| Elo (team results only) | 0.6817 | 0.2444 | 56.3% |
| sim | 0.6811 | 0.2441 | 55.3% |
| always the usual home win rate | 0.6908 | 0.2488 | 53.6% |
| coin flip | 0.6931 | 0.2500 | 46.4% |

Lower is better for log loss and Brier. With 1,000 simulations per game, the sim's log loss moves by about 0.0005 from run to run. This run was a lucky one: with 4,000 the sim scores 0.6816 and sim + Elo 0.6794.

Improvement in log loss x1000, with 95% range:

| | Gain |
|---|---|
| sim over home win rate | +9.7 (+5.5 to +14.2) |
| sim over Elo | +0.6 (-2.7 to +4.0): a tie |
| sim + Elo over Elo | +2.7 (+0.7 to +4.7) |

**Calibration** slope: 0.89 for the sim, 0.99 for sim + Elo (1 is perfect, below 1 is overconfident). The sim alone was at 1.01 before pitch quality was added, so its favourites are now a little too strong. Use sim + Elo for probabilities.

## Pitcher projections

Error predicting a pitcher's wOBA allowed, in points, for pitchers with 200+ batters faced:

| | 2025 | 2026 |
|---|---|---|
| assume everyone is average | 34.0 | 33.2 |
| results only (before) | 32.6 | 33.0 |
| **results + pitch quality (now)** | **31.3** | **30.4** |
| best possible (pure luck remains) | 25.3 | 24.8 |

Pitch quality is velocity, whiffs, chases, ground balls and contact quality over the past three seasons, from Baseball Savant, plus the share of games started. Weights were fitted on 2021-2024 (`pitch_weights.csv`).

**At game level the gain is too small to see**: 0.0 (-2.1 to +2.0) for the sim and +0.2 (-1.0 to +1.4) for sim + Elo, in log loss x1000 on 2025-2026.

## Fielding, base-running and tired bullpens

Gain in log loss x1000 over the model without them:

| Added | Sim | Sim + Elo |
|---|---|---|
| fielding (2023-24) | +0.7 (-0.2 to +1.7) | +0.3 (-0.3 to +0.9) |
| base-running (2023-24) | +0.7 (+0.1 to +1.3) | +0.4 (0.0 to +0.8) |
| tired bullpens (2023-24) | +0.1 (-0.7 to +0.8) | +0.2 (-0.3 to +0.6) |
| all three (2023-24) | +0.9 (-0.3 to +2.1) | +0.5 (-0.2 to +1.1) |
| **all three (2025-26, unseen)** | **+0.8 (-0.1 to +1.8)** | **+0.4 (-0.2 to +1.0)** |

Small, but the same size in both periods. Tired bullpens add nothing measurable to game predictions, even though the effect on who pitches is large. 2023-24 used 2,000 simulations per game and 2025-26 used 4,000, to keep simulation noise down.

- **Player values** predict the next season with 16-28% less error than calling everyone average (fitted on 2021-2024).
- **Positions are inferred** from the lineup and where players fielded before. Against 60 box scores from 2024, the catcher was right 97% of the time but the DH only 53%, which blurs the fielding effect.
- **Relievers:** the day after 26+ pitches, a reliever's odds of pitching fall by 94%; after 1-15 pitches, by 67% (fitted on 2023-2024).

## Against sportsbooks

Closing odds are the toughest rival: books see injuries, weather and everyone else's models. 1,614 games of 2026:

| | Log loss | Brier | Winners picked |
|---|---|---|---|
| **sportsbooks** | **0.6794** | **0.2433** | 56.5% |
| sim + Elo | 0.6807 | 0.2439 | 54.4% |
| sim | 0.6814 | 0.2443 | 54.5% |
| Elo | 0.6846 | 0.2458 | 55.3% |
| home win rate | 0.6915 | 0.2492 | 52.9% |

The books' lead in log loss x1000: +1.3 (-2.0 to +5.0) over sim + Elo, +2.0 (-2.4 to +6.3) over the sim, +5.2 (+0.3 to +10.0) over Elo. The books are ahead, but one season can't prove by how much. When sim + Elo and the books differ by 2 points or more, results usually land closer to the books. **This is not evidence that the sim can win bets**: that would need beating the books by more than their margin.

**About the data.** 249 games are listed twice with different prices. In 91% of them a neighbouring game of the same series is missing from the file (3% for other games), so one price was probably attached to the wrong game. Both copies are left out. Averaging them instead gives nearly the same answer (+1.7, -1.4 to +5.1).

To rerun it:
1. Open https://data.mendeley.com/datasets/5mygfmbjsj/1 and download `mlb_2026_closing_prices_vs_results.csv` (by hand: the site asks visitors to prove they are human).
2. Put it in `data/odds/`.
3. `python -m sportsim.mlb.odds`, then `python -m sportsim.mlb.backtest market`. Run the first one again after any `db build`.

## What each feature adds (2023-2024, log loss x1000)

Measured before pitch quality, fielding, running and tired bullpens were added.

| Added | Gain |
|---|---|
| batters | +6.4 (+3.6 to +9.4) |
| starting pitchers | +3.0 (+0.3 to +5.8) |
| handedness | -0.5 (-2.0 to +1.0) |
| park | +0.9 (-0.7 to +2.5) |
| bullpen | +1.4 (-0.2 to +3.1) |
| in-season stats | +0.8 (-1.5 to +3.0) |

Only batters and starters are clearly proven at game level. The rest are too small to separate from luck in two seasons. Handedness does clearly help when predicting batters' results against lefties and righties.

## Not tested
- **Betting lines before 2026.** The free file covers one season.
- **Total runs.** The average is slightly high (9.21 simulated, 8.93 real), but the sim barely tells high-scoring games from low-scoring ones (correlation 0.13). Don't rely on it for totals.
