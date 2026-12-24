# Is the sim any good?

The sim is judged on its **probabilities**, not on how many winners it picks. Single baseball games are close to coin flips, so a model can pick 55% of winners and still be badly wrong about how sure it is.

```bash
python -m sportsim.mlb.scrapers.mlbstats --years 9    # once: 2018-2026, ~30 minutes
python -m sportsim.mlb.db build
python -m sportsim.mlb.crossval                       # 2021-2024, fairly; for choosing between ideas
python -m sportsim.mlb.backtest games                 # 2025-2026, the final check, ~1 minute
python -m sportsim.mlb.backtest market                # against sportsbooks; needs odds, see below
python -m sportsim.mlb.backtest features --seasons 2023 2024    # what each feature adds
python -m sportsim.mlb.backtest projections           # player projections alone
python -m sportsim.mlb.season_crossval                # projected standings on 2021-2024, fairly, ~5 minutes
python -m sportsim.mlb.season --check 2025 2026       # projected standings, the final check
```

## Ground rules
- **No peeking.** A game is predicted from past seasons plus the latest start-of-month snapshot. Park factors, handedness and home-field effects come from earlier seasons.
- **Lineups and starters are the real ones.** They are announced a few hours before a game, so results describe predictions made at that point, not days ahead.
- **Tune on old seasons, test on new ones.** Projection constants were fitted on 2021-2024, and the Elo blend on 2023-2024. 2025 and 2026 have been scored seven times: for the first version, and after adding pitch quality, then fielding, running and tired bullpens, then weather, then form, then minor-league stats (left out, see below), then less extreme pitchers. Playing time was scored on them twice too, for standings only. If you change the model, use `crossval` (below) first. Every time you tune against 2025-2026, they become less of a test.

## Results on 2021-2024 (9,718 games): choose between ideas here

Two seasons are too few to settle small gains, and 2025-2026 is wearing out as a test. The model's constants were fitted on 2021-2024, so `crossval.py` refits all of them four times, each time without the season being scored.

| | Log loss | Brier | Winners picked |
|---|---|---|---|
| **sim + Elo** | **0.6741** | **0.2406** | 58.5% |
| sim | 0.6753 | 0.2412 | 57.9% |
| Elo | 0.6778 | 0.2424 | 57.2% |
| home win rate | 0.6916 | 0.2492 | 52.9% |

| Gain in log loss x1000 | |
|---|---|
| sim over home win rate | +16.3 (+13.1 to +19.6) |
| sim over Elo | +2.5 (-0.1 to +5.1) |
| **sim + Elo over Elo** | **+3.7 (+2.1 to +5.4)** |

**Sim + Elo beats Elo beyond what luck explains.** Calibration slope: 1.02 for the sim, 0.99 for sim + Elo. Scores are better than on 2025-2026 for Elo too, so those seasons were simply harder to predict.

| Season | sim + Elo | sim | Elo | Runs per game, sim / real |
|---|---|---|---|---|
| 2021 | 0.6715 | 0.6756 | 0.6743 | 8.67 / 9.06 |
| 2022 | 0.6681 | 0.6690 | 0.6743 | 8.84 / 8.57 |
| 2023 | 0.6791 | 0.6793 | 0.6813 | 9.42 / 9.23 |
| 2024 | 0.6778 | 0.6774 | 0.6814 | 9.17 / 8.79 |

What each feature adds to all the others (gain in log loss x1000 when it is there, against leaving it out):

| Feature | Sim | Sim + Elo |
|---|---|---|
| **batters** | +5.5 (+3.5 to +7.4) | +1.8 (+0.7 to +3.0) |
| **starting pitchers** | +5.3 (+3.2 to +7.4) | +2.9 (+1.6 to +4.2) |
| **in-season stats** | +1.6 (+0.1 to +3.0) | +0.7 (-0.2 to +1.6) |
| **bullpen** | +1.1 (+0.3 to +1.9) | +0.4 (-0.1 to +0.8) |
| **base-running** | +0.7 (+0.3 to +1.2) | +0.4 (+0.1 to +0.7) |
| form | +0.5 (-0.4 to +1.4) | +0.4 (-0.2 to +0.9) |
| fielding | +0.4 (-0.3 to +1.1) | +0.1 (-0.3 to +0.6) |
| tired bullpens | +0.1 (-0.4 to +0.6) | +0.1 (-0.2 to +0.4) |
| park | +0.1 (-0.4 to +0.7) | +0.1 (-0.3 to +0.4) |
| handedness | 0.0 (-0.5 to +0.5) | 0.0 (-0.3 to +0.3) |
| real positions | 0.0 (-0.5 to +0.5) | 0.0 (-0.3 to +0.3) |
| weather | -0.1 (-0.6 to +0.4) | -0.1 (-0.4 to +0.2) |

The five in bold are clear of luck for the sim. Pitch quality together with pulling pitchers toward average adds nothing measurable either: -0.1 (-1.1 to +0.9). Several of the others matter for other questions, such as total runs (weather) or single players.

**Is the model leaning on seasons it has seen?** Barely. Scoring 2021-2024 with the usual constants looks only 0.4 (-0.1 to +0.9) better than the fair way, and the refitted constants hardly change from one season to the next.

**Daily rosters** (added after the table). Bullpens now come from that day's active roster: the monthly one plus every injury, call-up and trade since (`rosters.py`).

| 2021-2024 | Monthly | Daily |
|---|---|---|
| relief appearances made by someone on the list | 83% | **99%** |
| pitchers right a month later | 75% | **99.6%** |
| gain in log loss x1000, sim | | -0.3 (-0.7 to +0.2) |
| gain in log loss x1000, sim + Elo | | -0.1 (-0.4 to +0.2) |

A much truer bullpen, but no better win odds, not even in the last ten days of a month. Swapping one or two relievers moves a game's odds by less than 1 point on average. Kept because it is right and live predictions need it. 4,000 simulations per game; 2025-2026 were not scored.

**Park factors by batter side** (added after the table). Each park now has one set of factors for left-handed batters and one for right-handed batters (`parks.py`).

| 2021-2024 | Overall factor | By side |
|---|---|---|
| log loss, sim | 0.6753 | 0.6750 |
| log loss, sim + Elo | 0.6741 | 0.6740 |
| Brier, sim | 0.2412 | 0.2411 |
| Brier, sim + Elo | 0.2406 | 0.2406 |
| winners picked, sim | 58.1% | 58.0% |
| winners picked, sim + Elo | 58.5% | 58.2% |
| correlation with real total runs | 0.166 | 0.165 |
| gain in log loss x1000, sim | | +0.2 (-0.1 to +0.6) |
| gain in log loss x1000, sim + Elo | | +0.1 (-0.1 to +0.3) |

**No measurable gain.** The factors themselves barely predict better either: against the next season's home results of lefties and righties, the split factors were closer than the overall ones in 2021 and very slightly worse in 2022, 2023 and 2024. Real gaps between the sides are small once luck is taken out, and three seasons are too few to pin them down. Kept because it does no harm and matters more for single hitters than for games. 4,000 simulations per game; 2025-2026 were not scored. Leaving out `park_sides` with `--drop` only switches off the part used in games, not the correction of hitters' past stats.

**Rules of the time.** Doubleheaders in 2021 were 7 innings and are played that way. National League pitchers still batted in 2021, and now bat like pitchers. Neither changes the scores measurably. How runners advance still comes from 2024.

**Limits.** The ideas themselves (which features, what kind of formula) were chosen after looking at 2023-2026, so only the constants are free of peeking. Projected standings have [their own test](#a-fair-test-on-2021-2024); sportsbooks are not covered.

To try an idea:

```bash
python -m sportsim.mlb.crossval --save before     # before changing anything
python -m sportsim.mlb.crossval --against before  # after
```

`--drop` rebuilds the feature table (about 20 minutes).

## Results on 2025-2026 (4,859 games): the final check

| | Log loss | Brier | Winners picked |
|---|---|---|---|
| **sim + Elo** | **0.6792** | **0.2432** | 55.9% |
| Elo (team results only) | 0.6817 | 0.2444 | 56.3% |
| sim | 0.6812 | 0.2442 | 55.4% |
| always the usual home win rate | 0.6908 | 0.2488 | 53.6% |
| coin flip | 0.6931 | 0.2500 | 46.4% |

Lower is better for log loss and Brier. These use 2,000 simulations per game. With the default 1,000, the sim's log loss moves by about 0.0005 from run to run, so don't read anything into smaller changes.

Improvement in log loss x1000, with 95% range:

| | Gain |
|---|---|
| sim over home win rate | +9.6 (+5.3 to +14.3) |
| sim over Elo | +0.5 (-2.8 to +3.8): a tie |
| sim + Elo over Elo | +2.5 (+0.5 to +4.5) |

**Calibration** slope: 0.89 for the sim, 0.97 for sim + Elo (1 is perfect, below 1 is overconfident). They were 0.81 and 0.93 before pitchers were pulled toward average, so the sim's favourites are still a little too strong. Use sim + Elo for probabilities.

## Pitcher projections

Error predicting a pitcher's wOBA allowed, in points, for pitchers with 200+ batters faced:

| | 2025 | 2026 |
|---|---|---|
| assume everyone is average | 34.0 | 33.2 |
| results only (before) | 32.6 | 33.0 |
| results + pitch quality | 31.3 | 30.4 |
| **and pulled toward average (now)** | **31.0** | **30.1** |
| best possible (pure luck remains) | 25.3 | 24.8 |

Pitch quality is velocity, whiffs, chases, ground balls and contact quality over the past three seasons, from Baseball Savant, plus the share of games started. Weights were fitted on 2021-2024 (`pitch_weights.csv`).

**At game level the gain is too small to see**: 0.0 (-2.1 to +2.0) for the sim and +0.2 (-1.0 to +1.4) for sim + Elo, in log loss x1000 on 2025-2026.

## Overconfidence

On 2023-24, real games showed only 73% of the starting-pitcher effect the sim gave, against 94% for lineups. Pitcher projections were too far apart: real differences were about 80% of projected ones. Now each pitcher's rates are pulled a little toward the league's (`SPREAD` in `projections.py`, 5-19% for most outcomes, fitted on 2021-2024). Hitters didn't need it.

| Calibration slope (1 is perfect) | Before | After |
|---|---|---|
| sim, 2023-24 | 0.90 | 0.97 |
| **sim, 2025-26 (unseen)** | **0.81** | **0.89** |
| sim + Elo, 2023-24 | 0.96 | 0.99 |
| **sim + Elo, 2025-26 (unseen)** | **0.93** | **0.97** |

Honest odds, not sharper ones: the gain in log loss x1000 on 2025-26 is +0.5 (-0.3 to +1.3) for the sim and +0.1 (-0.4 to +0.5) for sim + Elo. Projected standings don't change measurably.

## Tried and left out: minor-league stats

Triple-A, Double-A and High-A results made hitter projections clearly better on 2025-26 (error 37.2 to 36.0 and 37.3 to 35.8 points), but not pitchers', win odds or standings. Retested on 2021-2024 with `crossval`, refitting everything without the season being scored (9,718 games, 4,000 simulations each):

| | Without | With |
|---|---|---|
| hitters' error, points | 37.9 | **37.1** |
| pitchers' error, points | 41.1 | 41.1 |
| gain in log loss x1000, sim | | 0.0 (-0.9 to +0.9) |
| gain in log loss x1000, sim + Elo | | -0.1 (-0.7 to +0.4) |

For hitters only, the gain for sim + Elo is -0.1 (-0.5 to +0.3). Even in the quarter of games it changes most there is none. **Settled: if minor-league stats help win odds at all, it is by too little to matter.** They could still be useful for rating single hitters.

The first write-up is on the `minor-leagues` branch; `retest-minor-leagues` has the code brought up to date.

## Form: this season so far

From May 1 on, projections also use this season's contact: expected results (xwOBA) against actual ones, exit velocity and whiffs, plus pitch speed against past seasons for pitchers. Weights were fitted on 2021-2024 (`form_weights.csv`). Error predicting wOBA over the rest of the season, in points, for players with 50+ plate appearances left:

| | 2021 | 2022 | 2023 | 2024 | **2025, unseen** | **2026, unseen** |
|---|---|---|---|---|---|---|
| hitters without form | 42.65 | 41.47 | 41.80 | 42.94 | 40.39 | 43.38 |
| hitters with form | 42.08 | 41.12 | 41.58 | 41.76 | **39.96** | 43.67 |
| pitchers without form | 45.71 | 43.41 | 43.44 | 44.83 | 44.79 | 43.34 |
| pitchers with form | 45.07 | 42.83 | 43.37 | 44.53 | **44.41** | **42.49** |

For 2021-2024, each season was predicted with weights fitted on the other three. Form helped in 11 of 12 cases; hitters in 2026 got slightly worse.

| Gain in log loss x1000 | Sim | Sim + Elo |
|---|---|---|
| 2023-24 | +0.8 (-0.6 to +2.2) | +0.7 (-0.1 to +1.5) |
| **2025-26, unseen** | **+0.2 (-1.0 to +1.3)** | **+0.2 (-0.5 to +0.9)** |

**No measurable gain in win odds.** Projected standings: the typical error in final wins went from 6.41 to 6.37 (June 1) and 4.13 to 4.06 (August 1) on 2023-24, and from 6.35 to 6.43 and 3.39 to 3.32 on 2025-26. Also too small to tell from luck.

**Tried and dropped:** the same kind of numbers from *past* seasons for hitters (exit velocity, barrels, whiffs, chases, sprint speed...). Fitted on 2021-2024 they made next-season projections slightly worse (31.9 to 32.2 points at best). A hitter's own results already cover it.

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
- **Positions are inferred** from the lineup and where players fielded before. Against 60 box scores from 2024, the catcher was right 97% of the time but the DH only 53%. That turns out not to matter: over 2023-24, real positions predicted the hits a defense allowed no better than inferred ones. Past games now use the real positions anyway.
- **Relievers:** the day after 26+ pitches, a reliever's odds of pitching fall by 94%; after 1-15 pitches, by 67% (fitted on 2023-2024).

## Weather and total runs

Fitted on 2018-2022, comparing games at the same park in the same season: 10 degrees F warmer means 8% more home runs, 2% more singles and doubles and 4% fewer walks. 10 mph of wind blowing out means 7% more home runs. A league-wide correction (`LEVEL` in `setup.py`, fitted on 2023-24) also takes out projections that were 1-2% too kind to hitters.

| 2025-26, unseen | Before | After |
|---|---|---|
| average total runs (real: 8.93) | 9.21 | 9.06 |
| correlation with real totals | 0.130 | 0.155 |
| gain in squared error | | +0.22 (+0.11 to +0.33) |
| gain in log loss x1000, sim | | -0.5 (-1.2 to +0.2) |
| gain in log loss x1000, sim + Elo | | -0.3 (-0.7 to +0.2) |

**Better at totals, no better at picking winners** (both teams play in the same weather). Win odds came out very slightly worse here and on 2023-24, within what luck allows. The weather on file was measured at first pitch, so real predictions from a forecast would do a little worse.

## Projected standings

Typical error (RMSE) in a team's final wins, and how the ranges held up:

| 2025-26, unseen | sim + Elo | Elo alone | record so far | real wins inside the 80% range |
|---|---|---|---|---|
| April 1 | **8.3** | 8.4 | 10.7 | 83% |
| June 1 | 6.2 | **6.2** | 6.6 | 82% |
| August 1 | **3.4** | 3.4 | 3.8 | 92% |

Clearly better than going by the record so far, about equal to Elo. "Record so far" is each team's pace pulled toward .500. The uncertainty in team strength was set on 2023-24, where sim + Elo was ahead of Elo on all three dates (9.7 vs 10.3, 6.2 vs 6.5, 4.1 vs 4.2). That is 60 team-seasons per date, so small gaps mean little. Title odds are untested: there are too few champions to check them against.

### Playing time and depth

The season sim used to play each team's nine most-used hitters and five main starters all year. Now `playing_time.py` predicts everyone's share of the remaining starts from recent use, past seasons, injured-list status and quality, and draws lineups and starters from that. Typical error in final wins:

| | 2023-24, fixed regulars | 2023-24, playing time | perfect knowledge | 2025-26, fixed regulars | **2025-26, playing time (unseen)** |
|---|---|---|---|---|---|
| April 1 | 9.87 | 9.68 | 9.19 | 8.38 | **8.28** |
| June 1 | 6.33 | 6.21 | 6.06 | 6.42 | **6.25** |
| August 1 | 4.08 | 4.12 | 3.93 | 3.32 | 3.35 |

2023 and 2024 were each predicted with weights fitted on the other. "Perfect knowledge" plays the real future lineups and starters, so it is the most this idea could give.

**Better early, no different late, and not proven:** the 95% ranges for the 2025-26 gains all include zero (-0.4 to +0.5, 0.0 to +0.4, -0.2 to +0.1 wins). The pieces underneath are clearer. Hitters' playing time given to the wrong players fell from 30-39% to 20-25% on 2025-26, but starters' only from 32-42% to 33-39%. On 2023-24 the sim without Elo went from 10.6 to 9.6 on April 1.

### A fair test on 2021-2024

`season_crossval.py` does for standings what `crossval.py` does for games: every constant, playing-time weights included, is refitted without the season being scored. Typical error in final wins, all 30 teams:

| From | 2021 | 2022 | 2023 | 2024 | All four | real wins inside the 80% range |
|---|---|---|---|---|---|---|
| April 1 | 11.8 | 9.9 | 10.8 | 8.5 | **10.3** | 73% |
| May 1 | 11.3 | 9.3 | 7.5 | 6.1 | **8.8** | 77% |
| June 1 | 8.8 | 8.0 | 6.7 | 5.9 | **7.4** | 75% |
| July 1 | 7.9 | 6.5 | 6.0 | 5.5 | **6.5** | 71% |
| August 1 | 5.8 | 3.9 | 4.6 | 3.6 | **4.5** | 77% |
| September 1 | 3.5 | 2.4 | 3.1 | 2.3 | **2.9** | 78% |

Seasons differ far more from each other than any idea so far has changed the result, so compare models on the same seasons, never one period with another. To try an idea, use `--save before` and `--against before`.

### Starting pitchers' workloads

Predicted starts used to leak to relievers. Now `playing_time.py` also looks at what share of a pitcher's games were starts, whether he started in the last two turns, and how long ago his last start was. Its weights are fitted on 2021-2024 instead of 2023-24. Share of starts given to the wrong pitcher:

| | Before | After | Points better |
|---|---|---|---|
| 2021-2024, each season by weights from the others | 34.4% | **30.9%** | +3.5 (+3.0 to +4.0) |
| **2025-26, unseen** | 33.9% | **30.2%** | +3.7 (+3.1 to +4.3) |

The gain is largest on April 1: 37.7% to 31.1% on 2025-26. **Projected wins hardly notice:**

| Wins closer, average of six dates | |
|---|---|
| 2021-2024 | +0.02 (-0.01 to +0.05) |
| 2025-26, unseen | +0.01 (-0.02 to +0.04) |
| knowing every future start (2021-2024): the most this could give | +0.09 (+0.03 to +0.14) |

Kept because the starters are clearly more realistic, on seasons it has never seen too. But better starter predictions can't make win totals much better: even perfect ones gain only 0.24 wins on April 1 and less later. Days on the injured list, age, pitches per start and innings compared with past seasons added little or nothing.

### Tried and left out: a separate mix for season totals

The season sim weighs sim and Elo as single games do: 0.6 each, on every date. Would other weights, changing with the time of year, do better? Wins closer to the real total, averaged over the six dates, with 95% range:

| Mix | Fitted on the other seasons | Fitted on the seasons scored (cheating) |
|---|---|---|
| one mix all year | -0.15 (-0.26 to -0.05) | +0.01 (-0.05 to +0.07) |
| equal parts, by time of year | -0.03 (-0.09 to +0.03) | +0.01 (-0.04 to +0.07) |
| any mix, by time of year | -0.15 (-0.26 to -0.03) | +0.04 (-0.03 to +0.10) |

**No gain, and none to be had.** The second column is the most each idea could give, and it is 0.04 wins. Fitted fairly, the extra freedom only picks up noise. Today's 0.6 was chosen on 2023-24, which gives it a small head start there, but the refits don't win on 2021-22 either.

**The spread stays too** (`STRENGTH_SD`, 0.16). 2021-2024 alone would pick 0.20, which puts 80% of real totals inside the 80% range instead of 75%. But chosen fairly it doesn't predict the season left out any better, and on 2025-26 the ranges at 0.16 were already wide enough (82-92%). Making it depend on the time of year didn't help either.

2025-2026 were not scored for this: nothing changed, so there was nothing to check.

## Against sportsbooks

Closing odds are the toughest rival: books see injuries, weather and everyone else's models. 1,614 games of 2026:

| | Log loss | Brier | Winners picked |
|---|---|---|---|
| **sportsbooks** | **0.6794** | **0.2433** | 56.5% |
| sim + Elo | 0.6804 | 0.2438 | 56.1% |
| sim | 0.6805 | 0.2438 | 55.3% |
| Elo | 0.6846 | 0.2458 | 55.3% |
| home win rate | 0.6915 | 0.2492 | 52.9% |

The books' lead in log loss x1000: +1.0 (-2.5 to +4.4) over sim + Elo, +1.0 (-3.4 to +5.3) over the sim, +5.2 (+0.3 to +10.0) over Elo. The books are narrowly ahead of the sim, but one season can't prove it. When sim + Elo and the books differ by 2 points or more, neither is reliably closer to the results. **This is not evidence that the sim can win bets**: that would need beating the books by more than their margin.

**About the data.** 249 games are listed twice with different prices. In 91% of them a neighbouring game of the same series is missing from the file (3% for other games), so one price was probably attached to the wrong game. Both copies are left out. Averaging them instead gives nearly the same answer (+1.7, -1.4 to +5.1, before form was added).

To rerun it:
1. Open https://data.mendeley.com/datasets/5mygfmbjsj/1 and download `mlb_2026_closing_prices_vs_results.csv` (by hand: the site asks visitors to prove they are human).
2. Put it in `data/odds/`.
3. `python -m sportsim.mlb.odds`, then `python -m sportsim.mlb.backtest market`. Run the first one again after any `db build`.

## What each feature adds, first version (2023-2024, log loss x1000)

The table for 2021-2024 above replaces this one. Measured before pitch quality, fielding, running, tired bullpens, weather and form were added.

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
- **Total runs.** Not compared with sportsbooks' totals: the odds file has none. The sim still tells high-scoring games from low-scoring ones only weakly (correlation 0.16).
