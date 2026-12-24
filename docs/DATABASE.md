# Database

SQLite: free, a single file (`data/sportsim.db`), built into Python. No server to install.

## Build it

```bash
python -m sportsim.mlb.scrapers.bref     # 1. scrape → data/mlb/2026/*.csv
python -m sportsim.mlb.db build          # 2. load every season found → data/sportsim.db (also builds ratings)
python -m sportsim.mlb.db tables         # 3. check row counts
```

Re-running `build` replaces that season's rows. It never duplicates them. Scrape another year (`--season 2025`) and build again, and both seasons sit side by side.

## How the tables connect

```mermaid
erDiagram
    teams ||--o{ batting : "team_id = team"
    teams ||--o{ pitching : "team_id = team"
    teams ||--|| team_batting : team_id
    teams ||--|| team_pitching : team_id
    players ||--o{ batting : player_id
    players ||--o{ pitching : player_id
    players ||--|| batting_totals : player_id
    players ||--|| pitching_totals : player_id
    batting_totals ||--|| batting_ratings : player_id
    pitching_totals ||--|| pitching_ratings : player_id

    teams { int season  text team_id  text team_name }
    players { int season  text player_id  text name  text bats  text throws  text teams }
    batting { int season  text team  text player_id  int pa  int hr  real ba }
    batting_totals { int season  text player_id  text teams  int pa  int hr  real ba  real ops }
    pitching { int season  text team  text player_id  real ip  int so  real era }
    pitching_totals { int season  text player_id  text teams  real ip  int so  real era  real whip }
    batting_ratings { int season  text player_id  int pa  real p_so  real p_hr  real p_out }
    pitching_ratings { int season  text player_id  int bf  real p_so  real p_hr  real p_out }
```

Every table has `season`. Always join on **`season` + `player_id`** (or `season` + `team`).

## Ratings: `league_rates`, `batting_ratings`, `pitching_ratings`

Built from the season totals by `sportsim.mlb.ratings` (automatically at the end of `db build`, or on its own with `python -m sportsim.mlb.ratings build`). They hold the chance of each way a plate appearance can end, which is what the sim engine rolls against:

| Column | Outcome |
|---|---|
| `p_so` | strikeout |
| `p_bb` | walk (includes intentional) |
| `p_hbp` | hit by pitch |
| `p_1b` / `p_2b` / `p_3b` / `p_hr` | single / double / triple / home run |
| `p_out` | ball in play that isn't a hit (includes sacrifices and reaching on error) |

Each row adds up to 1. `league_rates` has one row per season (the league average); the rating tables have one row per player per season, with `pa` (batters) or `bf` (batters faced, pitchers).

**Small samples are regressed toward league average.** Each outcome mixes in a fixed number of league-average PA: `rate = (count + k × league) / (PA + k)`. k is small for skills that show up fast (strikeouts, 60 PA) and large for noisy ones (doubles and triples, 1,610 PA), so a 650-PA regular keeps most of his own numbers and a 5-PA call-up is rated close to average. The k values (`BATTER_K`, `PITCHER_K` in `ratings.py`) are approximate stabilization points from published reliability research and can be tuned.

**Pitchers:** the scraped pitching table has hits and HR allowed but not doubles or triples, so a pitcher's non-HR hits are rated together and split into 1B / 2B / 3B using that season's league mix.

## MLB Stats API tables (used by the sim)

Players are keyed by `mlb_id`, teams by `team_id`. These are different ids from Baseball-Reference's `player_id`.

| Table | One row per |
|---|---|
| `player_stats` | player, season, `grp` (hitting / pitching) and `as_of` (`final`, or a start-of-month snapshot of the season so far) |
| `platoon` | batter, season and `vs` (L / R pitchers) |
| `pitch_quality` | pitcher and season: velocity, whiffs, ground balls... (from Baseball Savant) |
| `form` | player, season, `grp` and `as_of`: expected results, exit velocity, whiffs, pitch speed so far (from Baseball Savant) |
| `odds` | game: sportsbooks' closing home win chance. Only after running `sportsim.mlb.odds` |
| `people` | player and season: bats, throws, birth date, position |
| `games` | game: score, starting pitchers, lineups in batting order |
| `actives` | player on a team's active roster at `as_of` |
| `moves` | player joining (`in`), leaving (`out`) or being traded to (`trade`) `team_id` on `date`, seasons since 2021 |
| `forty_man` | player on a team's 40-man roster at `as_of`: position and status (A active, D7-D60 injured list, RM in the minors) |
| `fielding` | player and season: runs saved (glove, framing, catching) and outs at each position (from Baseball Savant) |
| `running` | player and season: base-running runs (from Baseball Savant) |
| `workloads` | pitcher and day: pitches and batters faced, seasons since 2021 |
| `positions` | game and player: position started at, seasons since 2021 |
| `weather` | game: first-pitch temperature, wind and sky |
| `team_games` | team and game: batting line |

Always filter `player_stats` on `as_of`, or players are counted several times.

## Park factors: `park_splits`, `park_sides`, `park_factors`

Built by `sportsim.mlb.parks` during `db build`, if you've run `python -m sportsim.mlb.scrapers.mlbstats`. Without it, ratings still build and have `park_adjusted = 0`.

`park_factors` has one row per team per season: `pf_so`, `pf_bb`, `pf_hbp`, `pf_1b`, `pf_2b`, `pf_3b`, `pf_hr`, plus `pf_runs` for information. 1.00 is average; `pf_hr = 1.15` means 15% more home runs per PA. `years` is how many seasons went in.

- **Full, not halved:** factors describe a game in that park.
- **Pooling:** up to 3 seasons, only at the same venue with the same fences. When a team moves its walls, add its `venue_id` to `REMODELED` in `parks.py`.
- **Shrinkage:** each outcome is pulled toward 1.00 by how noisy it is, measured from the spread between parks.
- **Ratings are park-neutral:** half of a player's season is in his home park, so `(1 + pf) / 2` is divided out. The sim should call `parks.apply_park(rates, factors)` for the park being played in.
- **Checked against** MLB's published 2024-26 Statcast factors (26 parks with 3 seasons): correlation 0.93 runs, 0.94 HR, 0.94 2B, 0.97 3B, 0.90 1B, 0.87 SO, 0.66 BB.
- **By batter side:** `pf_hr_l` and `pf_hr_r` (same for the other outcomes) are the factors for batters standing on the left and on the right, from `park_sides`. Only the gap between the two sides comes from the split, shrunk by its own noise, so the overall factor doesn't move and a park with no clear gap has two (nearly) equal numbers. Hit batters aren't split. For 2024 the home run gap has a standard deviation of only 3% between parks, triples 13%. The gaps correlate 0.69-0.89 with MLB's published ones for 2022-24; singles come out with no gap at all.
- **Who gets which:** hitters' stats are corrected for the side they bat from, pitchers' for the mix they face. In a game, switch hitters bat opposite the pitcher. The Baseball-Reference ratings (`ratings.py`) still use the overall factor.
- **Limits:** roof status only counts through its effect on temperature and wind (`weather.py`).

## `batting` vs `batting_totals`

A player traded mid-season has one row **per team** in `batting`, and one combined row in `batting_totals`:

**Before: `batting`** (per team)

| team | name | ab | h | hr | ba |
|---|---|---|---|---|---|
| NYY | Traded Guy | 200 | 50 | 5 | .250 |
| BOS | Traded Guy | 250 | 75 | 10 | .300 |

**After: `batting_totals`** (per season)

| teams | name | ab | h | hr | ba |
|---|---|---|---|---|---|
| NYY/BOS | Traded Guy | 450 | 125 | 15 | **.278** |

Counting stats are added; rate stats (BA, OBP, SLG, OPS, ERA, WHIP, K/9…) are **recomputed** from the totals, not averaged (averaging .250 and .300 would wrongly give .275).

Pitcher innings are handled as outs, so `60.1 + 30.2 = 91.0`, not `90.3`.

| Use… | When you want… |
|---|---|
| `batting` / `pitching` | what a player did **for a specific team** (team-level sims, rosters) |
| `batting_totals` / `pitching_totals` | a player's **whole season** (player ratings) |

## Handedness

Baseball-Reference marks names: `Name*` = left, `Name#` = switch, no mark = right. The loader strips the mark and stores it:

| Raw name | Table | → name | → column |
|---|---|---|---|
| `Juan Soto*` | batting | `Juan Soto` | `bats = L` |
| `Name#` | batting | `Name` | `bats = S` |
| `Chris Sale*` | pitching | `Chris Sale` | `throws = L` |

## Column names

Headers are cleaned so they're easy to type in SQL:

| Baseball-Reference | Column |
|---|---|
| `Player` | `name` |
| `2B`, `3B` | `doubles`, `triples` |
| `OPS+`, `ERA+` | `ops_plus`, `era_plus` |
| `W-L%` | `win_pct` |
| `SO/W`, `SO/BB` | `so_per_bb` |
| `HR`, `SO9`, `WHIP` | `hr`, `so9`, `whip` |

## Example queries

```bash
# Top 10 HR hitters
python -m sportsim.mlb.db query "SELECT name, teams, hr, ops FROM batting_totals WHERE season=2026 ORDER BY hr DESC LIMIT 10"

# Qualified starters by ERA (162+ IP)
python -m sportsim.mlb.db query "SELECT name, teams, ip, era, whip, so9 FROM pitching_totals WHERE season=2026 AND ip >= 162 ORDER BY era LIMIT 10"

# A team's lineup
python -m sportsim.mlb.db query "SELECT name, pos, pa, ba, obp, slg FROM batting WHERE season=2026 AND team='NYY' ORDER BY pa DESC"

# Left-handed relievers
python -m sportsim.mlb.db query "SELECT p.name, p.teams, t.g, t.so9, t.era FROM players p JOIN pitching_totals t USING (season, player_id) WHERE p.throws='L' AND t.gs = 0 AND t.g >= 30"

# Highest home-run rating (regressed, so part-timers don't top the list on luck)
python -m sportsim.mlb.db query "SELECT name, teams, pa, round(p_hr, 3) AS p_hr, round(p_so, 3) AS p_so FROM batting_ratings WHERE season=2026 ORDER BY p_hr DESC LIMIT 10"
```

From Python (e.g. in the sim code):

```python
from sportsim.mlb import db

hitters = db.query("SELECT * FROM batting_totals WHERE season = ? AND pa >= ?", (2026, 100))
```

Any SQLite viewer (e.g. **DB Browser for SQLite**, free) can also open `data/sportsim.db` to browse the tables.
