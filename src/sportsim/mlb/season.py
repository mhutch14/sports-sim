"""
Season simulation: play out the rest of the schedule many times → projected standings.

    python -m sportsim.mlb.season                          # latest season loaded, from where it stands
    python -m sportsim.mlb.season --date 2026-07-01        # as things stood that morning
    python -m sportsim.mlb.season --check 2025 2026        # projections against what happened

 1. Strength. Every team plays every other, home and away, in the game engine. Lineups and
    starters are drawn for each game by how much each player should still play
    (playing_time.py), so injuries, returns and backups count. That gives one number per team,
    averaged with Elo the same way as for single games (backtest.blend).
 2. Schedule. Games already played count as they ended; each remaining one is a weighted
    coin flip. In every simulated season each team's true strength is also moved at random
    (STRENGTH_SD), for injuries, trades and plain misjudgement. Without that the ranges
    would be too narrow.
 3. October. Three division winners and three wild cards per league, then the real bracket.

Ties in the standings are broken at random; MLB uses head-to-head records.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import backtest, db, playing_time
from sportsim.mlb.sim import engine, setup

DIVISIONS = {                        # MLB team ids
    "AL East": (110, 111, 147, 139, 141), "AL Central": (145, 114, 116, 118, 142), "AL West": (117, 108, 133, 136, 140),
    "NL East": (144, 146, 121, 143, 120), "NL Central": (112, 113, 158, 134, 138), "NL West": (109, 115, 119, 135, 137)}
TEAMS = [t for d in DIVISIONS.values() for t in d]           # 0-4 = AL East, ... 15-29 = NL
INDEX = {t: n for n, t in enumerate(TEAMS)}

STRENGTH_SD = 0.16                   # log-odds; best fit to 2023-2024 win totals
FEATURES = tuple(f for f in setup.FEATURES if f not in ("tired_bullpen", "weather", "real_positions"))   # unknown weeks ahead
ROUNDS = 3                           # draws of lineups and starters per pair of teams and park


# ---- 1. strength ------------------------------------------------------------- #
def matchups(s: setup.Season, date: str, seed: int = 0) -> pd.DataFrame:
    """Every team against every other, home and away, ROUNDS times, with lineups and starters drawn by playing time."""
    rng = np.random.default_rng(seed)
    n = 58 * ROUNDS                                            # games per team
    shares = {g: playing_time.shares(g, s.season, date, lambda group, who: s.rates(group, who, s.as_of(date)), s.db_path)
              for g in playing_time.SPOTS}
    squads = []
    for t in TEAMS:
        bats, arms = shares["hitting"][t], shares["pitching"][t]
        most = dict(zip(bats["mlb_id"], bats["share"]))
        lineups = [sorted(x, key=lambda i: -most.get(i, 0)) for x in playing_time.draw(bats, 9, n, rng)]       # regulars bat first
        squads.append(iter(list(zip(lineups, playing_time.draw(arms, 1, n, rng)[:, 0]))))
    venue = db.query("SELECT team_id, venue_id FROM park_splits WHERE season = ?", (s.season,), db_path=s.db_path
                     ).drop_duplicates("team_id").set_index("team_id")["venue_id"]
    rows = []
    for h, a in [(h, a) for _ in range(ROUNDS) for h in range(30) for a in range(30) if h != a]:
        row = {"date": date, "venue_id": venue[TEAMS[h]], "h": h, "a": a}
        for side, t in (("home", h), ("away", a)):
            lineup, sp = next(squads[t])
            row |= {f"{side}_id": TEAMS[t], f"{side}_lineup": " ".join(map(str, lineup)), f"{side}_sp": sp}
        rows.append(row)
    return pd.DataFrame(rows)


def opinions(season: int, date: str, sims: int = 400, db_path: Path = None) -> tuple:
    """What the sim and Elo each say, in log-odds: (sim's strengths in TEAMS order, its home advantage, Elo's, its home advantage)."""
    s = setup.Season(season, FEATURES, db_path)
    games = matchups(s, date)
    x = s.prepare(games)
    score = np.concatenate([engine.simulate(**{k: v[i:i + 250] for k, v in x.items()}, sims=sims, seed=i) for i in range(0, len(games), 250)])
    p = ((score[..., 1] > score[..., 0]).sum(axis=1) + .5) / (sims + 1)
    # log-odds(home win) = home advantage + home strength - away strength
    A = np.zeros((len(games) + 1, 31))
    n = np.arange(len(games))
    A[n, games["h"]], A[n, games["a"]], A[n, 30] = 1, -1, 1
    A[-1, :30] = 1                                             # strengths average zero
    fit = np.linalg.lstsq(A, np.append(np.log(p / (1 - p)), 0), rcond=None)[0]
    rating = backtest.elo([], before=date, db_path=db_path)[1]
    if season not in db.query("SELECT DISTINCT season FROM games WHERE final = 1 AND date < ?", (date,), db_path=db_path)["season"].values:
        rating = {t: 1500 + backtest.ELO_CARRY * (v - 1500) for t, v in rating.items()}      # new season: pull toward average
    e = np.array([rating.get(t, 1500) for t in TEAMS]) * np.log(10) / 400
    return fit[:30], fit[30], e - e.mean(), backtest.ELO_HOME * np.log(10) / 400


def strength(season: int, date: str, sims: int = 400, db_path: Path = None) -> tuple:
    """(log-odds strength per team in TEAMS order, home advantage), sim and Elo combined."""
    sim, sim_home, elo, elo_home = opinions(season, date, sims, db_path)
    mix = backtest.BLEND_STRETCH / 2                           # weights by time of year did no better: season_crossval.py
    return mix * (sim + elo), mix * (sim_home + elo_home)


# ---- 2. schedule ---------------------------------------------------------------- #
def standings(games: pd.DataFrame) -> np.ndarray:
    """[team, (wins, losses)]"""
    out = np.zeros((30, 2), dtype=int)
    won = (games["home_score"] > games["away_score"]).to_numpy().astype(int)
    h, a = games["home_id"].map(INDEX).to_numpy(int), games["away_id"].map(INDEX).to_numpy(int)
    np.add.at(out, (h, 1 - won), 1)
    np.add.at(out, (a, won), 1)
    return out


def play_out(wins: np.ndarray, left: pd.DataFrame, power: np.ndarray, home: float, sims: int, sd: float, rng) -> tuple:
    """([sim, team] final wins, [sim, team] true strength in that simulated season)."""
    true = power + rng.normal(0, sd, (sims, 30))
    total = np.tile(wins.astype(np.int16), (sims, 1))
    for h, a in zip(left["home_id"].map(INDEX), left["away_id"].map(INDEX)):
        won = rng.random(sims) < 1 / (1 + np.exp(-(home + true[:, h] - true[:, a])))
        total[:, h] += won
        total[:, a] += ~won
    return total, true


# ---- 3. October --------------------------------------------------------------------- #
def seeds(total: np.ndarray, rng) -> tuple:
    """([sim, league, seed 1-6] team index, [sim, team] won its division). Ties broken at random."""
    v = total + rng.random(total.shape) * .5
    winner = np.stack([v[:, i:i + 5].argmax(axis=1) + i for i in range(0, 30, 5)], axis=1)
    division = np.zeros(total.shape, dtype=bool)
    np.put_along_axis(division, winner, True, axis=1)
    order = v + 1000 * division                                # division winners take seeds 1-3
    field = np.stack([np.argsort(-order[:, i:i + 15], axis=1)[:, :6] + i for i in (0, 15)], axis=1)
    return field, division


def series(better, other, true, home: float, at_home: tuple, rng) -> np.ndarray:
    """Winner of a best-of-len(at_home) series. at_home: 1 where the better seed hosts."""
    n = np.arange(len(true))
    edge = true[n, better] - true[n, other]
    p = 1 / (1 + np.exp(-(edge[:, None] + home * (2 * np.array(at_home) - 1))))
    return np.where((rng.random(p.shape) < p).sum(axis=1) > len(at_home) / 2, better, other)


def october(total, true, home: float, rng) -> dict:
    """Share of simulated seasons in which each team gets this far."""
    field, division = seeds(total, rng)
    n = np.arange(len(total))
    pennant = []
    for lg in range(2):
        s = field[:, lg].T
        low = series(s[2], s[5], true, home, (1, 1, 1), rng)
        mid = series(s[3], s[4], true, home, (1, 1, 1), rng)
        x, y = (series(top, w, true, home, (1, 1, 0, 0, 1), rng) for top, w in ((s[0], mid), (s[1], low)))
        rank = np.stack([(s == t).argmax(axis=0) for t in (x, y)])
        hi, lo = np.where(rank[0] < rank[1], x, y), np.where(rank[0] < rank[1], y, x)
        pennant.append(series(hi, lo, true, home, (1, 1, 0, 0, 0, 1, 1), rng))
    a, b = pennant
    a, b = np.where(total[n, a] >= total[n, b], a, b), np.where(total[n, a] >= total[n, b], b, a)
    champion = series(a, b, true, home, (1, 1, 0, 0, 0, 1, 1), rng)

    def share(teams):
        return np.bincount(np.ravel(teams), minlength=30) / len(total)
    return {"division": division.mean(axis=0), "playoffs": share(field), "pennant": share(np.stack(pennant)), "title": share(champion)}


# ---- all together ---------------------------------------------------------------------- #
def load(season: int, date: str, db_path: Path = None) -> tuple:
    """(games finished before the date, games still to play, scores removed)"""
    g = db.query("SELECT game_pk, date, final, home_id, away_id, home_score, away_score FROM games WHERE season = ? ORDER BY date, game_pk",
                 (season,), db_path=db_path)
    done = (g["date"] < date) & (g["final"] == 1)
    return g[done], g.loc[~done, ["game_pk", "date", "home_id", "away_id"]]


def project(season: int, date: str, sims: int = 10000, sd: float = STRENGTH_SD, seed: int = 0, db_path: Path = None, known=None) -> pd.DataFrame:
    """One row per team. `known`: (strength, home advantage) if already worked out."""
    done, left = load(season, date, db_path)
    now = standings(done)
    power, home = known or strength(season, date, db_path=db_path)
    rng = np.random.default_rng(seed)
    total, true = play_out(now[:, 0], left, power, home, sims, sd, rng)
    lo, hi = np.percentile(total, [10, 90], axis=0)
    return pd.DataFrame({"team_id": TEAMS, "division_name": [d for d, t in DIVISIONS.items() for _ in t], "w": now[:, 0], "l": now[:, 1],
                         "strength": power, "wins": total.mean(axis=0), "sd": total.std(axis=0), "low": lo, "high": hi, **october(total, true, home, rng)})


# ---- is it any good? --------------------------------------------------------------------- #
CHECK_DATES = ("04-01", "06-01", "08-01")


def _strength(job):
    return strength(*job)


def check(seasons, sds=(STRENGTH_SD,), dates=CHECK_DATES) -> pd.DataFrame:
    """
    Error in final wins against two rivals: Elo alone, and the record so far pulled toward .500.
    fit = log-likelihood of the real win totals (higher is better); in 80% = how often they
    landed in the 80% range; playoffs = Brier score of the playoff chances.
    """
    jobs = [(s, f"{s}-{d}") for s in seasons for d in dates]
    with ProcessPoolExecutor(min(6, len(jobs))) as pool:
        known = list(pool.map(_strength, jobs))
    rows = []
    for (season, date), k in zip(jobs, known):
        done, left = load(season, date)
        now = standings(done)
        final = standings(db.query("SELECT home_id, away_id, home_score, away_score FROM games WHERE season = ? AND final = 1", (season,)))[:, 0]
        n_left = pd.concat([left["home_id"], left["away_id"]]).map(INDEX).value_counts().reindex(range(30), fill_value=0).to_numpy()
        pace = now[:, 0] + n_left * (now[:, 0] + 35) / (now.sum(axis=1) + 70)
        rating = backtest.elo([], before=date)[1]
        e = np.array([rating[t] for t in TEAMS]) * (backtest.ELO_CARRY if not len(done) else 1) * np.log(10) / 400
        elo = project(season, date, 2000, 0, known=(e - e.mean(), backtest.ELO_HOME * np.log(10) / 400))["wins"].to_numpy()
        rng = np.random.default_rng(1)
        real = np.mean([np.isin(np.arange(30), seeds(final[None], rng)[0]) for _ in range(50)], axis=0)     # ties: shared
        for sd in sds:
            p = project(season, date, 4000, sd, known=k)
            z = (final - p["wins"]) / np.hypot(p["sd"], .3)
            rows.append({"date": date[5:], "strength sd": sd, "ours": ((p["wins"] - final) ** 2).mean(), "elo": ((elo - final) ** 2).mean(),
                         "pace": ((pace - final) ** 2).mean(), "fit": (-z ** 2 / 2 - np.log(np.hypot(p["sd"], .3))).mean(),
                         "in 80%": ((final >= p["low"]) & (final <= p["high"])).mean(), "playoffs": ((p["playoffs"] - real) ** 2).mean()})
    out = pd.DataFrame(rows).groupby(["strength sd", "date"]).mean()
    out[["ours", "elo", "pace"]] **= .5
    return out


def main():
    ap = argparse.ArgumentParser(description="Projected standings")
    ap.add_argument("--season", type=int)
    ap.add_argument("--date", help="YYYY-MM-DD (default: day after the last finished game)")
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--check", type=int, nargs="+", metavar="SEASON", help="compare projections with real results")
    args = ap.parse_args()
    if not db.has_table("games") or not db.has_table("forty_man"):
        sys.exit("No games loaded. Run: python -m sportsim.mlb.scrapers.mlbstats, then python -m sportsim.mlb.db build")
    if args.check:
        print("Typical error in final wins (ours, Elo alone, record so far), and how good the ranges are:\n")
        print(check(args.check).round(3).to_string())
        return
    season = args.season or int((args.date or db.query("SELECT MAX(season) AS s FROM games")["s"][0].astype(str))[:4])
    last = db.query("SELECT MAX(date) AS d FROM games WHERE final = 1 AND season = ?", (season,))["d"][0]
    first = db.query("SELECT MIN(date) AS d FROM games WHERE season = ?", (season,))["d"][0]
    if first is None or not len(db.query("SELECT 1 FROM actives WHERE season = ? LIMIT 1", (season,))):
        sys.exit(f"The {season} schedule or rosters aren't loaded.")
    date = args.date or ((pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if last else first)
    if date[:4] != str(season):
        sys.exit(f"--date {date} is not in the {season} season.")
    t = project(season, date, args.sims)
    names = db.query("SELECT DISTINCT team_id, team FROM park_splits WHERE season = ?", (season,)).set_index("team_id")["team"]
    print(f"{season} season as of {date}, {args.sims:,} simulated seasons. Range: 8 in 10 seasons land inside it.")
    for name, d in t.groupby("division_name", sort=False):
        print(f"\n{name:11}{'now':>8}{'wins':>7}{'range':>9}{'division':>10}{'playoffs':>10}{'title':>7}")
        for r in d.sort_values("wins", ascending=False).itertuples():
            print(f"  {names[r.team_id]:9}{f'{r.w}-{r.l}':>8}{r.wins:>7.1f}{f'{r.low:.0f}-{r.high:.0f}':>9}{r.division:>10.0%}{r.playoffs:>10.0%}{r.title:>7.1%}")


if __name__ == "__main__":
    main()
