"""
A bigger, fair test for projected standings: 2021-2024, as if each season had never been seen.

    python -m sportsim.mlb.season_crossval                      # about 5 minutes
    python -m sportsim.mlb.season_crossval --save before        # keep the projections, then change the model and:
    python -m sportsim.mlb.season_crossval --against before     # is it better?

The same idea as crossval.py, for season.py: every constant, playing-time weights included, is
refitted without the season being scored. Each team's final wins are then projected from the
start of every month, six dates in four seasons.

It also asks whether sim and Elo should be mixed differently for season totals than for single
games (`MIXES`), again fitted on the other seasons. So far they shouldn't: see docs/BACKTEST.md.

720 projections sound like a lot, but they are only 120 team-seasons, and the six for one team
share most of their luck. The ranges resample whole team-seasons for that reason.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from sportsim.mlb import backtest as bt, crossval, db, season as sn

SEASONS = crossval.SEASONS
DATES = ("04-01", "05-01", "06-01", "07-01", "08-01", "09-01")
TODAY = bt.BLEND_STRETCH / 2                     # weight of each of sim and Elo in season.strength
SDS = np.arange(.10, .301, .01)
IN_80 = 1.2816                                   # standard deviations either side that hold 80%

# name -> columns whose weights are fitted; left = share of the season still to play
MIXES = {
    "one mix all year": lambda sim, elo, left: [sim, elo],
    "equal parts, by time of year": lambda sim, elo, left: [sim + elo, left * (sim + elo)],
    "any mix, by time of year": lambda sim, elo, left: [sim, elo, left * sim, left * elo],
}


def fit(held_out: int) -> dict:
    c = crossval.fit(held_out)
    with crossval.using(c):
        c["playing_time"] = bt.fit_playing_time([s for s in SEASONS if s != held_out])
    return c


def situation(season: int, date: str, sims: int = 400, db_path=None) -> dict:
    """One date: what sim and Elo say, the games left, wins so far and at the end."""
    sim, sim_home, elo, elo_home = sn.opinions(season, date, sims, db_path)
    done, left = sn.load(season, date, db_path)
    real = db.query("SELECT game_pk, home_id, away_id, home_score, away_score FROM games WHERE season = ? AND final = 1", (season,), db_path=db_path)
    left = left[left["game_pk"].isin(real["game_pk"])]         # a game that was never played can't be won
    games = np.zeros((30, 30))
    np.add.at(games, (left["home_id"].map(sn.INDEX).to_numpy(int), left["away_id"].map(sn.INDEX).to_numpy(int)), 1)
    return {"season": season, "date": date[5:], "sim": sim, "elo": elo, "home": TODAY * (sim_home + elo_home), "games": games,
            "wins": sn.standings(done)[:, 0], "final": sn.standings(real)[:, 0], "left": 2 * games.sum() / 30 / 162}


def _situations(job) -> dict:
    season, date, c, sims = job
    with crossval.using(c):
        return situation(season, date, sims)


def expect(s: dict, power: np.ndarray, sd: float) -> tuple:
    """(expected final wins, their standard deviation, wins gained per unit of strength [team, team]): play_out without the dice."""
    p = 1 / (1 + np.exp(-(s["home"] + power[:, None] - power[None, :])))
    v = s["games"] * p * (1 - p)
    v = v + v.T
    n = v.sum(axis=1)
    mean = s["wins"] + (s["games"] * p).sum(axis=1) + (s["games"] * (1 - p)).sum(axis=0)
    return mean, np.sqrt(n + sd ** 2 * (n ** 2 + (v ** 2).sum(axis=1)) + .09), np.diag(n) - v


def misfit(s: dict, power: np.ndarray, sd: float) -> np.ndarray:
    """Minus the log-likelihood of each team's real win total (lower is better)."""
    mean, spread, _ = expect(s, power, sd)
    return ((s["final"] - mean) / spread) ** 2 / 2 + np.log(spread)


def fit_mix(situations: list, columns, rounds: int = 3) -> tuple:
    """(weights, STRENGTH_SD) that make the real win totals most likely: least squares, then the best spread, repeated."""
    X = [np.column_stack(columns(s["sim"], s["elo"], s["left"])) for s in situations]
    sd, w = sn.STRENGTH_SD, np.zeros(X[0].shape[1])
    for _ in range(rounds):
        for _ in range(6):
            A, b = 0.0, 0.0
            for s, x in zip(situations, X):
                mean, spread, slope = expect(s, x @ w, sd)
                J = slope @ x / spread[:, None]
                A, b = A + J.T @ J, b + J.T @ ((s["final"] - mean) / spread)
            w = w + np.linalg.solve(A, b)
        sd = min(SDS, key=lambda v: sum(misfit(s, x @ w, v).sum() for s, x in zip(situations, X)))
    return w, float(sd)


def table(situations: list, columns=None) -> pd.DataFrame:
    """One row per team, season and date. `columns`: refit that mix on the other seasons; None: today's mix and spread."""
    rows = []
    for season in sorted({s["season"] for s in situations}):
        if columns:
            w, sd = fit_mix([s for s in situations if s["season"] != season], columns)
        for s in (s for s in situations if s["season"] == season):
            power = np.column_stack(columns(s["sim"], s["elo"], s["left"])) @ w if columns else TODAY * (s["sim"] + s["elo"])
            use = sd if columns else sn.STRENGTH_SD
            mean, spread, _ = expect(s, power, use)
            rows.append(pd.DataFrame({"season": season, "date": s["date"], "team_id": sn.TEAMS, "wins": mean, "sd": spread,
                                      "final": s["final"], "misfit": misfit(s, power, use)}))
    return pd.concat(rows, ignore_index=True)


def miss(t: pd.DataFrame) -> pd.Series:
    """Typical error (RMSE) in final wins per date."""
    return ((t["wins"] - t["final"]) ** 2).groupby(t["date"]).mean() ** .5


def gain(new: pd.DataFrame, old: pd.DataFrame, rounds: int = 2000, seed: int = 0) -> tuple:
    """Wins closer than `old`, averaged over dates, with a 95% range from resampling team-seasons."""
    def errors(t):
        return ((t["wins"] - t["final"]) ** 2).set_axis(pd.MultiIndex.from_frame(t[["date", "season", "team_id"]])).unstack("date")
    a, b = errors(new), errors(old)
    b = b.loc[a.index, a.columns]
    pick = np.random.default_rng(seed).integers(0, len(a), (rounds, len(a)))

    def closer(i):
        return (np.sqrt(b.to_numpy()[i].mean(axis=-2)) - np.sqrt(a.to_numpy()[i].mean(axis=-2))).mean(axis=-1)
    return float(closer(np.arange(len(a)))), *np.percentile(closer(pick), [2.5, 97.5])


def gain_text(new, old) -> str:
    return "{:+.2f} ({:+.2f} to {:+.2f})".format(*gain(new, old))


def report(situations: list) -> pd.DataFrame:
    now = table(situations)
    inside = ((now["final"] - now["wins"]).abs() <= IN_80 * now["sd"]).groupby(now["date"]).mean()
    print("Each season projected by a model fitted on the other three. Typical error in final wins:\n")
    print(pd.DataFrame({"typical error": miss(now).round(2), "inside 80% range": inside.map("{:.0%}".format)}).to_string())
    print(f"\nOther mixes of sim and Elo than today's ({TODAY:.1f} and {TODAY:.1f}, spread {sn.STRENGTH_SD}). Wins closer, with 95% range:")
    print(f"  {'':31}{'fitted on other seasons':26}fitted on the season scored too (cheating: the most it could give)")
    for name, columns in MIXES.items():
        w, sd = fit_mix(situations, columns)
        cheat = pd.concat([pd.DataFrame({"season": s["season"], "date": s["date"], "team_id": sn.TEAMS, "final": s["final"],
                                         "wins": expect(s, np.column_stack(columns(s["sim"], s["elo"], s["left"])) @ w, sd)[0]}) for s in situations])
        print(f"  {name:31}{gain_text(table(situations, columns), now):26}{gain_text(cheat, now)}   weights {w.round(2).tolist()}, spread {sd:.2f}")
    return now


def main():
    ap = argparse.ArgumentParser(description="Score 2021-2024 projected standings with constants fitted on the other seasons")
    ap.add_argument("--sims", type=int, default=400, help="simulations per pairing")
    ap.add_argument("--save", metavar="NAME", help="keep the projections in data/crossval/season-NAME.csv")
    ap.add_argument("--against", metavar="NAME", help="compare with projections saved earlier")
    args = ap.parse_args()
    crossval.check_data((*crossval.NEEDED, "forty_man"))
    old = pd.read_csv(crossval.SAVED / f"season-{args.against}.csv") if args.against else None
    with ProcessPoolExecutor(len(SEASONS)) as pool:
        fits = dict(zip(SEASONS, pool.map(fit, SEASONS)))
        situations = list(pool.map(_situations, [(s, f"{s}-{d}", fits[s], args.sims) for s in SEASONS for d in DATES]))
    now = report(situations)
    if old is not None:
        print(f"\nThis model over '{args.against}', wins closer: {gain_text(now, old)}")
    if args.save:
        crossval.SAVED.mkdir(parents=True, exist_ok=True)
        now.to_csv(crossval.SAVED / f"season-{args.save}.csv", index=False)
        print(f"\nSaved as '{args.save}'")


if __name__ == "__main__":
    main()
