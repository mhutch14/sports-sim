"""
Is the model any good? Check it against seasons it has not seen.

    python -m sportsim.mlb.backtest games           # win probabilities for every 2025-26 game
    python -m sportsim.mlb.backtest market          # against sportsbooks (needs odds.py)
    python -m sportsim.mlb.backtest features        # the same, adding one feature at a time
    python -m sportsim.mlb.backtest projections     # player projections vs simpler methods
    python -m sportsim.mlb.backtest tune            # refit projection, fielding and fatigue constants

How to read the games report. The sim is judged on its probabilities, not on how many
winners it picks: single baseball games are close to coin flips.

  * Log loss and Brier score: lower is better. Both punish confident mistakes.
  * Rivals: "coin flip", "home team" (the usual home win rate for everyone) and "Elo" (a
    standard team-strength rating from past results). A sim that can't beat Elo isn't
    getting anything out of knowing the players.
  * "sim + Elo" averages the two (see blend).
  * Gain over a rival, with a 95% range from resampling days. If the range includes 0, the
    difference could be luck.
  * Calibration: of games given about 60%, did about 60% come in? The slope sums it up:
    1 is right, below 1 is overconfident, above 1 is too timid.

Every prediction uses only what was known before the game, plus the starting lineups and
pitchers, which are announced a few hours ahead.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from sportsim.mlb import db, defense, fatigue, playing_time, projections as proj, weather
from sportsim.mlb.ratings import BATTER_K, OUTCOMES, batting_outcomes
from sportsim.mlb.sim import engine, setup

TRAIN = (2021, 2022, 2023, 2024)
TEST = (2025, 2026)

# wOBA weights: the run value of each outcome, scaled to look like on-base percentage
WOBA = pd.Series({"so": 0, "bb": .69, "hbp": .72, "1b": .88, "2b": 1.25, "3b": 1.58, "hr": 2.03, "out": 0})


def woba(rates: pd.DataFrame) -> pd.Series:
    return sum(rates[f"p_{o}"] * w for o, w in WOBA.items())


# --------------------------------------------------------------------------- #
# Projections
# --------------------------------------------------------------------------- #
def _fit_outcome(group: str, outcome: str, seasons, db_path=None) -> tuple:
    """(decay, k, newcomer ratio, aging) giving the most likely next-season counts."""
    data, new_x, new_exp = [], 0.0, 0.0
    for s in seasons:
        hist = proj.history(group, s, db_path=db_path)
        actual, league = proj.neutral_counts(group, s, "final", db_path)
        actual = actual[actual["pa"] > 0]
        seen = set().union(*(h[1].index for h in hist))
        new = actual[~actual.index.isin(seen)]
        new_x += new[outcome].sum()
        new_exp += new["pa"].sum() * league[outcome]
        # scale to that season's league level: we are testing players, not league-wide drift
        data.append((hist, actual, proj.years_from_peak(actual.index, s, db_path), league[outcome] / proj.league_now(hist)[outcome]))
    newcomer = new_x / new_exp

    def aging_for(decay, k):
        """Slope of log(actual / projected) on age, from one Poisson-regression step."""
        x, p, a = (np.concatenate(v) for v in zip(*(
            (act[outcome], act["pa"] * drift * proj.project_outcome(h, act.index, outcome, decay, k, newcomer), age)
            for h, act, age, drift in data)))
        a = a - np.average(a, weights=p)
        return float((a * (x - p)).sum() / (a**2 * p).sum())

    def loss(decay, k):
        total, aging = 0.0, aging_for(decay, k)
        for hist, actual, age, drift in data:
            p = proj.project_outcome(hist, actual.index, outcome, decay, k, newcomer, aging, age) * drift
            p = np.clip(p, 1e-6, 1 - 1e-6)
            x, n = actual[outcome].to_numpy(), actual["pa"].to_numpy()
            total -= (x * np.log(p) + (n - x) * np.log(1 - p)).sum()
        return total

    grid = [(d, k) for d in (.4, .5, .6, .7, .8, .9, 1.0)
            for k in (40, 60, 90, 130, 200, 300, 450, 700, 1000, 1500, 2500, 4000, 8000)]
    decay, k = min(grid, key=lambda g: loss(*g))
    return decay, k, round(float(newcomer), 3), round(aging_for(decay, k), 4)


def tune(seasons=TRAIN, db_path=None) -> dict:
    return {g: {o: _fit_outcome(g, o, seasons, db_path) for o in proj.EVENTS} for g in ("hitting", "pitching")}


MINOR_GRID = (0, .05, .1, .2, .3, .4, .5, .6, .7, .85, 1)


def fit_minors(group: str, seasons=TRAIN, db_path=None) -> pd.DataFrame:
    """projections.minor_weights: how minor-league results carry over, given the other constants."""
    out = {}
    for o in proj.EVENTS:
        decay, k, start, aging = proj.PARAMS[group][o]
        data = []
        for s in seasons:
            hist, farm = proj.history(group, s, db_path=db_path), proj.minor_history(group, s, db_path=db_path)
            actual, league = proj.neutral_counts(group, s, "final", db_path)
            ids, now = actual.index, proj.league_now(hist)[o]
            n = sum(decay ** b * c["pa"].reindex(ids).fillna(0).to_numpy() for b, c, _ in hist)
            mlb = proj.project_outcome(hist, ids, o, decay, 1e-9, 1.0) * (n + 1e-9) - 1e-9 * now       # events, before any mixing
            e, m = proj.minor_sums(farm, ids, o, decay)
            green = np.clip(1 - n / proj.ROOKIE_PA, 0, 1)
            new = np.clip(1 - n / proj.NEWCOMER_PA, 0, 1)
            scale = np.exp(aging * proj.years_from_peak(ids, s, db_path)) * league[o] / now * actual["pa"].to_numpy(float)
            data.append((mlb + k * now * (1 - new), np.column_stack([now * e, k * now * new]), n + k, m.sum(axis=1), scale, actual[o].to_numpy(float), green))
        base, X, n, m, scale, x, green = map(np.concatenate, zip(*data))
        best = None
        for v in MINOR_GRID:
            A0 = X * np.array([v] * len(proj.LEVELS) + [1]) * (scale / (n + v * m))[:, None]
            c0 = base * scale / (n + v * m)
            b, rookie = np.array([1.0] * len(proj.LEVELS) + [start]), 0.0
            for _ in range(40):                                # Poisson regression, held loosely to 1 and to no rookie effect
                p = (c0 + A0 @ b) * np.exp(rookie * green)
                rookie += (green @ (x - p) - 25 * rookie) / (green ** 2 @ p + 25)
                A, c = (A0.T * np.exp(rookie * green)).T, c0 * np.exp(rookie * green)
                w = 1 / np.maximum(c + A @ b, 1e-9)
                b = np.clip(np.linalg.solve((A * w[:, None]).T @ A + 25 * np.eye(len(b)), A.T @ (w * (x - c)) + 25), .2, 3)
            p = np.maximum(c + A @ b, 1e-9)
            loss = (p - x * np.log(p)).sum()
            if best is None or loss < best[0]:
                best = loss, v, b, rookie
        out[o] = [best[1], *best[2], best[3]]
    return pd.DataFrame(out, index=["weight", *proj.LEVELS, "newcomer", "rookie"]).T.rename_axis("outcome")


PITCH_RIDGE = 500                    # keeps the weights small; results barely depend on it


def fit_pitch_weights(seasons=TRAIN, db_path=None) -> pd.DataFrame:
    """How pitch quality changes each outcome, given the projection from results alone (Poisson ridge regression)."""
    X, x, base = [], [], []
    for s in seasons:
        actual, league = proj.neutral_counts("pitching", s, "final", db_path)
        p = proj.project("pitching", s, ids=actual.index, db_path=db_path, pitch_quality=False, spread=False).to_numpy()
        p = p * (league / proj.league_now(proj.history("pitching", s, db_path=db_path)))[OUTCOMES].to_numpy(float)
        p /= p.sum(axis=1, keepdims=True)
        X.append(proj.pitch_features(actual.index, s, db_path)[proj.PITCH_FEATURES].to_numpy())
        x.append(actual[proj.EVENTS].to_numpy(float))
        base.append(p[:, :-1] * actual["pa"].to_numpy(float)[:, None])
    X, x, base = map(np.concatenate, (X, x, base))
    out = {}
    for i, o in enumerate(proj.EVENTS):
        b = np.zeros(X.shape[1])
        for _ in range(12):
            q = base[:, i] * np.exp(X @ b)
            b += np.linalg.solve((X * q[:, None]).T @ X + PITCH_RIDGE * np.eye(len(b)), X.T @ (x[:, i] - q) - PITCH_RIDGE * b)
        out[o] = b
    return pd.DataFrame(out, index=proj.PITCH_FEATURES).T.rename_axis("outcome")


FORM_RIDGE = 2500                    # as PITCH_RIDGE, but each season counts five times (once per snapshot)
MONTHS = ("05", "06", "07", "08", "09")


def rest_of_season(group: str, season: int, as_of: str, db_path=None) -> pd.DataFrame:
    """Park-neutral outcome counts from a snapshot to the end of the season."""
    end, _ = proj.neutral_counts(group, season, "final", db_path)
    sofar, _ = proj.neutral_counts(group, season, as_of, db_path)
    left = end.sub(sofar.reindex(end.index).fillna(0)).clip(lower=0)      # park shares differ by a hair between the two
    return left[left["pa"] >= 1]


def fit_form(group: str, seasons=TRAIN, db_path=None) -> pd.DataFrame:
    """How form changes each outcome over the rest of the season, given the projection without it."""
    X, x, base = [], [], []
    for s in seasons:
        for m in MONTHS:
            left = rest_of_season(group, s, f"{s}-{m}-01", db_path)
            p = proj.project(group, s, f"{s}-{m}-01", ids=left.index, db_path=db_path, form=False, spread=False)[[f"p_{o}" for o in proj.EVENTS]].to_numpy()
            expected = p * left["pa"].to_numpy()[:, None]
            X.append(proj.form_features(group, left.index, s, f"{s}-{m}-01", db_path).to_numpy())
            x.append(left[proj.EVENTS].to_numpy(float))
            base.append(expected * x[-1].sum(axis=0) / expected.sum(axis=0))         # league drift isn't form
    X, x, base = map(np.concatenate, (X, x, base))
    out = {}
    for i, o in enumerate(proj.EVENTS):
        b = np.zeros(X.shape[1])
        for _ in range(12):
            q = base[:, i] * np.exp(X @ b)
            b += np.linalg.solve((X * q[:, None]).T @ X + FORM_RIDGE * np.eye(len(b)), X.T @ (x[:, i] - q) - FORM_RIDGE * b)
        out[o] = b
    return pd.DataFrame(out, index=proj.FORM_FEATURES[group]).T.rename_axis("outcome")


def form_report(seasons=TEST, min_pa: int = 50, db_path=None) -> pd.DataFrame:
    """Error predicting rest-of-season wOBA (points), without and with form."""
    rows = []
    for group in ("hitting", "pitching"):
        for s in seasons:
            err, w = {"without form": [], "with form": []}, []
            for m in MONTHS:
                left = rest_of_season(group, s, f"{s}-{m}-01", db_path)
                left = left[left["pa"] >= min_pa]
                actual = woba(left[OUTCOMES].div(left["pa"], axis=0).add_prefix("p_"))
                p = proj.project(group, s, f"{s}-{m}-01", ids=left.index, db_path=db_path, form=False)
                f = proj.project(group, s, f"{s}-{m}-01", ids=left.index, db_path=db_path)
                for name, table in zip(err, (p, f)):
                    e = woba(table) - actual
                    err[name].append(e - np.average(e, weights=left["pa"]))
                w.append(left["pa"])
            w = pd.concat(w)
            rows.append({"group": group, "season": s, **{n: 1000 * np.sqrt(np.average(pd.concat(e) ** 2, weights=w)) for n, e in err.items()}})
    return pd.DataFrame(rows)


def fit_spread(seasons=TRAIN, db_path=None) -> np.ndarray:
    """projections.SPREAD: slope of real on projected pitcher rates, in logs, preseason and at each month's start."""
    rows = []
    for s in seasons:
        for day in (None, *(f"{s}-{m}-01" for m in MONTHS)):
            real = rest_of_season("pitching", s, day, db_path) if day else proj.neutral_counts("pitching", s, "final", db_path)[0]
            league = proj.league_now(proj.history("pitching", s, day, db_path))[proj.EVENTS].to_numpy(float)
            p = proj.project("pitching", s, day, ids=real.index, db_path=db_path, spread=False)[[f"p_{o}" for o in proj.EVENTS]]
            rows.append((np.log(p.to_numpy() / league), league * real["pa"].to_numpy(float)[:, None], real[proj.EVENTS].to_numpy(float)))
    keep = np.ones(len(proj.EVENTS))
    for _ in range(12):
        up, down = 0.0, 0.0
        for x, base, k in rows:
            q = base * np.exp(keep * x)
            q *= k.sum(axis=0) / q.sum(axis=0)                 # the average pitcher isn't what is being tested
            c = x - (x * q).sum(axis=0) / q.sum(axis=0)
            up, down = up + (c * (k - q)).sum(axis=0), down + (c ** 2 * q).sum(axis=0)
        keep += up / down
    return keep


ROLE_SHARE = np.array([.60, .13, .27])      # of plate appearances: starter, best relievers, the rest


def _rates_faced(season: int) -> np.ndarray:
    """Average chances the sim gives before setup.LEVEL, over a season's real games."""
    keep, setup.LEVEL = setup.LEVEL, 1.0
    try:
        chances = setup.Season(season).prepare(load_games(season))["chances"]
    finally:
        setup.LEVEL = keep
    return np.einsum("gsrlo,r->o", chances, ROLE_SHARE) / np.prod([chances.shape[i] for i in (0, 1, 3)])


def fit_level(seasons=(2023, 2024), parallel: bool = True) -> np.ndarray:
    """setup.LEVEL: real / predicted rates. Fit everything else first."""
    if parallel:
        with ProcessPoolExecutor(len(seasons)) as pool:
            predicted = np.mean(list(pool.map(_rates_faced, seasons)), axis=0)
    else:
        predicted = np.mean([_rates_faced(s) for s in seasons], axis=0)
    real = []
    for s in seasons:
        n = batting_outcomes(db.query("SELECT * FROM team_games WHERE season = ?", (s,)))
        real.append((n[OUTCOMES].sum() / n["pa"].sum()).to_numpy(float))
    return (np.mean(real, axis=0) / predicted)[:-1]


USE_RIDGE = 0.3                      # keeps the weights small
USE_DATES = ("04-01", "05-01", "06-01", "07-01", "08-01", "09-01")


def playing_time_data(group: str, season: int, date: str, db_path=None) -> tuple:
    """(features, real share of the team's remaining starts as a part of full time, games left / 162, share left for fill-ins)"""
    who = playing_time.candidates(group, season, date, db_path)
    s = setup.Season(season, db_path=db_path)
    x = playing_time.features(group, who, s.rates(group, who["mlb_id"].tolist(), s.as_of(date)), season, date, db_path)
    s = playing_time.starts(db_path)
    s = s[(s["season"] == season) & (s["grp"] == group) & (s["date"] >= date)]
    left = s.groupby("team_id")["game_pk"].nunique()
    n = who["team_id"].map(left).to_numpy(float)
    started = pd.MultiIndex.from_frame(who[["team_id", "mlb_id"]]).map(s.groupby(["team_id", "mlb_id"]).size()).to_series().fillna(0).to_numpy(float)
    return x, np.minimum(started / n / playing_time.FULL_TIME[group], 1), n / playing_time.SEASON_GAMES, 1 - started.sum() / len(s)


def fit_playing_time(seasons=(2023, 2024), db_path=None) -> pd.DataFrame:
    """playing_time.weights: ridge logistic regression, each player counting by the games left."""
    out = {}
    for g in playing_time.SPOTS:
        X, y, n, fill = zip(*(playing_time_data(g, s, f"{s}-{d}", db_path) for s in seasons for d in USE_DATES))
        left = np.array([v.mean() for v in n])
        X, y, n = map(np.concatenate, (X, y, n))
        b, keep = np.zeros(X.shape[1]), np.r_[0, np.full(X.shape[1] - 1, USE_RIDGE)]
        for _ in range(30):
            q = 1 / (1 + np.exp(-X @ b))
            b += np.linalg.solve((X * (n * q * (1 - q))[:, None]).T @ X + np.diag(keep + 1e-9), X.T @ (n * (y - q)) - keep * b)
        out[g] = [*b, (left * left * fill).sum() / (left ** 3).sum()]        # fill-ins' share grows with the time left
    return pd.DataFrame(out, index=[*playing_time.FEATURES, "fill_in"]).T.rename_axis("grp")


def fit_defense(seasons=TRAIN, db_path=None) -> dict:
    """(decay, k) per kind of fielding or running value that best predicts the next season, weighted by playing time."""
    out = {}
    for kind in defense.PARAMS:
        d = defense._tables(db_path)[kind]
        actual = {s: d[d["season"] == s].set_index("mlb_id") for s in seasons}

        def loss(decay, k):
            return sum((a["n"] * (a["runs"] / a["n"] - defense.project(d, s, decay, k).reindex(a.index).fillna(0)) ** 2).sum()
                       for s, a in actual.items())
        grid = [(decay, k) for decay in (.4, .5, .6, .7, .8, .9, 1.0) for k in (100, 200, 300, 500, 800, 1200, 2000, 3000, 5000, 8000, 12000)]
        out[kind] = min(grid, key=lambda g: loss(*g))
        print(f"  {kind}: {out[kind]}, error against always-average {loss(*out[kind]) / loss(1, 1e12):.3f}")
    return out


def fit_fatigue(seasons=(2023, 2024), db_path=None) -> tuple:
    """(fatigue.RECENT, standard errors, share pitching when rested). One row per reliever per day his team played."""
    X, y = [], []
    for season in seasons:
        log = db.query("SELECT * FROM workloads WHERE season = ?", (season,), db_path=db_path)
        games = db.query("SELECT date, home_id, away_id FROM games WHERE season = ? AND final = 1", (season,), db_path=db_path)
        days = pd.concat([games[["date", c]].set_axis(["date", "team_id"], axis=1) for c in ("home_id", "away_id")]).drop_duplicates()
        played = days.groupby("team_id")["date"].apply(sorted).to_dict()
        load = fatigue.Workloads(season, db_path)
        for (team, arm), d in log.groupby(["team_id", "mlb_id"]):
            if d["gs"].mean() >= 0.5 or len(d) < 15:
                continue
            outings = sorted(d["date"])
            stamps, pitched = pd.to_datetime(outings).to_numpy(), set(outings)
            rows = []
            for day in played.get(team, []):
                n = np.searchsorted(stamps, np.datetime64(day))
                if n and (np.datetime64(day) - stamps[n - 1]) / np.timedelta64(1, "D") <= 10:     # longer gaps: injured or sent down
                    rows.append((day in pitched, *fatigue.band(load.recent(arm, day))))
            r = np.array(rows, float).reshape(-1, 1 + fatigue.DAYS)
            if len(r) < 20 or not 0 < r[:, 0].mean() < 1:
                continue
            usual = np.log(r[:, 0].mean() / (1 - r[:, 0].mean()))
            dummies = [r[:, 1 + d] == b for d in range(fatigue.DAYS) for b in range(len(fatigue.BANDS))]
            X.append(np.column_stack([np.ones(len(r)), np.full(len(r), usual), *dummies]))
            y.append(r[:, 0])
    X, y = np.concatenate(X).astype(float), np.concatenate(y)
    w = np.zeros(X.shape[1])
    for _ in range(25):
        q = 1 / (1 + np.exp(-X @ w))
        H = (X * (q * (1 - q))[:, None]).T @ X
        w += np.linalg.solve(H, X.T @ (y - q))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    shape = (fatigue.DAYS, len(fatigue.BANDS))
    rested = X[:, 2:].sum(axis=1) == 0
    return w[2:].reshape(shape), se[2:].reshape(shape), y[rested].mean()


def fit_weather(seasons=range(2018, 2023), db_path=None) -> tuple:
    """(weather.EFFECTS, standard errors): Poisson regression of each game's outcomes on its weather, within park and season."""
    marks = ",".join("?" * len(seasons))
    d = db.query(f"""SELECT t.*, w.venue_id, w.temp, w.wind, w.wind_to FROM team_games t JOIN weather w USING (season, game_pk)
                     WHERE t.season IN ({marks})""", tuple(seasons), db_path=db_path)
    n = batting_outcomes(d)
    d["heat"], d["out"] = d["temp"] / 10, weather.outward(d["wind"], d["wind_to"]) / 10
    where = [d["season"], d["venue_id"]]
    pa = n["pa"].groupby(where).transform("sum")
    X = np.column_stack([np.ones(len(d)), *(d[c] - (d[c] * n["pa"]).groupby(where).transform("sum") / pa for c in ("heat", "out"))])
    fit, se = {}, {}
    for o in proj.EVENTS:
        base = (n["pa"] * n[o].groupby(where).transform("sum") / pa).to_numpy()
        b = np.zeros(3)
        for _ in range(15):
            q = base * np.exp(X @ b)
            H = (X * q[:, None]).T @ X
            b += np.linalg.solve(H, X.T @ (n[o].to_numpy() - q))
        fit[o], se[o] = b[1:], np.sqrt(np.diag(np.linalg.inv(H)))[1:]
    return tuple(pd.DataFrame(x, index=["heat", "wind"]).T for x in (fit, se))


def projection_report(seasons=TEST, min_pa: int = 200, db_path=None) -> pd.DataFrame:
    """
    Error predicting next-season wOBA (in points, PA-weighted, park-neutral).
    `luck` is the error a perfect projection would still make.
    """
    last_k = {**BATTER_K}
    methods = {
        "league average": {o: (0, 1e12, 1.0, 0.0) for o in proj.EVENTS},
        "last season as is": {o: (1e-9, 1e-15, 1.0, 0.0) for o in proj.EVENTS},
        "last season + k (ratings.py)": {o: (1e-9, last_k[o] * 1e-9, 1.0, 0.0) for o in proj.EVENTS},
        "projections": None,
    }
    rows = []
    for group in ("hitting", "pitching"):
        for s in seasons:
            actual, league = proj.neutral_counts(group, s, "final", db_path)
            actual = actual[actual["pa"] >= min_pa]
            rates = actual[OUTCOMES].div(actual["pa"], axis=0).add_prefix("p_")
            target, w = woba(rates), actual["pa"]
            luck = ((league * WOBA**2).sum() - (league * WOBA).sum() ** 2) / w
            row = {"group": group, "season": s, "players": len(actual)}
            for name, params in methods.items():
                err = woba(proj.project(group, s, ids=actual.index, db_path=db_path, params=params,
                                        pitch_quality=params is None)) - target
                err -= np.average(err, weights=w)            # league-wide drift isn't a player error
                row[name] = 1000 * np.sqrt(np.average(err**2, weights=w))
            row["luck"] = 1000 * np.sqrt(np.average(luck, weights=w))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Games
# --------------------------------------------------------------------------- #
CHUNK = 500                          # games simulated together, to keep memory low


def load_games(season: int, db_path=None) -> pd.DataFrame:
    """Finished games with full lineups, in date order."""
    g = db.query("SELECT * FROM games WHERE season = ? AND final = 1 ORDER BY date, game_pk", (season,), db_path=db_path)
    full = [len(setup.ids(h)) == 9 and len(setup.ids(a)) == 9 for h, a in zip(g["home_lineup"], g["away_lineup"])]
    return g[full].dropna(subset=["home_score", "away_score"]).reset_index(drop=True)


def predict(season: int, features=setup.FEATURES, sims: int = 1000, db_path=None) -> pd.DataFrame:
    """One row per game: simulated home win probability and expected runs, next to the real result."""
    games = load_games(season, db_path)
    inputs = setup.Season(season, features, db_path).prepare(games)
    scores = np.concatenate([engine.simulate(**{k: v[i:i + CHUNK] for k, v in inputs.items()}, sims=sims, seed=i)
                             for i in range(0, len(games), CHUNK)])
    wins = (scores[..., 1] > scores[..., 0]).sum(axis=1)
    return pd.DataFrame({
        "season": season, "game_pk": games["game_pk"], "date": games["date"],
        "p_home": (wins + 0.5) / (sims + 1),                 # never exactly 0 or 1
        "runs": scores.sum(axis=2).mean(axis=1),
        "home_win": (games["home_score"] > games["away_score"]).astype(int),
        "actual_runs": games["home_score"] + games["away_score"],
    })


ELO_K, ELO_HOME, ELO_CARRY = 4, 24, 2 / 3      # standard baseball Elo settings, not tuned here


def elo_chance(home_rating: float, away_rating: float) -> float:
    return 1 / (1 + 10 ** (-(home_rating + ELO_HOME - away_rating) / 400))


def elo(seasons, before: str = "9999", db_path=None) -> tuple:
    """
    Home win probability from team results alone, starting from the oldest season loaded.
    Returns (one row per game in `seasons`, ratings by team id after all games before `before`).
    """
    g = db.query("""SELECT season, game_pk, home_id, away_id, home_score, away_score FROM games
                    WHERE final = 1 AND home_score <> away_score AND date < ? ORDER BY date, game_pk""",
                 (before,), db_path=db_path)
    rating, year, out = {}, None, []
    for r in g.itertuples():
        if r.season != year:
            year = r.season
            rating = {t: 1500 + ELO_CARRY * (v - 1500) for t, v in rating.items()}
        h, a = rating.get(r.home_id, 1500), rating.get(r.away_id, 1500)
        p = elo_chance(h, a)
        won = r.home_score > r.away_score
        rating[r.home_id], rating[r.away_id] = h + ELO_K * (won - p), a - ELO_K * (won - p)
        if r.season in seasons:
            out.append((r.game_pk, p))
    return pd.DataFrame(out, columns=["game_pk", "elo"]), rating


BLEND_STRETCH = 1.2


def blend(p_sim, p_elo):
    """
    Average of sim and Elo (in log-odds), stretched because averaging two half-informed
    opinions is too timid. The sim knows the players; Elo picks up what it misses (fielding,
    base-running, depth). Equal weights and the stretch were set on 2023-2024.
    """
    z = BLEND_STRETCH * (np.log(p_sim / (1 - p_sim)) + np.log(p_elo / (1 - p_elo))) / 2
    return 1 / (1 + np.exp(-z))


def home_rate(season: int, db_path=None) -> float:
    """Share of games won by the home team in the 3 seasons before."""
    return float(db.query("""SELECT AVG(home_score > away_score) AS p FROM games
                             WHERE final = 1 AND season BETWEEN ? AND ?""", (season - 3, season - 1), db_path=db_path)["p"][0])


def log_loss(p, y):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p, y):
    return (p - y) ** 2


def calibration_slope(p, y) -> float:
    """Slope of a logistic regression of the result on the predicted log-odds."""
    x = np.log(p / (1 - p))
    X, w = np.column_stack([np.ones_like(x), x]), np.zeros(2)
    for _ in range(25):
        q = 1 / (1 + np.exp(-X @ w))
        w += np.linalg.solve((X * (q * (1 - q))[:, None]).T @ X, X.T @ (y - q))
    return float(w[1])


def gain_range(better, worse, days, rounds: int = 2000, seed: int = 0) -> tuple:
    """Mean improvement in loss, with a 95% range from resampling whole days."""
    d = pd.DataFrame({"gain": np.asarray(worse) - np.asarray(better), "day": np.asarray(days)}).groupby("day")["gain"].agg(["sum", "size"])
    pick = np.random.default_rng(seed).integers(0, len(d), (rounds, len(d)))
    means = d["sum"].to_numpy()[pick].sum(1) / d["size"].to_numpy()[pick].sum(1)
    return d["sum"].sum() / d["size"].sum(), *np.percentile(means, [2.5, 97.5])


def calibration_table(p, y, edges=(0, .35, .4, .45, .5, .55, .6, .65, 1)) -> pd.DataFrame:
    d = pd.DataFrame({"p": p, "y": y})
    d["band"] = pd.cut(d["p"], edges, labels=[f"{a:.0%}-{b:.0%}" for a, b in zip(edges, edges[1:])])
    t = d.groupby("band", observed=True).agg(games=("y", "size"), predicted=("p", "mean"), won=("y", "mean"))
    t["luck +/-"] = 1.96 * np.sqrt(t["predicted"] * (1 - t["predicted"]) / t["games"])
    return t


def _predict(args):
    return predict(*args)


def predict_many(jobs: list) -> list:
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        return list(pool.map(_predict, jobs))


def add_rivals(pred: pd.DataFrame, db_path=None) -> pd.DataFrame:
    seasons = sorted(pred["season"].unique())
    pred = pred.merge(elo(seasons, db_path=db_path)[0], on="game_pk", how="inner")
    pred["home team"] = pred["season"].map({s: home_rate(int(s), db_path) for s in seasons})
    pred["coin flip"] = 0.5
    pred["blend"] = blend(pred["p_home"], pred["elo"])
    return pred


def score_table(pred: pd.DataFrame, columns: dict) -> pd.DataFrame:
    y = pred["home_win"].to_numpy(float)
    return pd.DataFrame({name: {"log loss": log_loss(pred[c], y).mean(), "Brier": brier(pred[c], y).mean(),
                                "winners picked": ((pred[c] > 0.5) == (y == 1)).mean()}
                         for name, c in columns.items()}).T


def games_report(seasons=TEST, sims: int = 1000):
    pred = add_rivals(pd.concat(predict_many([(s, setup.FEATURES, sims) for s in seasons]), ignore_index=True))
    y = pred["home_win"].to_numpy(float)
    print(f"{len(pred)} games, seasons {', '.join(map(str, seasons))}, {sims} sims each\n")
    print(score_table(pred, {"sim + Elo": "blend", "sim": "p_home", "Elo": "elo", "home team": "home team", "coin flip": "coin flip"}).round(4).to_string())
    print("\nImprovement in log loss (x1000), with 95% range:")
    for ours, rival in (("p_home", "home team"), ("p_home", "elo"), ("blend", "elo")):
        gain, lo, hi = gain_range(log_loss(pred[ours], y), log_loss(pred[rival], y), pred["date"])
        name = {"p_home": "sim", "blend": "sim + Elo"}[ours]
        print(f"  {name + ' over ' + rival:22} {1000 * gain:+.1f}  ({1000 * lo:+.1f} to {1000 * hi:+.1f})")
    for ours, name in (("p_home", "sim"), ("blend", "sim + Elo")):
        print(f"\nCalibration, {name} (slope {calibration_slope(pred[ours].to_numpy(), y):.2f}):")
        print((100 * calibration_table(pred[ours], y)).assign(games=lambda t: t["games"] / 100).round(1).to_string())
    print(f"\nRuns per game: sim {pred['runs'].mean():.2f}, real {pred['actual_runs'].mean():.2f}; "
          f"correlation {pred['runs'].corr(pred['actual_runs']):.2f}")
    return pred


def market_report(sims: int = 1000):
    """The sim against sportsbooks' closing odds, on the games we have odds for."""
    if not db.has_table("odds"):
        raise SystemExit("No odds loaded. See the instructions at the top of odds.py")
    odds = db.query("SELECT game_pk, season, p_market FROM odds")
    seasons = sorted(odds["season"].unique())
    pred = add_rivals(pd.concat(predict_many([(int(s), setup.FEATURES, sims) for s in seasons]), ignore_index=True))
    pred = pred.merge(odds[["game_pk", "p_market"]], on="game_pk")
    y = pred["home_win"].to_numpy(float)
    print(f"{len(pred)} games with closing odds, seasons {', '.join(map(str, seasons))}\n")
    print(score_table(pred, {"sportsbooks": "p_market", "sim + Elo": "blend", "sim": "p_home", "Elo": "elo",
                             "home team": "home team"}).round(4).to_string())
    print("\nHow far behind the sportsbooks (log loss x1000, 95% range):")
    for name, c in (("sim + Elo", "blend"), ("sim", "p_home"), ("Elo", "elo")):
        gain, lo, hi = gain_range(log_loss(pred["p_market"], y), log_loss(pred[c], y), pred["date"])
        print(f"  {name:10} {1000 * gain:+.1f}  ({1000 * lo:+.1f} to {1000 * hi:+.1f})")
    ours, books = pred["blend"], pred["p_market"]
    print(f"\nCorrelation of our probabilities with theirs: {ours.corr(books):.2f}")
    print("\nWhen we disagree, who is right? (home win chance, %)")
    d = pd.DataFrame({"gap": ours - books, "ours": ours, "books": books, "won": y})
    d["we are"] = pd.cut(d["gap"], [-1, -.05, -.02, .02, .05, 1],
                         labels=["5+ lower", "2-5 lower", "within 2", "2-5 higher", "5+ higher"])
    t = d.groupby("we are", observed=True).agg(games=("won", "size"), ours=("ours", "mean"), books=("books", "mean"), won=("won", "mean"))
    t[["ours", "books", "won"]] *= 100
    print(t.round(1).to_string())
    return pred


def features_report(seasons=TEST, sims: int = 1000):
    steps = [setup.FEATURES[:n] for n in range(len(setup.FEATURES) + 1)]
    preds = predict_many([(s, f, sims) for f in steps for s in seasons])
    n = len(seasons)
    print(f"Seasons {', '.join(map(str, seasons))}. Each line adds one feature to the ones above.")
    before = None
    for i, f in enumerate(steps):
        d = pd.concat(preds[i * n:(i + 1) * n], ignore_index=True)
        loss = log_loss(d["p_home"], d["home_win"])
        line = f"  {'+ ' + f[-1] if f else 'home field only':18} log loss {loss.mean():.4f}  Brier {brier(d['p_home'], d['home_win']).mean():.4f}"
        if before is not None:
            line += "   gain x1000: {:+.1f} ({:+.1f} to {:+.1f})".format(*(1000 * v for v in gain_range(loss, before, d["date"])))
        print(line + f"   runs corr {d['runs'].corr(d['actual_runs']):.3f}")
        before = loss


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Check the model against real results")
    ap.add_argument("what", choices=["games", "market", "features", "projections", "tune"])
    ap.add_argument("--seasons", type=int, nargs="+", default=list(TEST))
    ap.add_argument("--sims", type=int, default=1000, help="simulations per game")
    args = ap.parse_args()
    if args.what == "tune":
        for group, params in tune().items():
            print(f'    "{group}": {params},')
        pd.concat([fit_minors(g).round(3).assign(grp=g) for g in ("hitting", "pitching")]).to_csv(proj.MINOR_WEIGHTS_FILE)
        proj.minor_weights.cache_clear()
        fit_pitch_weights().round(4).to_csv(proj.PITCH_WEIGHTS_FILE)
        print(f"Pitch quality weights written to {proj.PITCH_WEIGHTS_FILE.name}. If the constants above changed, "
              "copy them into projections.PARAMS and run this again.")
        pd.concat([fit_form(g).round(4).assign(grp=g) for g in ("hitting", "pitching")]).to_csv(proj.FORM_WEIGHTS_FILE)
        proj.form_weights.cache_clear()
        print(f"projections.SPREAD (copy it before the ones below): {fit_spread().round(2).tolist()}")
        fit_playing_time().round(3).to_csv(playing_time.WEIGHTS_FILE)
        playing_time.weights.cache_clear()
        print(f"weather.EFFECTS:\n{fit_weather()[0].round(3).to_string()}")
        print(f"setup.LEVEL (after copying the rest and running this again): {fit_level().round(3).tolist()}")
        print("defense.PARAMS:")
        fit_defense()
        recent, se, rested = fit_fatigue()
        print(f"fatigue.RECENT:\n{recent.round(2).tolist()}\n  standard errors up to {se.max():.2f}; BASE_CHANCE {rested:.2f}")
    elif args.what == "projections":
        print(projection_report(args.seasons).round(1).T.to_string(header=False))
        print("\nMid-season, predicting the rest of it:")
        print(form_report(args.seasons).round(2).to_string(index=False))
    elif args.what == "market":
        market_report(args.sims)
    elif args.what == "games":
        games_report(args.seasons, args.sims)
    else:
        features_report(args.seasons, args.sims)


if __name__ == "__main__":
    main()
