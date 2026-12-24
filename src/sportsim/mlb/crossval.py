"""
A bigger, fair test: score 2021-2024 as if each season had never been seen.

    python -m sportsim.mlb.crossval                      # refit and score, a few minutes
    python -m sportsim.mlb.crossval --save before        # keep the predictions, then change the model and:
    python -m sportsim.mlb.crossval --against before     # is it better? on ~9,700 games
    python -m sportsim.mlb.crossval --drop               # what each feature is worth: leave them out one at a time

The model's constants were fitted on 2021-2024, so scoring those seasons as they are would
flatter it. Here every constant is refitted without the season being scored: four seasons,
four versions of the model. (Each still learns from the years after the one it predicts.
That is fine for constants such as "how fast do hitters age". Players, parks and teams are
only ever judged on what came before the game, as always.)

Use this to choose between ideas, and keep 2025-2026 for a rare final check: every look at
those makes them less of a test. Not covered: projected standings (season.py).
"""

import argparse
import contextlib
import io
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from sportsim.mlb import backtest as bt, db, defense, fatigue, projections as proj, weather
from sportsim.mlb.sim import setup

SEASONS = (2021, 2022, 2023, 2024)
WEATHER_SEASONS = range(2018, 2023)
SAVED = db.DATA_DIR / "crossval"
NEEDED = ("games", "actives", "workloads", "positions", "team_games", "weather", "form", "fielding", "pitch_quality", "minors")

# constant -> where the model reads it
PLACES = {"PARAMS": proj, "SPREAD": proj, "LEVEL": setup, "RECENT": fatigue, "BASE_CHANCE": fatigue, "EFFECTS": weather}


@contextlib.contextmanager
def using(c: dict):
    """Run the model with these constants instead of the usual ones. Anything not in `c` stays."""
    swap = [(PLACES[k], k, v) for k, v in c.items() if k in PLACES]
    if "pitch" in c:
        swap.append((proj, "pitch_weights", lambda: c["pitch"]))
    if "form" in c:
        swap.append((proj, "form_weights", lambda group: c["form"][group]))
    if "minors" in c:
        swap.append((proj, "minor_weights", lambda group: c["minors"][group]))
    if "defense" in c:
        swap.append((defense, "PARAMS", c["defense"]))
    old = [(place, name, getattr(place, name)) for place, name, _ in swap]
    try:
        for place, name, value in swap:
            setattr(place, name, value)
        defense.rates.cache_clear()
        yield
    finally:
        for place, name, value in old:
            setattr(place, name, value)
        defense.rates.cache_clear()


def fit(held_out: int) -> dict:
    """Every constant the game predictions use, from the other seasons. Same order as `backtest tune`."""
    train = [s for s in SEASONS if s != held_out]
    c = {}
    steps = (
        ("PARAMS", lambda: bt.tune(train)),
        ("minors", lambda: {g: bt.fit_minors(g, train) for g in ("hitting", "pitching")}),
        ("pitch", lambda: bt.fit_pitch_weights(train)),
        ("form", lambda: {g: bt.fit_form(g, train) for g in ("hitting", "pitching")}),
        ("SPREAD", lambda: bt.fit_spread(train)),
        ("EFFECTS", lambda: bt.fit_weather([s for s in WEATHER_SEASONS if s != held_out])[0]),
        ("defense", lambda: bt.fit_defense(train)),
        ("fatigue", lambda: bt.fit_fatigue(train)),
        ("LEVEL", lambda: bt.fit_level(train, parallel=False)),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        for name, step in steps:
            with using(c):
                value = step()
            if name == "fatigue":
                c["RECENT"], _, c["BASE_CHANCE"] = value
            else:
                c[name] = value
    return c


def _predict(job) -> pd.DataFrame:
    season, c, features, sims = job
    with using(c):
        return bt.predict(season, features, sims)


def add_rivals(pred: pd.DataFrame) -> pd.DataFrame:
    """Elo, home win rate, and sim + Elo with its stretch also taken from the other seasons."""
    pred = bt.add_rivals(pred)
    z = (np.log(pred["p_home"] / (1 - pred["p_home"])) + np.log(pred["elo"] / (1 - pred["elo"]))) / 2
    average = 1 / (1 + np.exp(-z))
    for s in pred["season"].unique():
        this, rest = pred["season"] == s, pred["season"] != s
        stretch = bt.calibration_slope(average[rest].to_numpy(), pred.loc[rest, "home_win"].to_numpy(float))
        pred.loc[this, "blend"] = 1 / (1 + np.exp(-stretch * z[this]))
    return pred


def gain_text(better: pd.Series, worse: pd.Series, pred: pd.DataFrame) -> str:
    y = pred["home_win"].to_numpy(float)
    gain, lo, hi = (1000 * v for v in bt.gain_range(bt.log_loss(better, y), bt.log_loss(worse, y), pred["date"]))
    return f"{gain:+.1f} ({lo:+.1f} to {hi:+.1f})"


def report(pred: pd.DataFrame):
    print(f"{len(pred)} games; each season predicted by a model fitted on the other three\n")
    print(bt.score_table(pred, {"sim + Elo": "blend", "sim": "p_home", "Elo": "elo", "home team": "home team"}).round(4).to_string())
    print("\nGain in log loss x1000, with 95% range:")
    for name, a, b in (("sim over home team", "p_home", "home team"), ("sim over Elo", "p_home", "elo"), ("sim + Elo over Elo", "blend", "elo")):
        print(f"  {name:20} {gain_text(pred[a], pred[b], pred)}")
    print("\nBy season:")
    rows = {}
    for s, d in pred.groupby("season"):
        y = d["home_win"].to_numpy(float)
        rows[s] = {"games": len(d), **{n: round(bt.log_loss(d[c], y).mean(), 4) for n, c in (("sim + Elo", "blend"), ("sim", "p_home"), ("Elo", "elo"))},
                   "slope, sim": round(bt.calibration_slope(d["p_home"].to_numpy(), y), 2),
                   "sim runs": round(d["runs"].mean(), 2), "real runs": round(d["actual_runs"].mean(), 2),
                   "runs corr": round(d["runs"].corr(d["actual_runs"]), 3)}
    print(pd.DataFrame(rows).T.astype({"games": int}).to_string())
    y = pred["home_win"].to_numpy(float)
    print("\nCalibration slope (1 is right, below 1 overconfident): "
          + ", ".join(f"{n} {bt.calibration_slope(pred[c].to_numpy(), y):.2f}" for n, c in (("sim", "p_home"), ("sim + Elo", "blend"))))


def compare(new: pd.DataFrame, old: pd.DataFrame, name: str):
    old = old.set_index("game_pk")
    both = new[new["game_pk"].isin(old.index)]
    old = old.loc[both["game_pk"]].reset_index()
    both = both.reset_index(drop=True)
    print(f"\nThis model over '{name}', {len(both)} games, gain in log loss x1000:")
    for label, c in (("sim", "p_home"), ("sim + Elo", "blend")):
        print(f"  {label:10} {gain_text(both[c], old[c], both)}")


def check_data():
    missing = [f"{t} {s}" for t in NEEDED for s in SEASONS
               if not db.has_table(t) or not db.query(f"SELECT 1 FROM {t} WHERE season = ? LIMIT 1", (s,)).size]
    if missing:
        raise SystemExit(f"Missing: {', '.join(missing)}.\nRun these first:\n"
                         "  python -m sportsim.mlb.scrapers.mlbstats --years 9\n"
                         "  python -m sportsim.mlb.db build")


def main():
    ap = argparse.ArgumentParser(description="Score 2021-2024 with constants fitted on the other seasons")
    ap.add_argument("--sims", type=int, default=2000, help="simulations per game")
    ap.add_argument("--save", metavar="NAME", help="keep the predictions in data/crossval/NAME.csv")
    ap.add_argument("--against", metavar="NAME", help="compare with predictions saved earlier")
    ap.add_argument("--drop", action="store_true", help="also leave out each feature in turn")
    args = ap.parse_args()
    check_data()
    old = pd.read_csv(SAVED / f"{args.against}.csv") if args.against else None
    with ProcessPoolExecutor(len(SEASONS)) as pool:
        fits = dict(zip(SEASONS, pool.map(fit, SEASONS)))
        variants = [setup.FEATURES] + ([tuple(f for f in setup.FEATURES if f != out) for out in setup.FEATURES] if args.drop else [])
        preds = list(pool.map(_predict, [(s, fits[s], v, args.sims) for v in variants for s in SEASONS]))
    groups = [add_rivals(pd.concat(preds[i:i + len(SEASONS)], ignore_index=True)) for i in range(0, len(preds), len(SEASONS))]
    full = groups[0]
    report(full)
    if args.drop:
        print("\nWhat each feature adds to the rest (gain in log loss x1000):")
        print(f"  {'':16} {'sim':24} sim + Elo")
        for name, d in zip(setup.FEATURES, groups[1:]):
            print(f"  {name:16} {gain_text(full['p_home'], d['p_home'], full):24} {gain_text(full['blend'], d['blend'], full)}")
    if old is not None:
        compare(full, old, args.against)
    if args.save:
        SAVED.mkdir(parents=True, exist_ok=True)
        full.to_csv(SAVED / f"{args.save}.csv", index=False)
        print(f"\nSaved as '{args.save}'")


if __name__ == "__main__":
    main()
