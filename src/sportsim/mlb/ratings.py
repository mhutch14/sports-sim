"""
Turn season totals into per-plate-appearance outcome rates (Phase 3 of the roadmap).

    batting_totals / pitching_totals  ──►  league_rates, batting_ratings, pitching_ratings

Every plate appearance ends in exactly one of eight outcomes:

    so    strikeout
    bb    walk (Baseball-Reference's BB already includes intentional walks)
    hbp   hit by pitch
    1b    single
    2b    double
    3b    triple
    hr    home run
    out   ball in play that isn't a hit (groundouts, flyouts, sac flies and bunts,
          reaching on an error, ...)

A player's rating is the chance of each outcome, stored as columns p_so ... p_out.
They always add up to 1, so the sim engine can roll one random number per plate
appearance and look up the result.

Small samples are pulled toward league average ("regressed"):

    rate = (player's count + k × league rate) / (player's PA + k)

k is how many PA of league-average performance get mixed in. Each outcome has its own k,
because some skills show up fast (strikeouts: ~60 PA) and some are mostly noise for a long
time (doubles and triples: ~1,600 PA). The numbers below are approximate stabilization
points from published reliability research (Russell Carleton) and are meant to be tuned.
A 650-PA regular keeps most of his own numbers; a 20-PA call-up is mostly league average.

Park effects are divided out first (see parks.py), so ratings describe the player in an
average park. `park_adjusted` is 0 if no park factors were available for the season.

Pitchers: Baseball-Reference's standard pitching table has hits and home runs allowed but
not doubles or triples. So a pitcher's non-HR hits are rated as one group, then split into
singles / doubles / triples using the league's mix for that season.

Usage (from the repo root, after `python -m sportsim.mlb.db build`):
    python -m sportsim.mlb.ratings build                 # every season in the database
    python -m sportsim.mlb.ratings build --season 2026
    python -m sportsim.mlb.db query "SELECT name, pa, p_hr, p_so FROM batting_ratings ORDER BY p_hr DESC LIMIT 10"

From Python:
    from sportsim.mlb import ratings
    ratings.build_season(2026)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from sportsim.mlb import db, parks

OUTCOMES = ["so", "bb", "hbp", "1b", "2b", "3b", "hr", "out"]
RATE_COLS = [f"p_{o}" for o in OUTCOMES]

# PA of league average mixed into each batter's rates
BATTER_K = {"so": 60, "bb": 120, "hbp": 240, "1b": 290, "2b": 1610, "3b": 1610, "hr": 170}
# Batters faced of league average mixed into each pitcher's rates ("hit" = non-HR hits)
PITCHER_K = {"so": 70, "bb": 170, "hbp": 640, "hit": 670, "hr": 1320}


# --------------------------------------------------------------------------- #
# Counting outcomes
# --------------------------------------------------------------------------- #
def _num(df: pd.DataFrame, col: str) -> pd.Series:
    """A numeric column, or zeros if the scrape didn't include it."""
    if col not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)


def batting_outcomes(bt: pd.DataFrame) -> pd.DataFrame:
    """Counts of each outcome per batter. Columns: pa + one per OUTCOMES."""
    pa, h = _num(bt, "pa"), _num(bt, "h")
    d, t, hr = _num(bt, "doubles"), _num(bt, "triples"), _num(bt, "hr")
    out = pd.DataFrame({
        "pa": pa,
        "so": _num(bt, "so"),
        "bb": _num(bt, "bb"),
        "hbp": _num(bt, "hbp"),
        "1b": (h - d - t - hr).clip(lower=0),
        "2b": d,
        "3b": t,
        "hr": hr,
    }, index=bt.index)
    out["out"] = (pa - out[OUTCOMES[:-1]].sum(axis=1)).clip(lower=0)
    return out


def pitching_outcomes(pt: pd.DataFrame) -> pd.DataFrame:
    """Counts per pitcher. Columns: bf, so, bb, hbp, hit (non-HR hits), hr, out."""
    h, hr = _num(pt, "h"), _num(pt, "hr")
    so, bb, hbp = _num(pt, "so"), _num(pt, "bb"), _num(pt, "hbp")
    bf = _num(pt, "bf")
    if "bf" not in pt.columns or (bf == 0).all():
        # No batters-faced column: estimate it (misses errors, sacrifices, interference)
        outs = _num(pt, "outs") if "outs" in pt.columns else pt.get("ip", pd.Series(0, index=pt.index)).apply(db.ip_to_outs)
        bf = outs + h + bb + hbp
    out = pd.DataFrame({"bf": bf, "so": so, "bb": bb, "hbp": hbp,
                        "hit": (h - hr).clip(lower=0), "hr": hr}, index=pt.index)
    out["out"] = (bf - out[["so", "bb", "hbp", "hit", "hr"]].sum(axis=1)).clip(lower=0)
    return out


# --------------------------------------------------------------------------- #
# League average and regression
# --------------------------------------------------------------------------- #
def league_rates(bt: pd.DataFrame) -> dict:
    """League-wide chance of each outcome per PA, from every batter's totals."""
    counts = batting_outcomes(bt)
    total = counts["pa"].sum()
    if total <= 0:
        raise ValueError("No plate appearances in batting_totals - is the season loaded?")
    rates = {o: counts[o].sum() / total for o in OUTCOMES}
    rates["out"] = 1 - sum(rates[o] for o in OUTCOMES[:-1])
    return rates


def _regress(count: pd.Series, n: pd.Series, league: float, k: float) -> pd.Series:
    return (count + k * league) / (n + k)


def _finish(rates: pd.DataFrame) -> pd.DataFrame:
    """Out = whatever is left, so every row adds up to exactly 1."""
    rates["out"] = (1 - rates[OUTCOMES[:-1]].sum(axis=1)).clip(lower=0)
    rates = rates[OUTCOMES].div(rates[OUTCOMES].sum(axis=1), axis=0)
    return rates.rename(columns=dict(zip(OUTCOMES, RATE_COLS)))


def _exposures(totals: pd.DataFrame, exposure: pd.DataFrame, league: dict) -> pd.DataFrame:
    """Line the per-player park exposures up with `totals`; players without one get 1.0."""
    e = exposure.reindex(totals["player_id"]).fillna(1.0).set_axis(totals.index)
    hits = ("1b", "2b", "3b")
    total = sum(league[o] for o in hits)
    e["pf_hit"] = sum(e[f"pf_{o}"] * league[o] for o in hits) / total if total else 1.0
    return e


def batter_rates(bt: pd.DataFrame, league: dict, k: dict = None, exposure: pd.DataFrame = None) -> pd.DataFrame:
    k = {**BATTER_K, **(k or {})}
    c = batting_outcomes(bt)
    if exposure is not None:
        c = parks.neutralize(c, _exposures(bt, exposure, league), "pa")
    rates = pd.DataFrame({o: _regress(c[o], c["pa"], league[o], k[o]) for o in OUTCOMES[:-1]}, index=bt.index)
    return _finish(rates)


def pitcher_rates(pt: pd.DataFrame, league: dict, k: dict = None, exposure: pd.DataFrame = None) -> pd.DataFrame:
    k = {**PITCHER_K, **(k or {})}
    c = pitching_outcomes(pt)
    if exposure is not None:
        c = parks.neutralize(c, _exposures(pt, exposure, league), "bf")
    lg_hit = league["1b"] + league["2b"] + league["3b"]
    rates = pd.DataFrame({
        "so": _regress(c["so"], c["bf"], league["so"], k["so"]),
        "bb": _regress(c["bb"], c["bf"], league["bb"], k["bb"]),
        "hbp": _regress(c["hbp"], c["bf"], league["hbp"], k["hbp"]),
        "hr": _regress(c["hr"], c["bf"], league["hr"], k["hr"]),
    }, index=pt.index)
    hit = _regress(c["hit"], c["bf"], lg_hit, k["hit"])
    for o in ("1b", "2b", "3b"):
        rates[o] = hit * (league[o] / lg_hit if lg_hit else 0)
    return _finish(rates)


# --------------------------------------------------------------------------- #
# Building the tables
# --------------------------------------------------------------------------- #
def _keep(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True)


def ratings_for_season(bt: pd.DataFrame, pt: pd.DataFrame,
                       bat_exposure: pd.DataFrame = None, pit_exposure: pd.DataFrame = None) -> dict:
    """
    {table name: DataFrame} for one season's batting_totals and pitching_totals.
    The exposures come from parks.exposure(); without them ratings are not park-adjusted.
    """
    league = league_rates(bt)
    season = int(bt["season"].iloc[0])

    lg = pd.DataFrame([{"season": season, "pa": batting_outcomes(bt)["pa"].sum(),
                        **{f"p_{o}": league[o] for o in OUTCOMES}}])

    bat = _keep(bt, ["season", "player_id", "name", "teams", "bats"])
    bat["pa"] = batting_outcomes(bt)["pa"].astype(int).values
    bat["park_adjusted"] = int(bat_exposure is not None)
    bat = pd.concat([bat, batter_rates(bt, league, exposure=bat_exposure).reset_index(drop=True)], axis=1)

    tables = {"league_rates": lg, "batting_ratings": bat}
    if pt is not None and not pt.empty:
        pit = _keep(pt, ["season", "player_id", "name", "teams", "throws"])
        pit["bf"] = pitching_outcomes(pt)["bf"].astype(int).values
        pit["park_adjusted"] = int(pit_exposure is not None)
        tables["pitching_ratings"] = pd.concat([pit, pitcher_rates(pt, league, exposure=pit_exposure).reset_index(drop=True)], axis=1)
    return tables


def _season_exposure(table: str, n_col: str, season: int, factors: pd.DataFrame, db_path: Path = None):
    """Park exposure per player from the per-team rows, or None if it can't be worked out."""
    if factors.empty or not db.has_table(table, db_path):
        return None
    rows = db.query(f"SELECT * FROM {table} WHERE season = ?", (season,), db_path=db_path)
    if rows.empty:
        return None
    if n_col not in rows.columns:            # no batters-faced column: weight stints by innings
        rows[n_col] = rows["ip"].apply(db.ip_to_outs)
    unknown = set(rows["team"]) - set(factors["team"])
    if unknown:
        raise ValueError(f"No park factor for team(s) {sorted(unknown)} in {season}. "
                         f"Check TO_BREF in scrapers/mlbstats.py")
    return parks.exposure(rows, factors, n_col)


def build_season(season: int, db_path: Path = None) -> dict:
    """Read one season's totals from the database, write its rating tables. Returns {table: rows}."""
    bt = db.query("SELECT * FROM batting_totals WHERE season = ?", (season,), db_path=db_path)
    if bt.empty:
        raise ValueError(f"No batting_totals for {season}. Run: python -m sportsim.mlb.db build --season {season}")
    try:
        pt = db.query("SELECT * FROM pitching_totals WHERE season = ?", (season,), db_path=db_path)
    except Exception:
        pt = pd.DataFrame()

    factors = parks.load_factors(season, db_path)
    tables = ratings_for_season(bt, pt,
                                _season_exposure("batting", "pa", season, factors, db_path),
                                _season_exposure("pitching", "bf", season, factors, db_path))
    with db.connect(db_path) as con:
        counts = {name: db.write_season(con, name, df, season) for name, df in tables.items()}
        db.create_indexes(con)
    return counts


def seasons_in_db(db_path: Path = None) -> list:
    try:
        return db.query("SELECT DISTINCT season FROM batting_totals ORDER BY season", db_path=db_path)["season"].tolist()
    except Exception:
        return []


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Build per-plate-appearance outcome ratings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write league_rates, batting_ratings, pitching_ratings")
    b.add_argument("--season", type=int, help="only this season (default: every season in the database)")
    args = ap.parse_args()

    if args.cmd == "build":
        seasons = [args.season] if args.season else seasons_in_db()
        if not seasons:
            sys.exit("No seasons in the database. Run: python -m sportsim.mlb.db build")
        for s in seasons:
            counts = build_season(s)
            print(f"{s}: " + ", ".join(f"{t}={n}" for t, n in counts.items()))


if __name__ == "__main__":
    main()
