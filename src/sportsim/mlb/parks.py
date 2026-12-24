"""
Park factors: how much each ballpark raises or lowers every plate-appearance outcome.

    park_splits (home/road counts)  ──►  park_factors (pf_so, pf_bb, ... pf_hr, pf_runs)

1.00 is average; pf_hr = 1.15 means 15% more home runs per PA than in an average park.
These are FULL factors, for a game played in that park. (Some sites publish halved ones,
meant for adjusting a player's whole season.)

How a factor is made:
 1. Compare games at the park with the same team's road games, counting both teams, so a
    good or bad home team mostly cancels out.
 2. Road games never include the team's own park, so correct for that:
    PF = T×home / ((T-1)×road + home), T = number of teams.
 3. Pool up to 3 seasons, but only seasons in the same park with the same fences.
 4. Shrink toward 1.00 according to noise. For each outcome we measure how much the parks
    really differ, beyond what luck alone would produce. Rare outcomes and short histories
    are shrunk more.

They are used twice:
 * neutralize(): a player's season stats are ~half home games, so ratings divide his home
   park back out. Otherwise a Rockies hitter gets credit for Coors, and then gets it AGAIN
   when the sim plays a game there.
 * apply_park(): the sim multiplies neutral rates by the factors of the park being played in.

Usage (from the repo root):
    python -m sportsim.mlb.scrapers.mlbstats     # download home/road splits
    python -m sportsim.mlb.db build              # builds park factors, then ratings
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db

PARK_OUTCOMES = ["so", "bb", "hbp", "1b", "2b", "3b", "hr"]     # "out" is whatever is left
PF_COLS = [f"pf_{o}" for o in PARK_OUTCOMES]
MAX_YEARS = 3

# Same park, different fences: first season of the current dimensions.
# Older seasons are not pooled in. Add a line here when a team moves its walls.
# Keyed by venue_id because stadium names change with sponsors.
REMODELED = {
    2: 2025,     # Camden Yards: left field wall brought back in
    7: 2026,     # Kauffman Stadium: corners and alleys in, walls lowered
}


def usable_splits(splits: pd.DataFrame, season: int, before: bool = False) -> pd.DataFrame:
    """
    Rows that describe the parks in use in `season`: same venue, same fences, last 3 years.
    before=True leaves out `season` itself: what was known on opening day.
    """
    now = splits[splits["season"] == season]
    last = season - 1 if before else season
    recent = splits[splits["season"].between(last - MAX_YEARS + 1, last)
                    & splits["venue_id"].isin(now["venue_id"])]
    since = recent["venue_id"].map(REMODELED).fillna(0)
    # A remodel only matters once it has happened (2025 factors may use the old Kauffman)
    since = since.where(since <= season, 0)
    return recent[recent["season"] >= since]


def _shrunk_factor(home_n, home_x, road_n, road_x, n_teams: int, dispersion=1.0) -> pd.Series:
    """Factor from counts x in n chances, shrunk toward 1 by measured noise (empirical Bayes)."""
    home, road = home_x / home_n, road_x / road_n
    raw = n_teams * home / ((n_teams - 1) * road + home)
    log_pf = np.log(raw.where(raw > 0, 1.0))
    # +0.5 keeps a park with zero triples from dividing by zero
    noise = dispersion * (1 / (home_x + 0.5) + 1 / (road_x + 0.5))
    real = max(0.0, log_pf.var(ddof=1) - noise.mean()) if len(log_pf) > 1 else 0.0
    center = log_pf.mean()
    return np.exp((log_pf - center) * real / (real + noise))


def park_factors(splits: pd.DataFrame, season: int, before: bool = False) -> pd.DataFrame:
    """
    One row per team for `season`. `splits` may hold many seasons.
    With before=True (see usable_splits), parks with no history are left out.
    """
    use = usable_splits(splits, season, before).copy()
    use["1b"] = use["h"] - use["doubles"] - use["triples"] - use["hr"]
    use = use.rename(columns={"doubles": "2b", "triples": "3b"})
    counts = ["g", "pa", "r", *PARK_OUTCOMES]
    pooled = use.groupby(["venue_id", "split"])[counts].sum().unstack("split")

    teams = splits[(splits["season"] == season) & (splits["split"] == "home")]
    teams = teams[teams["venue_id"].isin(use["venue_id"])]
    out = teams[["season", "team_id", "team", "venue_id", "venue"]].sort_values("team").reset_index(drop=True)
    pooled = pooled.loc[out["venue_id"]].reset_index(drop=True)
    years = use.groupby("venue_id")["season"].nunique()
    out["years"] = out["venue_id"].map(years)

    def factor(stat, per, dispersion=1.0):
        return _shrunk_factor(pooled[(per, "home")], pooled[(stat, "home")],
                              pooled[(per, "away")], pooled[(stat, "away")], len(out), dispersion)

    for o in PARK_OUTCOMES:
        out[f"pf_{o}"] = factor(o, "pa")
    # Runs come in bunches, so their noise is about twice that of independent events.
    # For information only: the sim gets runs from the outcomes above.
    out["pf_runs"] = factor("r", "g", dispersion=2.0)
    return out


# --------------------------------------------------------------------------- #
# Using the factors
# --------------------------------------------------------------------------- #
def exposure(by_team: pd.DataFrame, factors: pd.DataFrame, n_col: str) -> pd.DataFrame:
    """
    The average park effect in each player's season stats: half his PA in his home park,
    half in average parks. Traded players are weighted by `n_col` (pa or bf) per team.
    Index: player_id. Columns: PF_COLS.
    """
    rows = by_team[by_team["player_id"].notna()].merge(factors[["team", *PF_COLS]], on="team", how="left")
    half = (1 + rows[PF_COLS].fillna(1.0)) / 2
    weight = pd.to_numeric(rows[n_col], errors="coerce").fillna(0).clip(lower=0) + 1e-9
    weighted = half.mul(weight, axis=0)
    total = weight.groupby(rows["player_id"]).sum()
    return weighted.groupby(rows["player_id"]).sum().div(total, axis=0)


def neutralize(counts: pd.DataFrame, exposures: pd.DataFrame, n_col: str) -> pd.DataFrame:
    """Outcome counts as they would look in average parks. Both frames share an index."""
    out = counts.astype(float).copy()
    if "hit" in out.columns:                 # pitchers: non-HR hits are one bucket, ~3/4 singles
        out["hit"] /= exposures["pf_hit"]
    for o in PARK_OUTCOMES:
        if o in out.columns:
            out[o] /= exposures[f"pf_{o}"]
    events = [c for c in out.columns if c not in (n_col, "out")]
    out["out"] = (out[n_col] - out[events].sum(axis=1)).clip(lower=0)
    return out


def apply_park(rates: dict, factors: dict) -> dict:
    """
    Neutral rates {'p_so': ..., 'p_out': ...} → rates in a given park.
    Any row of batting_ratings / pitching_ratings and of park_factors works.
    """
    out = {f"p_{o}": rates[f"p_{o}"] * factors[f"pf_{o}"] for o in PARK_OUTCOMES}
    total = sum(out.values())
    if total >= 1:                           # only possible with absurd inputs
        return {**{k: v / total for k, v in out.items()}, "p_out": 0.0}
    out["p_out"] = 1 - total
    return out


# --------------------------------------------------------------------------- #
def load_factors(season: int, db_path: Path = None) -> pd.DataFrame:
    """This season's park_factors, or an empty frame if they haven't been built."""
    if not db.has_table("park_factors", db_path):
        return pd.DataFrame()
    return db.query("SELECT * FROM park_factors WHERE season = ?", (season,), db_path=db_path)


def build_season(season: int, db_path: Path = None) -> dict:
    """Write one season's park_factors. Returns {} if its home/road splits aren't loaded."""
    if not db.has_table("park_splits", db_path):
        return {}
    splits = db.query("SELECT * FROM park_splits", db_path=db_path)
    if not (splits["season"] == season).any():
        return {}
    with db.connect(db_path) as con:
        n = db.write_season(con, "park_factors", park_factors(splits, season), season)
        db.create_indexes(con)
    return {"park_factors": n}
