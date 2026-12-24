"""
Projections: what each player is expected to do NEXT, using only what was known on a date.

    player_stats (3 past seasons + this season so far)  ──►  p_so ... p_out per player

ratings.py describes one season. This predicts, which is what a simulator needs. For each
outcome, per player:

 1. Take the last 3 seasons plus the current one up to `as_of`, in average-park terms and
    relative to that season's league average.
 2. Count older seasons less: weight = decay ^ (years ago).
 3. Adjust for age: young hitters keep improving, older ones decline.
 4. Mix in k PA of a prior. For players with a track record the prior is league average.
    For newcomers it is how newcomers really perform, which is worse than average.

decay, k and the newcomer prior differ by outcome and were fitted on 2021-2024 with
`python -m sportsim.mlb.backtest tune`; 2025 and 2026 were kept aside for testing.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db, parks
from sportsim.mlb.ratings import OUTCOMES, RATE_COLS, batting_outcomes

EVENTS = OUTCOMES[:-1]               # everything but "out", which is whatever is left
YEARS_BACK = 3
NEWCOMER_PA = 600                    # with this much (weighted) history the newcomer prior is gone

# outcome: (decay, k, newcomer rate relative to league, change per year of age)
PARAMS = {
    "hitting": {
        "so": (0.6, 40, 1.143, 0.0081),
        "bb": (0.7, 130, 0.942, -0.0018),
        "hbp": (0.8, 200, 0.992, 0.0031),
        "1b": (0.7, 200, 0.979, -0.0031),
        "2b": (0.8, 1500, 0.945, -0.004),
        "3b": (1.0, 700, 1.153, -0.0329),
        "hr": (0.9, 200, 0.826, -0.012),
    },
    "pitching": {
        "so": (0.5, 60, 0.953, -0.0061),
        "bb": (0.7, 130, 1.105, 0.0034),
        "hbp": (1.0, 450, 1.077, 0.0019),
        "1b": (0.8, 450, 1.0, 0.002),
        "2b": (0.8, 1000, 1.034, 0.0023),
        "3b": (0.9, 8000, 1.024, -0.0021),
        "hr": (1.0, 1000, 1.077, 0.0052),
    },
}


@lru_cache(maxsize=4)
def _tables(db_path) -> dict:
    # Leave out pitchers batting (pre-2022 NL) and position players pitching: neither says
    # anything about real hitters and pitchers, and they distort league and newcomer rates.
    stats = db.query("""
        SELECT s.* FROM player_stats s LEFT JOIN people p USING (season, mlb_id)
        WHERE s.pa > 0 AND CASE WHEN s.grp = 'hitting' THEN COALESCE(p.position, '') <> 'P'
                                ELSE COALESCE(p.position, 'P') IN ('P', 'TWP') END""", db_path=db_path)
    return {
        "stats": stats,
        "parks": db.query("SELECT * FROM park_factors", db_path=db_path),
        "born": pd.to_datetime(db.query("SELECT mlb_id, MAX(birth_date) AS d FROM people GROUP BY mlb_id",
                                        db_path=db_path).set_index("mlb_id")["d"]).dt.year,
    }


def clear_cache():
    """Call after rebuilding the database within one Python session."""
    _tables.cache_clear()
    neutral_counts.cache_clear()


@lru_cache(maxsize=256)
def neutral_counts(group: str, season: int, as_of: str = "final", db_path: Path = None):
    """(park-neutral outcome counts indexed by mlb_id, league rates) or None if not loaded."""
    t = _tables(db_path)
    s = t["stats"]
    s = s[(s["grp"] == group) & (s["season"] == season) & (s["as_of"] == as_of)]
    if s.empty:
        return None
    # During a season its own factors aren't known yet, so use last season's
    pf_season = season if as_of == "final" else season - 1
    pf = t["parks"][t["parks"]["season"] == pf_season].set_index("team_id")
    counts = batting_outcomes(s)
    league = counts[OUTCOMES].sum() / counts["pa"].sum()
    # Traded players count under their last team: a small approximation
    effect = pf.reindex(s["team_id"])[parks.PF_COLS].fillna(1.0).set_axis(s.index)
    counts = parks.neutralize(counts, (1 + effect) / 2, "pa").set_index(s["mlb_id"])
    return counts, league


def history(group: str, season: int, as_of: str = None, db_path: Path = None) -> list:
    """[(years ago, counts, league rates)], newest first. as_of=None means before the season."""
    out = []
    if as_of:
        now = neutral_counts(group, season, as_of, db_path)
        if now:
            out.append((0, *now))
    for back in range(1, YEARS_BACK + 1):
        past = neutral_counts(group, season - back, "final", db_path)
        if past:
            out.append((back, *past))
    if not out:
        raise ValueError(f"No player_stats before {as_of or season}. Run: python -m sportsim.mlb.scrapers.mlbstats")
    return out


def league_now(hist: list) -> pd.Series:
    """League rates to project into: the current season if there is one, else the last."""
    return hist[0][2]


def years_from_peak(ids: pd.Index, season: int, db_path: Path = None) -> np.ndarray:
    """Age minus 28, held flat outside 21-40. Unknown ages count as 28."""
    age = season - _tables(db_path)["born"].reindex(ids)
    return (age.clip(21, 40) - 28).fillna(0).to_numpy()


def project_outcome(hist: list, ids: pd.Index, outcome: str, decay: float, k: float, newcomer: float,
                    aging: float = 0.0, age: np.ndarray = 0) -> np.ndarray:
    league = league_now(hist)[outcome]
    x = np.zeros(len(ids))
    n = np.zeros(len(ids))
    for years_ago, counts, lg in hist:
        c = counts.reindex(ids)
        w = decay ** years_ago
        x += w * c[outcome].fillna(0).to_numpy() * league / lg[outcome]
        n += w * c["pa"].fillna(0).to_numpy()
    prior = league * (1 + (newcomer - 1) * np.clip(1 - n / NEWCOMER_PA, 0, 1))
    return (x + k * prior) / (n + k) * np.exp(aging * age)


def project(group: str, season: int, as_of: str = None, ids=None, db_path: Path = None, params: dict = None) -> pd.DataFrame:
    """
    Park-neutral projected rates (p_so ... p_out), indexed by mlb_id.
    group: "hitting" or "pitching". as_of: a snapshot date such as "2026-06-01".
    ids: players to project; anyone without history gets the newcomer projection.
    """
    params = params or PARAMS[group]
    hist = history(group, season, as_of, db_path)
    if ids is None:
        ids = sorted(set().union(*(h[1].index for h in hist)))
    ids = pd.Index(ids, name="mlb_id")
    age = years_from_peak(ids, season, db_path)
    out = pd.DataFrame({f"p_{o}": project_outcome(hist, ids, o, *params[o], age) for o in EVENTS}, index=ids)
    out["p_out"] = 1 - out.sum(axis=1)
    return out[RATE_COLS]
