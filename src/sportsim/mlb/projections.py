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

 5. Pitchers only: adjust for pitch quality (velocity, whiffs, ground balls, ...) and for
    being a starter. Results allowed are mostly luck; these are mostly skill. Pitch quality
    comes from past seasons only, even during a season.

 6. During a season: adjust for form. A hitter whose results lag behind how hard he hits the
    ball is likely to improve, and the other way round. Same for pitchers, plus whether they
    throw harder or softer than in past seasons.

 7. Pitchers: pull every rate a little toward the league's (SPREAD). The steps above, one on
    top of the other, make good and bad pitchers look further apart than they turn out to be.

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
PITCH_WEIGHTS_FILE = Path(__file__).with_name("pitch_weights.csv")
FORM_WEIGHTS_FILE = Path(__file__).with_name("form_weights.csv")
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

# How much of a pitcher's distance from the league rate (in logs) to keep, per outcome. Hitters come out right as they are.
SPREAD = np.array([0.92, 0.91, 0.93, 0.81, 0.82, 1.05, 0.9])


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
        "parks": parks.fill_sides(db.query("SELECT * FROM park_factors", db_path=db_path)),
        "hands": db.query("SELECT season, mlb_id, bats, throws FROM people", db_path=db_path).drop_duplicates(["season", "mlb_id"]),
        "pitches": (db.query("SELECT * FROM pitch_quality", db_path=db_path)
                    if db.has_table("pitch_quality", db_path) else None),
        "form": db.query("SELECT * FROM form", db_path=db_path) if db.has_table("form", db_path) else None,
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
    pf = pf.reindex(s["team_id"]).fillna(1.0)
    hands = t["hands"][t["hands"]["season"] == season].set_index("mlb_id").reindex(s["mlb_id"])
    left = hands["bats"].map(parks.BATS_LEFT) if group == "hitting" else hands["throws"].map(parks.FACES_LEFT)
    effect = parks.for_side((pf[parks.PF_LEFT].to_numpy(float), pf[parks.PF_RIGHT].to_numpy(float)), left.fillna(parks.AVERAGE_LEFT))
    effect = pd.DataFrame(effect, index=s.index, columns=parks.PF_COLS)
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


def project(group: str, season: int, as_of: str = None, ids=None, db_path: Path = None, params: dict = None,
            pitch_quality: bool = True, form: bool = True, spread: bool = True) -> pd.DataFrame:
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
    if group == "pitching" and pitch_quality:
        z = pitch_features(ids, season, db_path)
        if z is not None:
            out *= np.exp(z[PITCH_FEATURES].to_numpy() @ pitch_weights().loc[EVENTS, PITCH_FEATURES].to_numpy().T)
    if form and as_of:
        z = form_features(group, ids, season, as_of, db_path)
        if z is not None:
            out *= np.exp(z.to_numpy() @ form_weights(group).loc[EVENTS, z.columns].to_numpy().T)
    if group == "pitching" and spread and params is PARAMS[group]:
        league = league_now(hist)[EVENTS].to_numpy(float)
        out = league * (out / league) ** SPREAD
    out["p_out"] = 1 - out.sum(axis=1)
    return out[RATE_COLS]


# --------------------------------------------------------------------------- #
# Pitch quality
# --------------------------------------------------------------------------- #
# Batters faced of league average mixed in: velocity is known almost at once, contact
# quality takes most of a season. Rough values, not tuned.
PITCH_K = {"whiff": 60, "zone_whiff": 100, "chase": 100, "first_strike": 150, "edge": 200, "velocity": 15,
           "ground_ball": 100, "fly_ball": 100, "exit_velocity": 300, "barrel": 400, "contact_quality": 500}
PITCH_DECAY = 0.6
PITCH_FEATURES = [*PITCH_K, "starter"]
AVG_START_SHARE = 0.3


@lru_cache(maxsize=1)
def pitch_weights() -> pd.DataFrame:
    """[outcome, feature]: change in log rate per standard deviation. Written by `backtest tune`."""
    return pd.read_csv(PITCH_WEIGHTS_FILE, index_col="outcome")


def pitch_features(ids: pd.Index, season: int, db_path: Path = None):
    """
    Each pitcher's pitch quality over the 3 seasons before `season`, in standard deviations
    from that season's average (0 for anyone unknown), plus his share of games started.
    None if pitch_quality isn't loaded.
    """
    t = _tables(db_path)
    if t["pitches"] is None:
        return None
    out = pd.DataFrame(index=ids)
    seasons = {b: d.set_index("mlb_id") for b in range(1, YEARS_BACK + 1)
               if len(d := t["pitches"][t["pitches"]["season"] == season - b])}
    if not seasons:
        return None
    for f, k in PITCH_K.items():
        total, n = np.zeros(len(ids)), np.zeros(len(ids))
        for back, d in seasons.items():
            d = d[d[f].notna() & (d["pa"] > 0)]
            mean = np.average(d[f], weights=d["pa"])
            sd = np.sqrt(np.average((d[f] - mean) ** 2, weights=d["pa"]))
            w = d["pa"] * PITCH_DECAY ** (back - 1)
            total += ((d[f] - mean) / sd * w).reindex(ids).fillna(0).to_numpy()
            n += w.reindex(ids).fillna(0).to_numpy()
        out[f] = total / (n + k)
    s = t["stats"]
    s = s[(s["grp"] == "pitching") & (s["as_of"] == "final") & s["season"].between(season - 2, season - 1)]
    g = s.groupby("mlb_id")[["g", "gs"]].sum()
    out["starter"] = (g["gs"] / g["g"]).reindex(ids).fillna(AVG_START_SHARE) - AVG_START_SHARE
    return out


# --------------------------------------------------------------------------- #
# Form: this season so far
# --------------------------------------------------------------------------- #
LUCK_K = 300                         # PA of "results match contact" mixed in. Rough, not tuned
FORM_K = {"exit_velocity": ("bip", 40), "solid_speed": ("bip", 40), "whiff": ("pa", 60)}
FORM_FEATURES = {"hitting": ["luck", *FORM_K], "pitching": ["luck", *FORM_K, "speed_change"]}


@lru_cache(maxsize=2)
def form_weights(group: str) -> pd.DataFrame:
    """[outcome, feature]: change in log rate per unit of form_features. Written by `backtest tune`."""
    w = pd.read_csv(FORM_WEIGHTS_FILE)
    return w[w["grp"] == group].set_index("outcome")


def _standard(value: pd.Series, n: pd.Series, k: float) -> pd.Series:
    """Standard deviations from the n-weighted average, pulled toward 0 in small samples."""
    n = n.where(value.notna(), 0).fillna(0)
    v = value.fillna(0)
    mean = np.average(v, weights=n)
    return (v - mean) / np.sqrt(np.average((v - mean) ** 2, weights=n)) * n / (n + k)


def form_features(group: str, ids: pd.Index, season: int, as_of: str, db_path: Path = None):
    """
    What this season's contact says beyond its results, up to `as_of` (0 for anyone unknown):
    luck          expected minus actual wOBA, in units of 0.1 (positive = better than results show)
    exit_velocity, solid_speed, whiff   in standard deviations
    speed_change  pitchers: this season's pitch speed against the last three seasons'
    None if form isn't loaded for that date.
    """
    t = _tables(db_path)["form"]
    if t is None:
        return None
    d = t[(t["grp"] == group) & (t["season"] == season) & (t["as_of"] == as_of) & (t["pa"] > 0)].set_index("mlb_id")
    if d.empty:
        return None
    gap = (d["xwoba"] - d["woba"]).fillna(0)
    out = pd.DataFrame({"luck": 10 * (gap - np.average(gap, weights=d["pa"])) * d["pa"] / (d["pa"] + LUCK_K)})
    for f, (n, k) in FORM_K.items():
        out[f] = _standard(d[f], d[n], k)
    if group == "pitching":
        out["speed_change"] = _standard(d["velocity"], d["pa"], PITCH_K["velocity"])
    out -= np.average(out, weights=d["pa"], axis=0)            # average form changes nothing league-wide
    out = out.reindex(ids)
    if group == "pitching":                                    # only means something with a past to compare
        past = pitch_features(ids, season, db_path)
        past = past["velocity"].replace(0, np.nan) if past is not None else np.nan
        out["speed_change"] -= past
    return out[FORM_FEATURES[group]].fillna(0)
