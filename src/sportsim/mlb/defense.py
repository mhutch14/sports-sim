"""
Fielding and base-running: runs each lineup saves with the glove and adds on the bases.

    fielding + running (3 past seasons)  ──►  runs per game for a lineup  ──►  setup.py

Player values are Baseball Savant's runs, per out in the field (or per plate appearance for
running), relative to that season's average. Older seasons count less, and small samples are
mixed with k outs or PA of average play. Only seasons BEFORE the one being played are used.

  * glove     infielders' and outfielders' range, arms and double plays: fewer hits
  * framing   catchers turning balls into strikes: fewer walks, more strikeouts
  * catching  throws and blocks: slows the other team's runners
  * running   steals and extra bases taken: runners get further

Teams announce positions with the lineup, so past games use the real ones. For a hypothetical
game `positions` works them out from where each player has fielded before; the one left over
is the designated hitter.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db
from sportsim.mlb.ratings import OUTCOMES

YEARS_BACK = 3
# kind: (decay per year, k = outs or PA of average play mixed in), fitted by `backtest tune`
PARAMS = {"glove": (0.7, 2000), "framing": (0.4, 1200), "catching": (0.8, 2000), "running": (0.8, 200)}

OUTS_PER_GAME = 25                   # a starter's outs in the field: 27 less late substitutions
PA_PER_GAME = 38                     # team plate appearances
OUTS_PER_PA = 6.2                    # outs an everyday fielder plays per time he bats
CATCHER, DH = 0, 8                   # column of `positions` scores; columns 0-7 are positions 2-9
POSITION_COLUMN = {"C": 0, "1B": 1, "2B": 2, "3B": 3, "SS": 4, "LF": 5, "CF": 6, "RF": 7, "DH": 8}
FIELD_OUTS = [f"outs_{p}" for p in range(2, 10)]

RUN_VALUE = np.array([0, .69, .72, .88, 1.25, 1.58, 2.03, 0]) / 1.24      # runs above an out, per OUTCOMES
HITS = np.isin(OUTCOMES, ["1b", "2b", "3b"]).astype(float)
WALK, STRIKEOUT = OUTCOMES.index("bb"), OUTCOMES.index("so")


# ---- player values ------------------------------------------------------------- #
@lru_cache(maxsize=4)
def _tables(db_path) -> dict:
    """{kind: rows of season, mlb_id, runs, n}, runs relative to the season's average; {} if not loaded."""
    if not (db.has_table("fielding", db_path) and db.has_table("running", db_path)):
        return {}
    f = db.query("SELECT * FROM fielding", db_path=db_path)
    bat = db.query("SELECT season, mlb_id, pa FROM player_stats WHERE grp = 'hitting' AND as_of = 'final' AND pa > 0", db_path=db_path)
    run = bat.merge(db.query("SELECT season, mlb_id, runs FROM running", db_path=db_path), on=["season", "mlb_id"], how="left").fillna({"runs": 0})
    field = f[FIELD_OUTS[1:]].sum(axis=1)
    out = {"glove": f.assign(runs=f["glove"], n=field), "framing": f.assign(runs=f["framing"], n=f["outs_2"]),
           "catching": f.assign(runs=f["catching"], n=f["outs_2"]), "running": run.assign(n=run["pa"])}
    for kind, d in out.items():
        d = d.loc[d["n"] > 0, ["season", "mlb_id", "runs", "n"]]
        t = d.groupby("season")[["runs", "n"]].transform("sum")
        out[kind] = d.assign(runs=d["runs"] - t["runs"] / t["n"] * d["n"])
    out["outs"] = f[["season", "mlb_id", *FIELD_OUTS]]
    out["pa"] = bat
    return out


def clear_cache():
    """Call after rebuilding the database within one Python session."""
    for f in (_tables, rates, position_scores, positions, team_history):
        f.cache_clear()


def project(d: pd.DataFrame, season: int, decay: float, k: float) -> pd.Series:
    """Expected runs per out (or PA) in `season`, by mlb_id, from the 3 seasons before it."""
    d = d[d["season"].between(season - YEARS_BACK, season - 1)]
    w = decay ** (season - 1 - d["season"])
    t = pd.DataFrame({"runs": d["runs"] * w, "n": d["n"] * w}).groupby(d["mlb_id"]).sum()
    return t["runs"] / (t["n"] + k)


@lru_cache(maxsize=64)
def rates(kind: str, season: int, db_path: Path = None) -> dict:
    t = _tables(db_path)
    return project(t[kind], season, *PARAMS[kind]).to_dict() if t else {}


# ---- who fields where ------------------------------------------------------------ #
@lru_cache(maxsize=16)
def position_scores(season: int, db_path: Path = None) -> tuple:
    """({mlb_id: share of games at each position, then DH}, {mlb_id: listed position's column})."""
    listed = db.query("SELECT mlb_id, position FROM people WHERE season <= ? ORDER BY season", (season,), db_path=db_path)
    listed = {i: POSITION_COLUMN[p] for i, p in zip(listed["mlb_id"], listed["position"]) if p in POSITION_COLUMN}
    t = _tables(db_path)
    if not t:
        return {}, listed
    past = [x[x["season"].between(season - YEARS_BACK, season - 1)] for x in (t["outs"], t["pa"])]
    past = [x.mul(0.5 ** (season - 1 - x["season"]), axis=0).groupby(past[i]["mlb_id"]).sum() for i, x in enumerate(past)]
    outs, pa = past[0][FIELD_OUTS], past[1]["pa"]
    scores = {}
    for i, p in pa.items():
        row = np.zeros(9)
        if i in outs.index:
            row[:8] = outs.loc[i]
        row[DH] = max(0, OUTS_PER_PA * p - row.sum())
        if i in listed:
            row[listed[i]] += 300                              # a dozen games' worth of the listed position
        scores[i] = row / row.sum() if row.sum() else row
    return scores, listed


@lru_cache(maxsize=50000)
def positions(lineup: tuple, season: int, db_path: Path = None) -> tuple:
    """Column (0 = catcher ... 7 = right field, 8 = DH) for each of nine hitters: the best overall fit."""
    scores, listed = position_scores(season, db_path)
    fit = np.zeros((9, 9))
    for n, i in enumerate(lineup):
        if i in scores:
            fit[n] = scores[i]
        elif i in listed:
            fit[n, listed[i]] = 1
    best = {0: (0.0, ())}                                      # positions taken (bits) → best fit so far
    for row in fit.tolist():
        step = {}
        for taken, (total, picks) in best.items():
            for c in range(9):
                if not taken >> c & 1:
                    key, value = taken | 1 << c, total + row[c]
                    if key not in step or value > step[key][0]:
                        step[key] = (value, picks + (c,))
        best = step
    return best[511][1]


# ---- lineups ------------------------------------------------------------------------ #
def lineup_runs(lineup, season: int, db_path: Path = None, fielded: tuple = None) -> dict:
    """Runs per game a lineup is expected to save (glove, framing, catching) or add (running). `fielded`: known positions."""
    out = dict.fromkeys(PARAMS, 0.0)
    run = rates("running", season, db_path)
    out["running"] = sum(run.get(i, 0) for i in lineup) * PA_PER_GAME / 9
    if len(lineup) == 9:
        for i, c in zip(lineup, fielded or positions(tuple(lineup), season, db_path)):
            for kind in ("framing", "catching") if c == CATCHER else () if c == DH else ("glove",):
                out[kind] += rates(kind, season, db_path).get(i, 0) * OUTS_PER_GAME
    return out


# ---- what pitchers owe to their old teammates ------------------------------------------ #
@lru_cache(maxsize=16)
def team_history(season: int, db_path: Path = None) -> tuple:
    """
    ({mlb_id: glove runs}, {mlb_id: framing runs}) per game already baked into each pitcher's
    projection. His past hits and walks include his old team's fielding, so counting today's
    fielders in full would count that part twice. Shrunk the way projections.py shrinks him.
    """
    t = _tables(db_path)
    if not t:
        return {}, {}
    s = db.query("""SELECT season, grp, mlb_id, team_id, pa FROM player_stats
                    WHERE as_of = 'final' AND season BETWEEN ? AND ?""", (season - YEARS_BACK, season - 1), db_path=db_path)
    team_of = s.drop_duplicates(["season", "mlb_id"])[["season", "mlb_id", "team_id"]]
    pitched = s[s["grp"] == "pitching"]
    games = pitched.groupby(["season", "team_id"])["pa"].sum() / PA_PER_GAME
    out = []
    for kind, decay, k in (("glove", 0.8, 450), ("framing", 0.6, 100)):    # as for singles; strikeouts and walks
        team = t[kind].merge(team_of, on=["season", "mlb_id"]).groupby(["season", "team_id"])["runs"].sum() / games
        d = pitched.merge(team.rename("runs").reset_index(), on=["season", "team_id"])
        w = d["pa"] * decay ** (season - d["season"])
        g = pd.DataFrame({"x": w * d["runs"], "w": w}).groupby(d["mlb_id"]).sum()
        out.append((g["x"] / (g["w"] + k)).to_dict())
    return tuple(out)


# ---- runs → chances --------------------------------------------------------------------- #
def shift(chances: np.ndarray, glove=0.0, framing=0.0) -> np.ndarray:
    """
    Take `glove` and `framing` runs per game off the batting side. Fielders turn hits into
    outs; framers turn walks into strikeouts. glove / framing broadcast over the leading axes.
    """
    out = np.array(chances, float)
    hits = out * HITS
    fewer = hits * (np.asarray(glove) / PA_PER_GAME / (hits @ RUN_VALUE))[..., None]
    walks = np.asarray(framing) / PA_PER_GAME / RUN_VALUE[WALK]
    out -= fewer
    out[..., -1] += fewer.sum(axis=-1)
    out[..., WALK] -= walks
    out[..., STRIKEOUT] += walks
    return out
