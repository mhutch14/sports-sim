"""
Who will play the rest of the season: each player's share of his team's remaining starts.

    40-man roster + injured list + past use + projections  ──►  shares  ──►  season.py

Hitters' shares add up to nine lineup spots per game, starting pitchers' to one. What usually
goes to players not on the roster yet (call-ups, trades) goes to FILL_IN, an average newcomer.
A share is a logistic function of `features`; weights fitted on 2021-2024 by `backtest tune`.
Pitchers also get `starter_features`: most arms on a roster are relievers, and it matters most
to know who isn't one.

`draw` then picks a lineup and a starter for each simulated game, so that over many games
everyone plays about his share.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db

WEIGHTS_FILE = Path(__file__).with_name("playing_time_weights.csv")
SPOTS = {"hitting": 9.0, "pitching": 1.0}
FULL_TIME = {"hitting": 1.0, "pitching": 0.2}        # share of a player who never misses a turn
SHORT_IL, LONG_IL = ("D7", "D10", "D15"), ("D60",)
FEATURES = ["constant", "recent", "this_year", "last_year", "year_before", "early", "quality",
            "short_il", "long_il", "long_il_left", "minors", "away", "starter", "starter_squared", "in_rotation", "gap"]
FILL_IN = -1
SEASON_GAMES = 162
WOBA = np.array([0, .69, .72, .88, 1.25, 1.58, 2.03, 0])


@lru_cache(maxsize=2)
def starts(db_path: Path = None) -> pd.DataFrame:
    """One row per player started: season, date, team_id, grp, mlb_id."""
    g = db.query("""SELECT season, date, game_pk, home_id, away_id, home_lineup, away_lineup, home_sp, away_sp
                    FROM games WHERE final = 1""", db_path=db_path)
    out = []
    for side in ("home", "away"):
        d = g[["season", "date", "game_pk"]].assign(team_id=g[f"{side}_id"])
        bats = d.assign(mlb_id=g[f"{side}_lineup"].str.split()).explode("mlb_id").dropna(subset="mlb_id")
        arms = d.assign(mlb_id=g[f"{side}_sp"]).dropna(subset="mlb_id")
        out += [bats.assign(grp="hitting"), arms.assign(grp="pitching")]
    return pd.concat(out, ignore_index=True).astype({"mlb_id": int})


def clear_cache():
    """Call after rebuilding the database within one Python session."""
    starts.cache_clear()


@lru_cache(maxsize=1)
def weights() -> pd.DataFrame:
    """[grp, feature], plus fill_in: share left for others per share of the season remaining."""
    return pd.read_csv(WEIGHTS_FILE, index_col="grp")


def candidates(group: str, season: int, date: str, db_path: Path = None) -> pd.DataFrame:
    """Everyone on a 40-man roster at the latest snapshot: mlb_id, team_id, pos, status."""
    r = db.query("SELECT * FROM forty_man WHERE season = ?", (season,), db_path=db_path)
    days = sorted(r["as_of"].unique())
    r = r[r["as_of"] == max([d for d in days if d <= date], default=days[0])]
    pitches = r["pos"].isin(["P", "TWP"])
    r = r[pitches if group == "pitching" else ~pitches | (r["pos"] == "TWP")]
    return r.sort_values("status").drop_duplicates("mlb_id").reset_index(drop=True)       # just traded: listed twice, active first


def features(group: str, who: pd.DataFrame, rates: np.ndarray, season: int, date: str, db_path: Path = None) -> pd.DataFrame:
    """[player, feature] from what was known on the morning of `date`. rates: projected chances per outcome."""
    s = starts(db_path)
    s = s[(s["grp"] == group) & (s["season"].between(season - 2, season)) & (s["date"] < date)]
    full = FULL_TIME[group]
    now = s[s["season"] == season]
    played = now.groupby("team_id")["game_pk"].nunique()
    games = who["team_id"].map(played).fillna(0).to_numpy(float)
    month = now[now["date"] >= (pd.Timestamp(date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")]
    month_games = who["team_id"].map(month.groupby("team_id")["game_pk"].nunique()).fillna(0).to_numpy(float)

    def share(d, n):
        return np.minimum(who["mlb_id"].map(d["mlb_id"].value_counts()).fillna(0).to_numpy(float) / np.maximum(n, 1) / full, 1)
    known = games / (games + 40)                               # how much this season says yet
    woba = rates @ WOBA * (1 if group == "hitting" else -1)
    status = who["status"]
    left = 1 - np.minimum(games / SEASON_GAMES, 1)
    x = pd.DataFrame({
        "constant": 1.0, "recent": share(month, month_games) * known, "this_year": share(now, games) * known,
        "last_year": share(s[s["season"] == season - 1], SEASON_GAMES) * (1 - known),
        "year_before": share(s[s["season"] == season - 2], SEASON_GAMES) * (1 - known), "early": 1 - known,
        "quality": (woba - woba.mean()) / .030, "short_il": status.isin(SHORT_IL).to_numpy(float),
        "long_il": status.isin(LONG_IL).to_numpy(float), "minors": (status == "RM").to_numpy(float)})
    x["long_il_left"] = x["long_il"] * left
    x["away"] = 1 - x["short_il"] - x["long_il"] - x["minors"] - (status == "A").to_numpy(float)
    extra = starter_features(who, s, season, date, known, status == "A", db_path) if group == "pitching" else {}
    return x.assign(**{c: extra.get(c, 0.0) for c in FEATURES[-4:]})[FEATURES]


def starter_features(who: pd.DataFrame, s: pd.DataFrame, season: int, date: str, known: np.ndarray, active, db_path: Path = None) -> dict:
    """
    starter: share of his games that were starts, moving from the past two seasons to this one as it goes on.
    in_rotation: on the active roster and started in the last two turns (12 days).
    gap: log of the days since his last start, two years at most.
    s: past starts, before `date`.
    """
    def total(sql, *args):
        d = db.query(sql, args, db_path=db_path).set_index("mlb_id").reindex(who["mlb_id"]).fillna(0)
        return ((d["gs"] + .6) / (d["g"] + 2)).to_numpy(float)                       # unknown: 30%
    past = total("""SELECT mlb_id, SUM(g) AS g, SUM(gs) AS gs FROM player_stats WHERE grp = 'pitching' AND as_of = 'final'
                    AND season BETWEEN ? AND ? GROUP BY mlb_id""", season - 2, season - 1)
    starter = past
    if db.has_table("workloads", db_path):                     # not there before the first game on a new machine
        now = total("SELECT mlb_id, COUNT(*) AS g, SUM(gs) AS gs FROM workloads WHERE season = ? AND date < ? GROUP BY mlb_id", season, date)
        starter = past * (1 - known) + now * known
    ago = (pd.Timestamp(date) - pd.to_datetime(s["date"])).dt.days
    turns = who["mlb_id"].map(s.loc[(ago <= 12) & (s["season"] == season), "mlb_id"].value_counts()).fillna(0).clip(upper=2).to_numpy(float) / 2
    gap = who["mlb_id"].map(ago.groupby(s["mlb_id"]).min()).fillna(700).clip(upper=700).to_numpy(float)
    return {"starter": starter, "starter_squared": starter ** 2, "gap": np.log1p(gap) - 3,
            "in_rotation": turns * np.asarray(active, float) * np.minimum(known / .3, 1)}       # says little in the first weeks


def fit_to(total: float, score: np.ndarray) -> np.ndarray:
    """Logistic shares, all scores moved by the same amount so that they add up to `total`."""
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(-score - mid))).sum() < total else (lo, mid)
    return 1 / (1 + np.exp(-score - lo))


def shares(group: str, season: int, date: str, rate, db_path: Path = None, w: pd.DataFrame = None) -> dict:
    """{team_id: rows of mlb_id, pos, share}. rate(group, ids) gives projected chances per outcome."""
    w = (weights() if w is None else w).loc[group]
    who = candidates(group, season, date, db_path)
    x = features(group, who, rate(group, who["mlb_id"].tolist()), season, date, db_path)
    who["score"] = x.to_numpy() @ w[FEATURES].to_numpy(float)
    s = starts(db_path)
    games = s[(s["season"] == season) & (s["date"] < date)].groupby("team_id")["game_pk"].nunique()
    out = {}
    for team, d in who.groupby("team_id"):
        fill = w["fill_in"] * (1 - min(games.get(team, 0) / SEASON_GAMES, 1))
        n = SPOTS[group] / FULL_TIME[group]                    # full-time jobs
        share = fit_to(min(n * (1 - fill), len(d) - .01), d["score"].to_numpy())
        out[team] = d[["mlb_id", "pos"]].assign(share=share * FULL_TIME[group]).reset_index(drop=True)
    return out


ORDER = ["C", "1B", "2B", "SS", "3B", "IF", "LF", "CF", "RF", "OF", "DH", "TWP"]


def draw(table: pd.DataFrame, spots: int, n: int, rng) -> np.ndarray:
    """
    [n, spots] player ids. Everyone is picked with chance `share`, nobody twice in a game.
    Going through the list by position keeps lineups sensible: catchers share about one spot,
    so a lineup rarely has none or two. Spots left over go to FILL_IN.
    """
    t = table.assign(o=table["pos"].map({p: i for i, p in enumerate(ORDER)}).fillna(len(ORDER))).sort_values(["o", "share"], kind="stable")
    ends = np.cumsum(t["share"].to_numpy())
    at = rng.random((n, 1)) + np.arange(spots)                 # one evenly spaced point per spot
    return np.append(t["mlb_id"].to_numpy(), FILL_IN)[np.searchsorted(ends, at, side="right")]
