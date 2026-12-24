"""
Who is playing, and against whom: turns scheduled games into the chances engine.py needs.

For each game: the nine starters in batting order, the starting pitcher and how long he
usually lasts, and the relievers on the active roster. Every batter-pitcher pair gets
chances from both projections, handedness, home field and the ballpark.

Nothing here uses information from after the game date: projections come from the latest
start-of-month snapshot, and park factors and league effects from earlier seasons.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db, matchup, parks, projections as proj
from sportsim.mlb.ratings import OUTCOMES, batting_outcomes

FEATURES = ("batters", "starters", "handedness", "park", "bullpen", "in_season")
AVG_STARTER_BF = 21.9                # 900 games from 2024
BEST_ARMS = 3                        # relievers trusted with close, late games


def ids(lineup) -> list:
    return [int(x) for x in str(lineup).split()] if isinstance(lineup, str) else []


class Season:
    """Everything known about one season's games, cached. `features` turns parts of the model off."""

    def __init__(self, season: int, features=FEATURES, db_path: Path = None):
        self.season, self.features, self.db_path = season, frozenset(features), db_path
        people = db.query("SELECT mlb_id, bats, throws FROM people WHERE season <= ? ORDER BY season",
                          (season,), db_path=db_path).drop_duplicates("mlb_id", keep="last").set_index("mlb_id")
        self.bats, self.throws = people["bats"].to_dict(), people["throws"].to_dict()
        self.platoon = matchup.platoon_table(matchup.platoon_counts(season, db_path))
        splits = db.query("SELECT * FROM park_splits WHERE season <= ?", (season,), db_path=db_path)
        self.home_field = home_field(splits[splits["season"].between(season - 3, season - 1)])
        self.parks = {r["venue_id"]: np.array([r[c] for c in parks.PF_COLS])
                      for _, r in parks.park_factors(splits, season, before=True).iterrows()}
        self.actives = db.query("SELECT * FROM actives WHERE season = ?", (season,), db_path=db_path)
        self.snapshots = sorted(db.query("SELECT DISTINCT as_of FROM player_stats WHERE season = ? AND as_of <> 'final'",
                                         (season,), db_path=db_path)["as_of"])

    # ---- projections ------------------------------------------------------- #
    def as_of(self, date: str):
        """Latest snapshot on or before the game date; None = preseason."""
        usable = [d for d in self.snapshots if d <= date] if "in_season" in self.features else []
        return usable[-1] if usable else None

    @lru_cache(maxsize=16)
    def tables(self, as_of):
        hist = {g: proj.history(g, self.season, as_of, self.db_path) for g in ("hitting", "pitching")}
        league = proj.league_now(hist["hitting"])[OUTCOMES].to_numpy(float)
        out = {"league": league}
        for g in hist:
            p = proj.project(g, self.season, as_of, db_path=self.db_path)
            out[g] = dict(zip(p.index, p.to_numpy(float)))
            new = proj.project(g, self.season, as_of, ids=[-1], db_path=self.db_path)
            out[g + "_new"] = new.to_numpy(float)[0]
        out["workload"] = self.workload(as_of)
        return out

    def workload(self, as_of) -> dict:
        """Per pitcher: share of games started and expected batters faced as a starter."""
        s = proj._tables(self.db_path)["stats"]
        s = s[s["grp"] == "pitching"]
        use = s[(s["season"] == self.season - 1) & (s["as_of"] == "final")]
        if as_of:
            use = pd.concat([use, s[(s["season"] == self.season) & (s["as_of"] == as_of)]])
        w = use.groupby("mlb_id")[["g", "gs", "pa"]].sum()
        w["start_share"] = w["gs"] / w["g"]
        # Regular starters: own average, mixed with 5 average starts.
        # Relievers given a start (openers): about twice a normal outing.
        starter = (w["pa"] + 5 * AVG_STARTER_BF) / (w["g"] + 5)
        opener = (2 * w["pa"] / w["g"]).clip(5, 18)
        w["bf"] = np.where(w["start_share"] >= 0.5, starter, opener)
        return w[["start_share", "bf"]].to_dict()

    def rates(self, group: str, player_ids, as_of) -> np.ndarray:
        t = self.tables(as_of)
        feature = "batters" if group == "hitting" else "starters"
        if feature not in self.features:
            return np.tile(t["league"], (len(player_ids), 1))
        return np.array([t[group].get(i, t[group + "_new"]) for i in player_ids])

    # ---- bullpens ----------------------------------------------------------- #
    def bullpen(self, team_id: int, date: str):
        """(ids of the best relievers, ids of the rest) on the latest active roster."""
        days = sorted(self.actives["as_of"].unique())
        if not days:
            return (), ()
        day = max([d for d in days if d <= date], default=days[0])
        return self._bullpen(team_id, day, self.as_of(date))

    @lru_cache(maxsize=512)
    def _bullpen(self, team_id: int, day: str, as_of):
        a = self.actives
        a = a[(a["team_id"] == team_id) & (a["pos"].isin(["P", "TWP"])) & (a["as_of"] == day)]
        work = self.tables(as_of)["workload"]["start_share"]
        arms = [i for i in a["mlb_id"] if not work.get(i, 0) >= 0.5]
        if not arms:
            return (), ()
        woba = self.rates("pitching", arms, as_of) @ np.array([0, .69, .72, .88, 1.25, 1.58, 2.03, 0])
        ranked = [arms[i] for i in np.argsort(woba)]
        return tuple(ranked[:BEST_ARMS]), tuple(ranked[BEST_ARMS:] or ranked)

    # ---- one side of one game ------------------------------------------------ #
    def side_chances(self, lineup, starter, pen_team, venue_id, date, home: bool) -> np.ndarray:
        """[role, lineup spot, outcome] for a lineup against the other team's pitching."""
        as_of = self.as_of(date)
        t = self.tables(as_of)
        bat = self.rates("hitting", lineup, as_of)
        sides = matchup.side_index([self.bats.get(i) for i in lineup])
        field = self.home_field if home else 1 / self.home_field

        def versus(arms):
            pit = self.rates("pitching", arms, as_of)
            hands = matchup.hand_index([self.throws.get(i) for i in arms])
            plat = self.platoon[sides[:, None], hands[None, :]] if "handedness" in self.features else 1.0
            return matchup.combine(bat[:, None], pit[None], t["league"], plat * field).mean(axis=1)

        if "bullpen" in self.features:
            best, rest = self.bullpen(pen_team, date)
        else:
            best = rest = ()
        average = matchup.combine(bat, t["league"], t["league"], field)
        out = np.stack([versus([starter]), versus(best) if best else average, versus(rest) if rest else average])
        if "park" in self.features and venue_id in self.parks:
            out[..., :-1] *= self.parks[venue_id]
            out[..., -1] = 1 - out[..., :-1].sum(axis=-1)
        return out

    def starter_bf(self, starter, date) -> float:
        if "starters" not in self.features:
            return AVG_STARTER_BF
        return float(self.tables(self.as_of(date))["workload"]["bf"].get(starter, AVG_STARTER_BF - 2))

    def prepare(self, games: pd.DataFrame):
        """games rows need both lineups. Returns (chances, starter_bf) for engine.simulate."""
        chances = np.empty((len(games), 2, 3, 9, len(OUTCOMES)))
        bf = np.empty((len(games), 2))
        for n, g in enumerate(games.itertuples()):
            for s, (us, them) in enumerate((("away", "home"), ("home", "away"))):
                sp = getattr(g, f"{them}_sp")
                sp = -1 if pd.isna(sp) else int(sp)
                chances[n, s] = self.side_chances(ids(getattr(g, f"{us}_lineup")), sp, getattr(g, f"{them}_id"),
                                                  g.venue_id, g.date, home=us == "home")
                bf[n, s] = self.starter_bf(sp, g.date)
        return chances, bf


def home_field(splits: pd.DataFrame) -> np.ndarray:
    """Multiplier per outcome for home batters (away batters get 1 / this)."""
    d = splits.groupby("split")[[c for c in splits.columns if c.startswith("bat_")]].sum()
    d.columns = [c.removeprefix("bat_") for c in d.columns]
    c = batting_outcomes(d)
    rate = c[OUTCOMES].div(c["pa"], axis=0)
    return np.sqrt((rate.loc["home"] / rate.loc["away"]).to_numpy(float))
