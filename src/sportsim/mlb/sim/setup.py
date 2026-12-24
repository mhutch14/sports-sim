"""
Who is playing, and against whom: turns scheduled games into the chances engine.py needs.

For each game: the nine starters in batting order, the starting pitcher and how long he
usually lasts, and the relievers on the active roster, less those tired from the last three
days. Fielding changes the other side's hits, walks and strikeouts (defense.py). Every batter-pitcher pair gets
chances from both projections, handedness, home field and the ballpark.

Nothing here uses information from after the game date: projections come from the latest
start-of-month snapshot; park factors, fielding, running and league effects from earlier
seasons; bullpen workloads from the days before.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db, defense, fatigue, matchup, parks, projections as proj, weather
from sportsim.mlb.ratings import OUTCOMES, batting_outcomes

FEATURES = ("batters", "starters", "handedness", "park", "bullpen", "in_season", "fielding", "running", "tired_bullpen",
            "real_positions", "weather", "form", "minors")
AVG_STARTER_BF = 21.9                # 900 games from 2024
# Projections run slightly too kind to hitters: real / predicted league rates over 2023-2024,
# for every outcome but "out" (which takes up the difference)
LEVEL = np.array([1.011, 1.010, 0.997, 0.990, 0.991, 0.960, 0.993])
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
        self.usual_weather = weather.usual(season, db_path)
        self.weather, self.fielded = {}, {}
        if db.has_table("weather", db_path):
            w = db.query("SELECT game_pk, temp, wind, wind_to FROM weather WHERE season = ?", (season,), db_path=db_path)
            self.weather = {pk: rest for pk, *rest in w.itertuples(index=False)}
        if db.has_table("positions", db_path):
            p = db.query("SELECT game_pk, mlb_id, pos FROM positions WHERE season = ?", (season,), db_path=db_path)
            self.fielded = {(pk, i): defense.POSITION_COLUMN[c] for pk, i, c in p.itertuples(index=False) if c in defense.POSITION_COLUMN}
        self.workloads = fatigue.Workloads(season, db_path)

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
            p = proj.project(g, self.season, as_of, db_path=self.db_path, form="form" in self.features,
                             minors="minors" in self.features)
            out[g] = dict(zip(p.index, p.to_numpy(float)))
            new = proj.project(g, self.season, as_of, ids=[-1], db_path=self.db_path, minors="minors" in self.features)
            out[g + "_new"] = new.to_numpy(float)[0]
        if "fielding" in self.features:                        # take out what pitchers owe to past fielders
            glove, framing = defense.team_history(self.season, self.db_path)
            for i, p in out["pitching"].items():
                out["pitching"][i] = defense.shift(p, -glove.get(i, 0), -framing.get(i, 0))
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
        """(ids, weights in close late games, weights otherwise) for relievers on the latest active roster."""
        days = sorted(self.actives["as_of"].unique())
        if not days:
            return (), None, None
        day = max([d for d in days if d <= date], default=days[0])
        arms = self._bullpen(team_id, day, self.as_of(date))
        if not arms:
            return (), None, None
        fresh = self.workloads.available(arms, date) if "tired_bullpen" in self.features else np.ones(len(arms))
        return arms, *fatigue.split_roles(fresh, BEST_ARMS)

    @lru_cache(maxsize=512)
    def _bullpen(self, team_id: int, day: str, as_of) -> tuple:
        """Relievers, best first."""
        a = self.actives
        a = a[(a["team_id"] == team_id) & (a["pos"].isin(["P", "TWP"])) & (a["as_of"] == day)]
        work = self.tables(as_of)["workload"]["start_share"]
        arms = [i for i in a["mlb_id"] if not work.get(i, 0) >= 0.5]
        if not arms:
            return ()
        woba = self.rates("pitching", arms, as_of) @ np.array([0, .69, .72, .88, 1.25, 1.58, 2.03, 0])
        return tuple(arms[i] for i in np.argsort(woba))

    # ---- one side of one game ------------------------------------------------ #
    def side_chances(self, lineup, starter, pen_team, venue_id, date, home: bool, saved: dict = None, air=1.0) -> np.ndarray:
        """[role, lineup spot, outcome] for a lineup against the other team's pitching. `saved`: its fielders' runs
        per game. `air`: weather multipliers."""
        as_of = self.as_of(date)
        t = self.tables(as_of)
        bat = self.rates("hitting", lineup, as_of)
        sides = matchup.side_index([self.bats.get(i) for i in lineup])
        field = self.home_field if home else 1 / self.home_field

        def versus(arms):
            pit = self.rates("pitching", arms, as_of)
            hands = matchup.hand_index([self.throws.get(i) for i in arms])
            plat = self.platoon[sides[:, None], hands[None, :]] if "handedness" in self.features else 1.0
            return matchup.combine(bat[:, None], pit[None], t["league"], plat * field)      # [spot, arm, outcome]

        arms, late, other = self.bullpen(pen_team, date) if "bullpen" in self.features else ((), None, None)
        average = matchup.combine(bat, t["league"], t["league"], field)
        pen = versus(arms) if arms else None
        out = np.stack([versus([starter])[:, 0], *(np.einsum("sao,a->so", pen, w) if arms else average for w in (late, other))])
        if saved:
            out = defense.shift(out, saved["glove"], saved["framing"])
        out[..., :-1] *= LEVEL * air
        if "park" in self.features and venue_id in self.parks:
            out[..., :-1] *= self.parks[venue_id]
        out[..., -1] = 1 - out[..., :-1].sum(axis=-1)
        return out

    def positions_in(self, game_pk, lineup):
        """The positions a lineup really played, if on file and complete."""
        got = tuple(self.fielded.get((game_pk, i)) for i in lineup)
        return got if len(got) == 9 and set(got) == set(range(9)) else None

    def air(self, g):
        """Weather multipliers for a game: from its own temp / wind / wind_to if given, else from the records."""
        given = [getattr(g, c, None) for c in ("temp", "wind", "wind_to")]
        reading = given if given[0] is not None else self.weather.get(getattr(g, "game_pk", None))
        if "weather" not in self.features or reading is None or g.venue_id not in self.usual_weather:
            return 1.0
        return weather.multipliers(*reading, self.usual_weather[g.venue_id])

    def starter_bf(self, starter, date) -> float:
        if "starters" not in self.features:
            return AVG_STARTER_BF
        return float(self.tables(self.as_of(date))["workload"]["bf"].get(starter, AVG_STARTER_BF - 2))

    def prepare(self, games: pd.DataFrame):
        """games rows need both lineups. Returns engine.simulate's inputs: chances, starter_bf, running."""
        chances = np.empty((len(games), 2, 3, 9, len(OUTCOMES)))
        bf, running = np.empty((len(games), 2)), np.zeros((len(games), 2))
        for n, g in enumerate(games.itertuples()):
            runs, air = {}, self.air(g)
            for t in ("away", "home"):
                lineup = ids(getattr(g, f"{t}_lineup"))
                known = self.positions_in(getattr(g, "game_pk", None), lineup) if "real_positions" in self.features else None
                runs[t] = defense.lineup_runs(lineup, self.season, self.db_path, known)
            for s, (us, them) in enumerate((("away", "home"), ("home", "away"))):
                sp = getattr(g, f"{them}_sp")
                sp = -1 if pd.isna(sp) else int(sp)
                chances[n, s] = self.side_chances(ids(getattr(g, f"{us}_lineup")), sp, getattr(g, f"{them}_id"),
                                                  g.venue_id, g.date, home=us == "home",
                                                  saved=runs[them] if "fielding" in self.features else None, air=air)
                if "running" in self.features:
                    running[n, s] += runs[us]["running"]
                if "fielding" in self.features:
                    running[n, s] -= runs[them]["catching"]
                bf[n, s] = self.starter_bf(sp, g.date)
        return {"chances": chances, "starter_bf": bf, "running": running}


def home_field(splits: pd.DataFrame) -> np.ndarray:
    """Multiplier per outcome for home batters (away batters get 1 / this)."""
    d = splits.groupby("split")[[c for c in splits.columns if c.startswith("bat_")]].sum()
    d.columns = [c.removeprefix("bat_") for c in d.columns]
    c = batting_outcomes(d)
    rate = c[OUTCOMES].div(c["pa"], axis=0)
    return np.sqrt((rate.loc["home"] / rate.loc["away"]).to_numpy(float))
