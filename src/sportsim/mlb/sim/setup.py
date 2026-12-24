"""
Who is playing, and against whom: turns scheduled games into the chances engine.py needs.

For each game: the nine starters in batting order, the starting pitcher and how long he
usually lasts, and the relievers on that day's active roster, less those tired from the last three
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

from sportsim.mlb import db, defense, fatigue, matchup, parks, projections as proj, rosters, weather
from sportsim.mlb.ratings import OUTCOMES, batting_outcomes

FEATURES = ("batters", "starters", "handedness", "park", "bullpen", "in_season", "fielding", "running", "tired_bullpen",
            "real_positions", "weather", "form", "daily_rosters", "park_sides")
AVG_STARTER_BF = 21.9                # 900 games from 2024
# Projections run slightly too kind to hitters: real / predicted league rates over 2023-2024,
# for every outcome but "out" (which takes up the difference)
LEVEL = np.array([0.992, 0.985, 0.988, 0.998, 0.983, 0.935, 0.981])
# Before 2022 National League pitchers batted, but only until a pinch hitter took their place:
# 5,624 of the 10,300 or so times their lineup spot came up in 2019
PITCHER_BATS = 0.54
SHORT_DOUBLEHEADERS = (2020, 2021)   # seasons when both games of a doubleheader were 7 innings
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
        sides = parks.load_sides(season - 1, db_path) if "park_sides" in self.features else None
        self.parks = {r["venue_id"]: np.array([r[parks.PF_LEFT], r[parks.PF_RIGHT]], float)      # [side batted from, outcome]
                      for _, r in parks.park_factors(splits, season, before=True, sides=sides).iterrows()}
        self.rosters = rosters.Rosters(season, db_path, daily="daily_rosters" in self.features)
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
        self.pitchers = set(db.query("SELECT mlb_id FROM people WHERE season = ? AND position = 'P'", (season,), db_path=db_path)["mlb_id"])
        self.short = short_games(season, db_path) if season in SHORT_DOUBLEHEADERS else set()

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
            p = proj.project(g, self.season, as_of, db_path=self.db_path, form="form" in self.features)
            out[g] = dict(zip(p.index, p.to_numpy(float)))
            new = proj.project(g, self.season, as_of, ids=[-1], db_path=self.db_path)
            out[g + "_new"] = new.to_numpy(float)[0]
        bats = pitchers_batting(self.season, self.db_path)
        out["hitting_pitcher"] = out["hitting_new"] if bats is None else PITCHER_BATS * bats + (1 - PITCHER_BATS) * out["hitting_new"]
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
        unknown = {i: t["hitting_pitcher"] for i in player_ids if i in self.pitchers} if group == "hitting" else {}
        return np.array([t[group].get(i, unknown.get(i, t[group + "_new"])) for i in player_ids])

    # ---- bullpens ----------------------------------------------------------- #
    def bullpen(self, team_id: int, date: str):
        """(ids, weights in close late games, weights otherwise) for relievers on that day's active roster."""
        arms = self._bullpen(self.rosters.pitchers(team_id, date), self.as_of(date))
        if not arms:
            return (), None, None
        fresh = self.workloads.available(arms, date) if "tired_bullpen" in self.features else np.ones(len(arms))
        return arms, *fatigue.split_roles(fresh, BEST_ARMS)

    @lru_cache(maxsize=512)
    def _bullpen(self, pitchers: tuple, as_of) -> tuple:
        """Relievers, best first."""
        work = self.tables(as_of)["workload"]["start_share"]
        arms = [i for i in pitchers if not work.get(i, 0) >= 0.5]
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
            out[..., :-1] *= parks.for_side(self.parks[venue_id], self.bats_left(lineup, starter, arms, (late, other)))
        out[..., -1] = 1 - out[..., :-1].sum(axis=-1)
        return out

    def bats_left(self, lineup, starter, arms, weights) -> np.ndarray:
        """[role, lineup spot]: chance of batting from the left. Switch hitters take the side opposite the pitcher."""
        righty = matchup.hand_index([self.throws.get(i) for i in (starter, *arms)])
        switch = [righty[0], *(w @ righty[1:] if arms else parks.BATS_LEFT["S"] for w in weights)]
        side = [self.bats.get(i) for i in lineup]
        return np.array([[s if b == "S" else float(b == "L") for b in side] for s in switch])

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
        innings = np.array([7 if pk in self.short else 9 for pk in games["game_pk"]]) if "game_pk" in games else np.full(len(games), 9)
        return {"chances": chances, "starter_bf": bf, "running": running, "innings": innings}


def short_games(season: int, db_path: Path = None) -> set:
    """Games of two teams that met twice on one day. For 2021 that finds 118 of the 121 seven-inning games, and no others."""
    g = db.query("SELECT game_pk, date, home_id, away_id FROM games WHERE season = ?", (season,), db_path=db_path)
    g["pair"] = [(d, *sorted(t)) for d, *t in g[["date", "home_id", "away_id"]].itertuples(index=False)]
    return set(g.loc[g["pair"].duplicated(keep=False), "game_pk"])


def pitchers_batting(season: int, db_path: Path = None):
    """How pitchers hit over the 3 seasons before, as chances per outcome. None if they hardly batted."""
    d = db.query("""SELECT s.* FROM player_stats s JOIN people p USING (season, mlb_id)
                    WHERE s.grp = 'hitting' AND s.as_of = 'final' AND s.pa > 0 AND p.position = 'P' AND s.season BETWEEN ? AND ?""",
                 (season - 3, season - 1), db_path=db_path)
    if d["pa"].sum() < 1000:
        return None
    c = batting_outcomes(d)
    return (c[OUTCOMES].sum() / c["pa"].sum()).to_numpy(float)


def home_field(splits: pd.DataFrame) -> np.ndarray:
    """Multiplier per outcome for home batters (away batters get 1 / this)."""
    d = splits.groupby("split")[[c for c in splits.columns if c.startswith("bat_")]].sum()
    d.columns = [c.removeprefix("bat_") for c in d.columns]
    c = batting_outcomes(d)
    rate = c[OUTCOMES].div(c["pa"], axis=0)
    return np.sqrt((rate.loc["home"] / rate.loc["away"]).to_numpy(float))
