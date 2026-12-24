"""Offline tests for weather, real positions and the season simulation."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, defense, season, weather
from sportsim.mlb.scrapers import mlbstats
from sportsim.mlb.sim import setup

HR = list(weather.EFFECTS.index).index("hr")


# ---- weather --------------------------------------------------------------------- #
def test_heat_and_wind_out_mean_more_home_runs():
    usual = (70.0, 0.0)
    assert weather.multipliers(70, 0, "None", usual) == pytest.approx(1)
    assert weather.multipliers(70, 15, "L To R", usual) == pytest.approx(1)          # crosswind
    assert weather.multipliers(90, 0, "None", usual)[HR] > 1.1
    assert weather.multipliers(70, 15, "Out To CF", usual)[HR] > 1 > weather.multipliers(70, 15, "In From CF", usual)[HR]


def test_usual_weather_comes_from_earlier_seasons(tmp_path):
    path = tmp_path / "w.db"
    rows = [{"season": s, "game_pk": n, "venue_id": 1, "temp": t, "wind": 10, "wind_to": "Out To CF"}
            for s, t in ((2025, 60), (2026, 100)) for n in range(50)]
    with db.connect(path) as con:
        pd.DataFrame(rows).to_sql("weather", con, index=False)
    assert weather.usual(2026, path) == {1: (60.0, 10.0)}
    assert weather.usual(2025, path) == {}


def test_weather_given_by_hand_wins_and_missing_weather_is_neutral():
    s = setup.Season.__new__(setup.Season)
    s.features, s.usual_weather, s.weather = {"weather"}, {5: (70.0, 0.0)}, {1: [90, 0, "None"]}
    game = pd.DataFrame([{"venue_id": 5, "game_pk": 1}])
    row = next(game.itertuples())
    assert s.air(row)[HR] > 1
    assert s.air(next(game.assign(temp=50, wind=0, wind_to="None").itertuples()))[HR] < 1
    assert s.air(next(game.assign(game_pk=2).itertuples())) == 1
    assert s.air(next(game.drop(columns="game_pk").itertuples())) == 1


def test_parse_weather_positions_and_team_games():
    def game(pk, **w):
        return {"gamePk": pk, "status": {"codedGameState": "F"}, "venue": {"id": 3}, "weather": w}
    w = mlbstats.parse_weather({"dates": [{"games": [game(1, temp="70", wind="7 mph, Out To CF", condition="Clear"),
                                                     game(2, temp="72", wind="0 mph, None", condition="Dome"), game(3)]}]})
    assert w[["game_pk", "temp", "wind", "wind_to"]].values.tolist() == [[1, 70, 7, "Out To CF"], [2, 72, 0, "None"]]

    def log(pk, pos, started):
        return {"stat": {"gamesStarted": started}, "position": {"abbreviation": pos}, "game": {"gamePk": pk}}
    p = mlbstats.parse_positions({"people": [{"id": 9, "stats": [{"splits": [log(1, "SS", 1), log(1, "2B", 0), log(2, "DH", 1)]}]}, {"id": 8}]})
    assert p.values.tolist() == [[1, 9, "SS"], [2, 9, "DH"]]


def test_real_positions_only_used_when_complete():
    s = setup.Season.__new__(setup.Season)
    lineup = list(range(10, 19))
    s.fielded = {(1, i): (c + 1) % 9 for c, i in enumerate(lineup)} | {(2, i): 0 for i in lineup}
    assert s.positions_in(1, lineup) == (1, 2, 3, 4, 5, 6, 7, 8, 0)
    assert s.positions_in(2, lineup) is None and s.positions_in(None, lineup) is None


def test_known_positions_decide_whose_framing_counts(monkeypatch):
    monkeypatch.setattr(defense, "rates", lambda kind, *_: {1: .01} if kind == "framing" else {})
    lineup = tuple(range(1, 10))
    assert defense.lineup_runs(lineup, 2026, None, tuple(range(9)))["framing"] == pytest.approx(.01 * defense.OUTS_PER_GAME)
    assert defense.lineup_runs(lineup, 2026, None, (8, 0, 1, 2, 3, 4, 5, 6, 7))["framing"] == 0       # he is the DH today


# ---- season ----------------------------------------------------------------------- #
def schedule(rounds=2):
    t = season.TEAMS
    return pd.DataFrame([{"home_id": h, "away_id": a} for _ in range(rounds) for h in t for a in t if h != a])


def test_divisions_cover_thirty_teams():
    assert len(set(season.TEAMS)) == 30 and all(len(d) == 5 for d in season.DIVISIONS.values())


def test_standings_count_wins_and_losses():
    a, b = season.TEAMS[:2]
    s = season.standings(pd.DataFrame({"home_id": [a, a, b], "away_id": [b, b, a], "home_score": [5, 1, 2], "away_score": [3, 2, 9]}))
    assert s[0].tolist() == [2, 1] and s[1].tolist() == [1, 2] and s[2:].sum() == 0


def test_every_game_has_one_winner_and_strength_pays():
    left, power = schedule(), np.zeros(30)
    power[4] = .5
    total, _ = season.play_out(np.zeros(30, int), left, power, .1, 300, 0, np.random.default_rng(0))
    assert (total.sum(axis=1) == len(left)).all()
    assert total[:, 4].mean() > np.delete(total.mean(axis=0), 4).max() + 5
    wider, _ = season.play_out(np.zeros(30, int), left, power, .1, 300, .3, np.random.default_rng(0))
    assert wider.std(axis=0).mean() > 1.3 * total.std(axis=0).mean()


def test_seeds_put_division_winners_first():
    wins = np.array([[99, 98, 97, 96, 60, 80, 70, 60, 60, 60, 85, 84, 60, 60, 60] + [90 - i for i in range(15)]])
    field, division = season.seeds(wins, np.random.default_rng(0))
    assert field[0, 0].tolist() == [0, 10, 5, 1, 2, 3]             # 98 wins, but second in the division: seed 4
    assert division[0].sum() == 6


def test_october_adds_up_and_favours_the_best():
    rng = np.random.default_rng(0)
    power = np.zeros(30)
    power[20] = 1.5
    total = rng.integers(60, 100, (4000, 30))
    total[:, 20] = 110
    out = season.october(total, np.tile(power, (4000, 1)), .1, rng)
    assert [round(out[k].sum(), 6) for k in ("division", "playoffs", "pennant", "title")] == [6, 12, 2, 1]
    assert out["title"].argmax() == 20 and out["title"][20] > .5
    assert all((out[a] <= out[b] + 1e-9).all() for a, b in (("title", "pennant"), ("pennant", "playoffs"), ("division", "playoffs")))


def test_future_scores_are_hidden(tmp_path):
    path = tmp_path / "g.db"
    a, b = season.TEAMS[:2]
    with db.connect(path) as con:
        pd.DataFrame([{"season": 2026, "game_pk": n, "date": d, "final": 1, "home_id": a, "away_id": b, "home_score": 4, "away_score": 2}
                      for n, d in enumerate(("2026-04-01", "2026-06-01"))]).to_sql("games", con, index=False)
    done, left = season.load(2026, "2026-06-01", path)
    assert len(done) == 1 and len(left) == 1 and "home_score" not in left
