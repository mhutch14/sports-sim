"""Offline tests for playing time: who gets the rest of the season's starts."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, playing_time as pt
from sportsim.mlb.scrapers import mlbstats

HITTERS, STARTERS = list(range(1, 14)), list(range(21, 28))
RELIEVER = 31                        # pitches almost daily, never starts; on no roster unless a test adds him
POSITIONS = ["C", "1B", "2B", "SS", "3B", "LF", "CF", "RF", "DH", "C", "IF", "OF", "OF"]
STATUS = {2: "D60", 3: "D10", 12: "RM", 13: "RM", 21: "D60", 27: "RM"}


@pytest.fixture
def path(tmp_path):
    """One team. 1-9 and 21-25 played nearly every game in 2025 and in April and May 2026."""
    p = tmp_path / "p.db"
    days = [("2025", d) for d in pd.date_range("2025-04-01", periods=162)] + [("2026", d) for d in pd.date_range("2026-04-01", periods=60)]
    games = [{"season": int(s), "date": d.strftime("%Y-%m-%d"), "game_pk": n, "final": 1, "home_id": 1, "away_id": 2,
              "home_lineup": " ".join(map(str, HITTERS[:9])), "away_lineup": None, "home_sp": 21 + n % 5, "away_sp": None}
             for n, (s, d) in enumerate(days)]
    forty = [{"season": 2026, "as_of": "2026-06-01", "team_id": 1, "mlb_id": i, "pos": pos, "status": STATUS.get(i, "A")}
             for i, pos in [*zip(HITTERS, POSITIONS), *((i, "P") for i in STARTERS)]]
    with db.connect(p) as con:
        pd.DataFrame(games).to_sql("games", con, index=False)
        pd.DataFrame(forty).to_sql("forty_man", con, index=False)
        past = [(i, 32, 32) for i in STARTERS] + [(RELIEVER, 60, 0)]
        pd.DataFrame([{"season": 2025, "mlb_id": i, "grp": "pitching", "as_of": "final", "g": g, "gs": gs} for i, g, gs in past]
                     ).to_sql("player_stats", con, index=False)
        pd.DataFrame([{"season": 2026, "date": d.strftime("%Y-%m-%d"), "mlb_id": i, "gs": int(i != RELIEVER)}
                      for n, d in enumerate(pd.date_range("2026-04-01", periods=60)) for i in (21 + n % 5, RELIEVER)]).to_sql("workloads", con, index=False)
    pt.clear_cache()
    yield p
    pt.clear_cache()


def average(group, who):
    return np.tile([.22, .085, .011, .14, .044, .004, .03, .466], (len(who), 1))


def shares(path, group):
    return pt.shares(group, 2026, "2026-06-01", average, path)[1].set_index("mlb_id")["share"]


def test_injured_and_bench_players_get_less(path):
    h, p = shares(path, "hitting"), shares(path, "pitching")
    assert h[1] > h[3] > h[2] and h[1] > h[11] > h[12]
    assert p[22] > p[21] and p[22] > p[26]


def test_shares_leave_room_for_players_not_on_the_roster(path):
    for group, spots in pt.SPOTS.items():
        s = shares(path, group)
        assert .7 * spots < s.sum() < spots and s.between(0, pt.FULL_TIME[group]).all()


def test_nothing_from_after_the_date_is_used(path):
    before = shares(path, "hitting")
    with db.connect(path) as con:
        con.execute("INSERT INTO games (season, date, game_pk, final, home_id, away_id, home_lineup) VALUES (2026, '2026-06-01', 999, 1, 1, 2, '10 11 12 13')")
    pt.clear_cache()
    assert shares(path, "hitting").to_numpy() == pytest.approx(before.to_numpy())


def test_draw_matches_shares_and_never_repeats_a_player():
    t = pd.DataFrame({"mlb_id": range(1, 13), "pos": ["C", "OF", "C", "1B", "2B", "SS", "3B", "LF", "CF", "RF", "DH", "OF"],
                      "share": [.7, .2, .3, 1, .9, .9, .9, .9, .8, .8, .9, .3]})
    x = pt.draw(t, 9, 4000, np.random.default_rng(0))
    assert x.shape == (4000, 9)
    for i, s in zip(t["mlb_id"], t["share"]):
        assert (x == i).sum(axis=1).max() == 1 and (x == i).any(axis=1).mean() == pytest.approx(s, abs=.03)
    assert (np.isin(x, [1, 3]).sum(axis=1) == 1).all()                      # always exactly one catcher
    assert (x == pt.FILL_IN).sum() / 4000 == pytest.approx(9 - t["share"].sum(), abs=.03)


def test_weights_cover_every_feature():
    assert set(pt.weights().index) == set(pt.SPOTS) and not pt.weights()[[*pt.FEATURES, "fill_in"]].isna().any().any()


def test_parse_forty_man():
    d = mlbstats.parse_forty_man({"roster": [{"person": {"id": 5}, "position": {"abbreviation": "SS"}, "status": {"code": "D60"}}]}, "2026-06-01", 147)
    assert d.iloc[0].to_dict() == {"as_of": "2026-06-01", "team_id": 147, "mlb_id": 5, "pos": "SS", "status": "D60"}
    assert mlbstats.parse_forty_man({}, "2026-06-01", 147).empty


def test_relievers_are_told_from_starters(path):
    who = pd.DataFrame({"mlb_id": [22, 27, RELIEVER], "team_id": 1, "status": "A"})
    x = pt.features("pitching", who, average("pitching", who), 2026, "2026-06-01", path)
    assert x["starter"][0] > .8 > x["starter"][1] > .5 > .2 > x["starter"][2]          # 27 started last year only
    assert x["in_rotation"].tolist() == [1, 0, 0]
    assert x["gap"][0] < x["gap"][1] == x["gap"][2]
    score = x.to_numpy() @ pt.weights().loc["pitching", pt.FEATURES].to_numpy(float)
    assert score[0] > score[1] > score[2] + 1


def test_starter_features_ignore_what_comes_later(path):
    who = pd.DataFrame({"mlb_id": STARTERS, "team_id": 1, "status": "A"})
    before = pt.features("pitching", who, average("pitching", who), 2026, "2026-05-01", path)
    with db.connect(path) as con:
        con.execute("UPDATE workloads SET gs = 0 WHERE date >= '2026-05-01'")
        con.execute("UPDATE player_stats SET season = 2026")
        con.execute("INSERT INTO player_stats SELECT 2025, mlb_id, grp, as_of, g, gs FROM player_stats")
    after = pt.features("pitching", who, average("pitching", who), 2026, "2026-05-01", path)
    pd.testing.assert_frame_equal(before, after)


def test_hitters_get_no_starter_features(path):
    who = pd.DataFrame({"mlb_id": HITTERS, "team_id": 1, "status": "A"})
    assert (pt.features("hitting", who, average("hitting", who), 2026, "2026-06-01", path)[pt.FEATURES[-4:]] == 0).all(axis=None)


def test_works_before_any_workloads_exist(path):
    with db.connect(path) as con:
        con.execute("DROP TABLE workloads")
    assert shares(path, "pitching").sum() == pytest.approx(1 - pt.weights().loc["pitching", "fill_in"] * (1 - 60 / 162))
