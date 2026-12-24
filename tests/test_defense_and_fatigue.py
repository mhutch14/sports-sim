"""Offline tests for fielding, base-running and tired bullpens."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, defense, fatigue
from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.scrapers import mlbstats, savant
from sportsim.mlb.sim import engine

LEAGUE = np.array([.22, .085, .011, .14, .043, .004, .030, .467])
BF = np.full((1, 2), 22.0)
LINEUP = tuple(range(1, 10))         # player n fields position n + 1; 9 is the DH


def chances(away=LEAGUE):
    c = np.empty((1, 2, 3, 9, 8))
    c[:, 0], c[:, 1] = away, LEAGUE
    return c


@pytest.fixture
def field_db(tmp_path):
    path = tmp_path / "f.db"
    fielding, running, stats, people = [], [], [], []
    for season in (2024, 2025):
        for i in range(1, 21):       # 11-20 are average players at the same positions
            slot = (i - 1) % 10
            outs = {f"outs_{p}": 3600 if slot == p - 2 else 0 for p in range(2, 10)}
            fielding.append({"season": season, "mlb_id": i, "glove": 15.0 if i == 5 else 0.0, "framing": 12.0 if i == 1 else 0.0,
                             "catching": 0.0, **outs})
            running.append({"season": season, "mlb_id": i, "runs": 8.0 if i == 7 else 0.0, "chances": 100})
            stats.append({"season": season, "mlb_id": i, "grp": "hitting", "as_of": "final", "team_id": 1 if i < 11 else 2, "pa": 600})
        stats += [{"season": season, "mlb_id": 50 + t, "grp": "pitching", "as_of": "final", "team_id": t, "pa": 6000} for t in (1, 2)]
    people = [{"season": 2025, "mlb_id": i, "position": "DH" if i == 9 else "1B"} for i in (9, 99)]
    with db.connect(path) as con:
        for name, rows in (("fielding", fielding), ("running", running), ("player_stats", stats), ("people", people)):
            pd.DataFrame(rows).to_sql(name, con, index=False)
    defense.clear_cache()
    yield path
    defense.clear_cache()


# ---- fielding and running ------------------------------------------------------ #
def test_positions_follow_past_seasons_in_any_batting_order(field_db):
    assert defense.positions(LINEUP, 2026, field_db) == tuple(range(9))
    assert defense.positions(LINEUP[::-1], 2026, field_db) == tuple(range(9))[::-1]


def test_newcomer_gets_his_listed_position(field_db):
    lineup = (1, 99, *range(3, 10))                                # 99 replaces the first baseman
    assert defense.positions(lineup, 2026, field_db)[1] == 1


def test_good_players_help_their_lineup(field_db):
    good = defense.lineup_runs(LINEUP, 2026, field_db)
    plain = defense.lineup_runs((11, 12, 13, 14, 15, 16, 17, 18, 19), 2026, field_db)
    assert good["glove"] > plain["glove"] and good["framing"] > plain["framing"] and good["running"] > plain["running"]
    assert 0 < good["glove"] < 15 / 144                            # less than his past runs per game: shrunk


def test_only_past_seasons_count(field_db):
    before = defense.lineup_runs(LINEUP, 2026, field_db)
    with db.connect(field_db) as con:
        pd.DataFrame([{"season": 2026, "mlb_id": 5, "glove": -40.0, "framing": 0, "catching": 0,
                       **{f"outs_{p}": 3000 if p == 6 else 0 for p in range(2, 10)}}]).to_sql("fielding", con, if_exists="append", index=False)
        pd.DataFrame([{"season": 2026, "mlb_id": 7, "runs": -20.0, "chances": 90}]).to_sql("running", con, if_exists="append", index=False)
    defense.clear_cache()
    assert defense.lineup_runs(LINEUP, 2026, field_db) == before


def test_pitchers_are_credited_with_their_old_fielders(field_db):
    glove, framing = defense.team_history(2026, field_db)
    assert glove[51] > 0 > glove[52] and framing[51] > 0 > framing[52]


def test_missing_tables_mean_average_everything(tmp_path):
    path = tmp_path / "empty.db"
    with db.connect(path) as con:
        pd.DataFrame([{"season": 2025, "mlb_id": 1, "position": "C"}]).to_sql("people", con, index=False)
    defense.clear_cache()
    assert set(defense.lineup_runs(LINEUP, 2026, path).values()) == {0.0}
    assert (fatigue.Workloads(2026, path).available([1, 2], "2026-05-01") == 1).all()
    defense.clear_cache()


def test_shift_takes_off_the_runs_it_says():
    base = engine.simulate(chances(), BF, sims=60000)[0, :, 0].mean()
    for saved in ({"glove": .5}, {"framing": .5}):
        p = defense.shift(LEAGUE, **saved)
        assert p.sum() == pytest.approx(1) and (p > 0).all()
        assert base - engine.simulate(chances(p), BF, sims=60000)[0, :, 0].mean() == pytest.approx(.5, abs=.12)
    assert defense.shift(LEAGUE, glove=.5)[OUTCOMES.index("hr")] == LEAGUE[OUTCOMES.index("hr")]


def test_running_edge_is_worth_its_runs():
    def away_runs(edge):
        return engine.simulate(chances(), BF, sims=60000, running=np.array([[edge, 0.0]]))[0, :, 0].mean()
    base = engine.simulate(chances(), BF, sims=60000)[0, :, 0].mean()
    assert away_runs(0.0) == base
    assert away_runs(.3) - base == pytest.approx(.3, abs=.1)
    assert away_runs(-.3) - base == pytest.approx(-.3, abs=.1)


# ---- tired bullpens --------------------------------------------------------------- #
def test_tired_relievers_are_less_available(tmp_path):
    path = tmp_path / "w.db"
    rows = [("2026-06-09", 1, 30), ("2026-06-09", 2, 10), ("2026-06-07", 3, 10), ("2026-06-10", 4, 40), ("2026-06-01", 5, 40)]
    with db.connect(path) as con:
        pd.DataFrame(rows, columns=["date", "mlb_id", "pitches"]).assign(season=2026).to_sql("workloads", con, index=False)
    a = fatigue.Workloads(2026, path).available([1, 2, 3, 4, 5], "2026-06-10")
    assert a[0] < a[1] < a[2] < 1
    assert a[3] == a[4] == 1                                       # today's own pitches aren't known; last week's don't matter


def test_next_best_arm_steps_up():
    late, other = fatigue.split_roles(np.array([1, 1, 1, 1, 1.0]), 3)
    assert late == pytest.approx([1 / 3] * 3 + [0, 0]) and other == pytest.approx([0, 0, 0, .5, .5])
    late, other = fatigue.split_roles(np.array([0, 1, 1, 1, 1.0]), 3)
    assert late == pytest.approx([0, 1 / 3, 1 / 3, 1 / 3, 0]) and other == pytest.approx([0, 0, 0, 0, 1])
    late, other = fatigue.split_roles(np.array([.5, .5]), 3)       # tiny bullpen: same arms do both jobs
    assert late.sum() == pytest.approx(1) and other.sum() == pytest.approx(1)


# ---- parsing ------------------------------------------------------------------------- #
def test_parsing():
    outs = ",".join(savant.FIELD_OUTS)
    text = f"id,inf_of_runs,framing_runs,throwing_runs,blocking_runs,{outs}\n7,,5.5,1.5,-0.5,2000,0,0,0,0,0,0,0\n8,3.25,,,,0,0,900,0,0,0,0,0\n"
    f = savant.parse_fielding(text, 2024).set_index("mlb_id")
    assert f.loc[7, ["glove", "framing", "catching"]].tolist() == [0, 5.5, 1] and f.loc[8, "glove"] == 3.25
    with pytest.raises(ValueError, match="lacks"):
        savant.parse_running("player_id\n1\n", 2024)
    split = {"team": {"id": 1}, "player": {"id": 9}, "stat": {"gamesStarted": 0, "numberOfPitches": 17, "battersFaced": 4}}
    w = mlbstats.parse_workloads({"stats": [{"totalSplits": 1, "splits": [split]}]}, "2026-06-01")
    assert w.to_dict("records") == [{"date": "2026-06-01", "team_id": 1, "mlb_id": 9, "gs": 0, "pitches": 17, "bf": 4}]
    with pytest.raises(ValueError, match="cut the list off"):
        mlbstats.parse_workloads({"stats": [{"totalSplits": 2, "splits": [split]}]}, "2026-06-01")
