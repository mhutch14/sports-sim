"""Offline tests for matchups, projections, the game engine and the scoring of predictions."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import backtest, db, matchup, parks, projections as proj
from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.scrapers import mlbstats
from sportsim.mlb.sim import engine, setup

LEAGUE = np.array([.22, .085, .011, .14, .043, .004, .030, .467])


def lineup_chances(away=LEAGUE, home=LEAGUE, games=1):
    c = np.empty((games, 2, 3, 9, 8))
    c[:, 0], c[:, 1] = away, home
    return c


BF = np.full((1, 2), 22.0)


# ---- matchup ---------------------------------------------------------------- #
def test_average_pitcher_changes_nothing():
    batter = LEAGUE * np.array([1.2, 1, 1, .9, 1, 1, 1.3, 1])
    batter /= batter.sum()
    assert matchup.combine(batter, LEAGUE, LEAGUE) == pytest.approx(batter)


def test_strikeout_pitcher_meets_strikeout_hitter():
    p = LEAGUE.copy()
    p[1:] *= .70 / .78
    p[0] = .30
    both = matchup.combine(p, p, LEAGUE)
    assert both.sum() == pytest.approx(1)
    assert both[0] == pytest.approx(.394, abs=.005)


def test_platoon_table_finds_only_the_interaction():
    """If lefty batters are simply better, with no platoon effect, every multiplier is 1."""
    rows = []
    for bats, good in (("L", 1.2), ("R", 1.0)):
        for vs, n in (("L", 3000), ("R", 9000)):
            rows.append({"bats": bats, "vs": vs, "pa": n, **{o: n * v for o, v in zip(OUTCOMES, LEAGUE)}})
            rows[-1]["hr"] *= good
            rows[-1]["out"] -= n * LEAGUE[6] * (good - 1)
    assert matchup.platoon_table(pd.DataFrame(rows)) == pytest.approx(1, abs=1e-9)


# ---- engine ----------------------------------------------------------------- #
def test_average_teams_look_like_baseball():
    s = engine.simulate(lineup_chances(), BF, sims=20000)[0]
    assert (s[:, 0] != s[:, 1]).all()                              # no ties
    assert 3.9 < s.mean() < 5.0                                    # runs per team
    assert abs((s[:, 1] > s[:, 0]).mean() - .5) < .02              # no home edge unless given one
    assert .24 < (abs(s[:, 0] - s[:, 1]) == 1).mean() < .33        # one-run games


def test_better_lineup_wins_more_and_seed_repeats():
    slugger = LEAGUE.copy()
    slugger[6] += .02
    slugger[7] -= .02
    a = engine.simulate(lineup_chances(home=slugger), BF, sims=5000, seed=3)
    assert (a[0, :, 1] > a[0, :, 0]).mean() > .6
    assert (a == engine.simulate(lineup_chances(home=slugger), BF, sims=5000, seed=3)).all()


def test_home_team_leading_skips_the_bottom_of_the_ninth():
    """Away always strikes out; home homers half the time, so it bats 8 innings, not 9."""
    never = np.eye(8)[0]
    half = (np.eye(8)[0] + np.eye(8)[6]) / 2
    s = engine.simulate(lineup_chances(never, half), BF, sims=4000)[0]
    assert s[:, 0].mean() < .1                                     # only dropped third strikes
    assert s[:, 1].mean() == pytest.approx(8 * 3, rel=.03)         # 3 HR per 3 outs, 8 innings


def test_walk_off_ends_the_game():
    """In a homer-or-strikeout league, a walk-off stops at a one-run lead; a road win needn't."""
    half = (np.eye(8)[0] + np.eye(8)[6]) / 2
    s = engine.simulate(lineup_chances(half, half), BF, sims=8000)[0]
    margin = s[:, 1] - s[:, 0]
    assert (margin[margin > 0] == 1).mean() > 2 * (margin[margin < 0] == -1).mean()


def test_bullpen_replaces_a_short_starter():
    c = lineup_chances()
    c[:, 0, engine.STARTER] = np.eye(8)[0]                         # away can't touch the home starter
    long = engine.simulate(c, np.array([[27.0, 22.0]]), sims=4000)[0, :, 0].mean()
    short = engine.simulate(c, np.array([[9.0, 22.0]]), sims=4000)[0, :, 0].mean()
    assert short > long + 1


def test_transitions_are_possible():
    t = engine.transitions()
    outs_before = np.arange(3)[None, None, :, None]
    assert (t[..., 1] >= outs_before).all() and (t[..., 1] <= 3).all()
    runners = np.array([bin(b).count("1") for b in range(8)])
    after = np.where(t[..., 1] == 3, 0, runners[t[..., 0]])
    assert (t[..., 2] >= 0).all() and (t[..., 2] <= runners[None, :, None, None] + 1).all()
    assert (after + t[..., 2] <= runners[None, :, None, None] + 1).all()     # nobody appears from nowhere


# ---- projections -------------------------------------------------------------- #
def stat_row(season, as_of, mlb_id, hr, grp="hitting", pa=600):
    return {"season": season, "as_of": as_of, "mlb_id": mlb_id, "grp": grp, "team_id": 1, "g": 150, "gs": 0, "pa": pa,
            "r": 70, "h": 100 + hr, "doubles": 25, "triples": 2, "hr": hr, "bb": 50, "so": 130, "hbp": 5}


@pytest.fixture
def player_db(tmp_path):
    path = tmp_path / "p.db"
    final = [stat_row(s, "final", i, hr) for s in (2024, 2025) for i, hr in ((1, 45), (2, 5), (3, 20))]
    final += [stat_row(2026, "final", 1, 0), stat_row(2026, "2026-06-01", 1, 25, pa=230), stat_row(2026, "2026-06-01", 3, 6, pa=230)]
    people = pd.DataFrame([{"season": s, "mlb_id": i, "name": str(i), "bats": "R", "throws": "R", "position": "1B",
                            "birth_date": b} for s in (2024, 2025, 2026) for i, b in ((1, "1998-01-01"), (2, "1998-01-01"), (3, "1998-01-01"))])
    pf = pd.DataFrame([{"season": s, "team_id": 1, **dict.fromkeys(parks.PF_COLS, 1.0)} for s in (2024, 2025, 2026)])
    with db.connect(path) as con:
        for name, df in (("player_stats", pd.DataFrame(final)), ("people", people), ("park_factors", pf)):
            df.to_sql(name, con, index=False)
    proj.clear_cache()
    yield path
    proj.clear_cache()


def test_projections_rank_players_and_sum_to_one(player_db):
    p = proj.project("hitting", 2026, ids=[1, 2, 3, 99], db_path=player_db)
    assert p.sum(axis=1).to_numpy() == pytest.approx(1)
    assert p.loc[1, "p_hr"] > p.loc[3, "p_hr"] > p.loc[2, "p_hr"]
    assert p.loc[1, "p_hr"] < 45 / 600                             # pulled toward average
    assert p.loc[99, "p_so"] > p["p_so"].drop(99).mean()           # newcomers strike out more


def test_projections_never_see_the_future(player_db):
    """Player 1 finishes 2026 with 0 HR. Nothing projected during 2026 may know that."""
    before = proj.project("hitting", 2026, ids=[1], db_path=player_db)
    june = proj.project("hitting", 2026, as_of="2026-06-01", ids=[1], db_path=player_db)
    with db.connect(player_db) as con:
        con.execute("UPDATE player_stats SET hr = 60, h = 160 WHERE season = 2026 AND as_of = 'final'")
        con.execute("UPDATE park_factors SET pf_hr = 5 WHERE season = 2026")
    proj.clear_cache()
    pd.testing.assert_frame_equal(before, proj.project("hitting", 2026, ids=[1], db_path=player_db))
    pd.testing.assert_frame_equal(june, proj.project("hitting", 2026, as_of="2026-06-01", ids=[1], db_path=player_db))
    assert june.loc[1, "p_hr"] > before.loc[1, "p_hr"]             # but his hot start does count


def test_snapshot_used_is_never_later_than_the_game():
    s = setup.Season.__new__(setup.Season)
    s.snapshots, s.features = ["2026-05-01", "2026-06-01"], {"in_season"}
    assert [s.as_of(d) for d in ("2026-04-10", "2026-05-01", "2026-05-31", "2026-09-20")] == \
        [None, "2026-05-01", "2026-05-01", "2026-06-01"]


# ---- judging predictions -------------------------------------------------------- #
def test_calibration_slope_spots_overconfidence():
    rng = np.random.default_rng(0)
    p = rng.uniform(.3, .7, 200000)
    y = (rng.random(len(p)) < p).astype(float)
    bold = 1 / (1 + np.exp(-2 * np.log(p / (1 - p))))
    assert backtest.calibration_slope(p, y) == pytest.approx(1, abs=.05)
    assert backtest.calibration_slope(bold, y) == pytest.approx(.5, abs=.05)
    assert backtest.log_loss(p, y).mean() < backtest.log_loss(bold, y).mean()


def test_elo_predicts_before_it_updates(tmp_path):
    path = tmp_path / "e.db"
    g = pd.DataFrame([{"season": 2026, "game_pk": i, "date": f"2026-04-{i:02d}", "final": 1, "home_id": 1, "away_id": 2,
                       "home_score": 5, "away_score": 1} for i in range(1, 11)])
    with db.connect(path) as con:
        g.to_sql("games", con, index=False)
    p, rating = backtest.elo([2026], db_path=path)
    assert p["elo"].iloc[0] == pytest.approx(backtest.elo_chance(1500, 1500))
    assert p["elo"].is_monotonic_increasing
    assert rating[1] > 1500 > rating[2]
    assert backtest.elo([2026], before="2026-04-01", db_path=path)[1] == {}


def test_parse_games_keeps_lineups_and_drops_postponed():
    def game(pk, state):
        side = {"team": {"id": 1}, "score": 3, "probablePitcher": {"id": 50}}
        return {"gamePk": pk, "officialDate": "2026-05-01", "venue": {"id": 7}, "status": {"codedGameState": state, "abstractGameState": "Final"},
                "teams": {"home": side, "away": side}, "lineups": {"homePlayers": [{"id": i} for i in range(9)]}}
    g = mlbstats.parse_games({"dates": [{"games": [game(1, "F"), game(2, "D")]}]})
    assert list(g["game_pk"]) == [1]
    assert setup.ids(g.loc[0, "home_lineup"]) == list(range(9)) and setup.ids(g.loc[0, "away_lineup"]) == []
