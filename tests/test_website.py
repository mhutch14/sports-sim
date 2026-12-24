"""Offline tests for the web page's data files."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import daily, db, season as sn, website
from sportsim.mlb.scrapers import mlbstats



def test_pick_nine_fills_every_position_and_prefers_regulars():
    fit = {n: np.eye(9)[n % 9] for n in range(18)}
    share = {n: .9 if n < 9 else .2 for n in range(18)}
    assert sorted(website.pick_nine(list(range(18)), share, fit)) == [(n, n) for n in range(9)]


def test_pick_nine_needs_a_catcher_but_anyone_can_be_dh():
    fit = {n: np.eye(9)[min(n, 7)] for n in range(9)}                    # players 7 and 8 both play right field
    got = dict(website.pick_nine(list(range(9)), dict.fromkeys(range(9), .5), fit))
    assert got[0] == 0 and {got[7], got[8]} == {7, 8}
    with pytest.raises(ValueError):
        website.pick_nine(list(range(1, 9)), dict.fromkeys(range(9), .5), fit)


def test_order_puts_the_best_hitter_second():
    nine = [(i, 0) for i in range(9)]
    got = [i for i, _ in website.in_order(nine, {i: -i for i in range(9)})]
    assert got[1] == 0 and got[3] == 1 and sorted(got) == list(range(9))


def test_play_and_project_agree(monkeypatch):
    games = pd.DataFrame([{"home_id": h, "away_id": a} for h in sn.TEAMS for a in sn.TEAMS if h != a])
    monkeypatch.setattr(sn, "load", lambda *a: (games.iloc[:0].assign(home_score=0, away_score=0), games))
    known = (np.linspace(-.3, .3, 30), .1)
    table, total = sn.play(2027, "2027-03-24", 200, known=known)
    assert total.shape == (200, 30) and np.allclose(total.mean(axis=0), table["wins"])
    pd.testing.assert_frame_equal(table, sn.project(2027, "2027-03-24", 200, known=known))


def test_log_file_has_live_predictions_with_results(tmp_path):
    path = tmp_path / "2027.csv"
    row = dict.fromkeys(daily.COLUMNS, "") | {"logged_at": "2027-03-24T20:00:00Z", "mode": "live", "date": "2027-03-24", "game_pk": 1, "start": "x", "away": "BOS",
                                              "home": "SEA", "p_final": .53, "p_sim": .56, "p_elo": .5, "p_home_rate": .53, "runs": 7.1}
    daily.append(path, [row, {**row, "game_pk": 2}, {**row, "game_pk": 3, "mode": "replay"}])
    games = pd.DataFrame([{"game_pk": 1, "date": "2027-03-24", "final": 1, "home_score": 4, "away_score": 2},
                          {"game_pk": 2, "date": "2027-03-24", "final": 0, "home_score": None, "away_score": None}])
    with db.connect(tmp_path / "x.db") as con:
        db.write_season(con, "games", games.assign(season=2027), 2027)
    out = website.log_file(2027, path, tmp_path / "x.db")["games"]
    assert [g[1] for g in out] == [1, 2] and out[0][-2:] == [4, 2] and len(out[1]) == 10


def test_rosters_and_moves_before_the_season(monkeypatch):
    monkeypatch.setattr(mlbstats, "today", lambda: "2026-12-24")
    monkeypatch.setattr(mlbstats, "parse_teams", lambda payload: pd.DataFrame({"team_id": [147]}))
    roster = {"roster": [{"person": {"id": 1}, "position": {"abbreviation": "RF"}, "status": {"code": "A"}}]}
    monkeypatch.setattr(mlbstats, "get", lambda path, **kw: roster)
    assert mlbstats.scrape_forty_man(2027)["as_of"].tolist() == ["2026-12-24"]
    assert mlbstats.scrape_moves(2027).empty and "action" in mlbstats.scrape_moves(2027)


def test_from_november_the_next_season_is_shown():
    assert [website.upcoming(d) for d in ("2027-03-01", "2027-10-31", "2027-11-01", "2027-12-24")] == [2027, 2027, 2028, 2028]


def test_injured_players_go_last_but_keep_their_order():
    assert website.active_first([3, 1, 4, 2], {4, 2}) == [4, 2, 3, 1]


def test_update_adds_todays_rosters(monkeypatch, tmp_path):
    monkeypatch.setattr(mlbstats, "today", lambda: "2027-06-15")
    monkeypatch.setattr(mlbstats, "CSV_ROOT", tmp_path)
    monkeypatch.setattr(daily, "files_needed", lambda s: {})
    monkeypatch.setattr(website.parks, "build_season", lambda s: None)
    monkeypatch.setattr(db, "load_season", lambda s: None)
    (tmp_path / "2027").mkdir()
    path = tmp_path / "2027" / "forty_man_2027.csv"
    monkeypatch.setattr(mlbstats, "scrape_season", lambda *a, **k: pd.DataFrame({"as_of": ["2027-06-01"], "mlb_id": [1]}).to_csv(path, index=False))
    monkeypatch.setattr(mlbstats, "scrape_forty_man", lambda s, days: pd.DataFrame({"as_of": days, "mlb_id": [1]}))
    website.update(2027)
    assert pd.read_csv(path)["as_of"].tolist() == ["2027-06-01", "2027-06-15"]
