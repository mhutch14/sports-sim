"""Offline tests for day-by-day rosters."""

import pandas as pd
import pytest

from sportsim.mlb import db
from sportsim.mlb.rosters import Rosters
from sportsim.mlb.scrapers import mlbstats

NYY, BOS, FARM = 147, 111, 531


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "r.db"
    actives = [(d, t, i, pos) for d, rows in (("2024-04-01", ((NYY, 1, "P"), (NYY, 2, "P"), (NYY, 9, "SS"), (BOS, 3, "P"))),
                                              ("2024-05-01", ((NYY, 1, "P"), (BOS, 3, "P")))) for t, i, pos in rows]
    moves = [("2024-04-10", 1, "out", NYY), ("2024-04-10", 4, "in", NYY), ("2024-04-20", 1, "in", NYY), ("2024-04-20", 4, "out", NYY),
             ("2024-04-15", 3, "trade", NYY), ("2024-04-15", 5, "trade", NYY), ("2024-04-12", 9, "out", NYY),
             ("2024-04-01", 2, "out", NYY), ("2024-04-25", 2, "in", NYY), ("2024-04-25", 2, "out", NYY)]
    with db.connect(p) as con:
        pd.DataFrame(actives, columns=["as_of", "team_id", "mlb_id", "pos"]).assign(season=2024).to_sql("actives", con, index=False)
        pd.DataFrame(moves, columns=["date", "mlb_id", "action", "team_id"]).assign(season=2024).to_sql("moves", con, index=False)
        pd.DataFrame([(i, "SS" if i == 9 else "P") for i in range(1, 10)], columns=["mlb_id", "position"]).assign(season=2024).to_sql("people", con, index=False)
    return p


def test_moves_count_from_their_date(path):
    r = Rosters(2024, path)
    assert r.pitchers(NYY, "2024-04-09") == (1, 2)               # moves on the snapshot's own day are already in it
    assert r.pitchers(NYY, "2024-04-10") == (2, 4)
    assert r.pitchers(NYY, "2024-04-20") == (1, 2, 3)


def test_trades_keep_a_players_status(path):
    r = Rosters(2024, path)
    assert r.pitchers(BOS, "2024-04-14") == (3,) and r.pitchers(BOS, "2024-04-15") == ()
    assert 5 not in r.pitchers(NYY, "2024-04-30")                # was not active before the trade


def test_new_month_starts_from_the_real_roster(path):
    assert Rosters(2024, path).pitchers(NYY, "2024-05-02") == (1,)
    assert Rosters(2024, path).pitchers(NYY, "2024-03-28") == (1, 2)     # before the first one: use the first


def test_monthly_rosters_when_daily_is_off(path):
    assert Rosters(2024, path, daily=False).pitchers(NYY, "2024-04-30") == (1, 2)


def test_missing_moves_or_rosters(path):
    with db.connect(path) as con:
        con.execute("DROP TABLE moves")
    assert Rosters(2024, path).pitchers(NYY, "2024-04-30") == (1, 2)
    assert Rosters(1999, path).pitchers(NYY, "1999-04-30") == ()


def test_only_downloads_what_was_asked_for(tmp_path, monkeypatch):
    monkeypatch.setattr(mlbstats, "SCRAPES", {n: lambda s: pd.DataFrame({"x": [s]}) for n in ("games", "moves", "people")})
    assert mlbstats.scrape_season(2026, tmp_path, only=["moves"]) == ["moves"]
    assert mlbstats.scrape_season(2026, tmp_path) == ["games", "people"]
    assert mlbstats.scrape_season(2026, tmp_path, refresh=True, only=["games", "moves"]) == ["games", "moves"]


def test_parse_moves():
    def tx(kind, text, old=None, new=None, person=7):
        t = {"typeCode": kind, "description": text, "date": "2024-04-10", "person": {"id": person} if person else {}}
        return t | ({"fromTeam": {"id": old}} if old else {}) | ({"toTeam": {"id": new}} if new else {})
    cases = [
        (tx("SC", "New York Yankees placed RHP A B on the 15-day injured list.", new=NYY), ("out", NYY)),
        (tx("SC", "New York Yankees activated RHP A B from the 15-day injured list.", new=NYY), ("in", NYY)),
        (tx("SC", "New York Yankees transferred RHP A B from the 15-day injured list to the 60-day injured list.", new=NYY), None),
        (tx("SC", "Scranton placed RHP A B on the 7-day injured list.", new=FARM), None),
        (tx("CU", "recalled", FARM, NYY), ("in", NYY)),
        (tx("OPT", "optioned", NYY, FARM), ("out", NYY)),
        (tx("DES", "designated for assignment", new=NYY), ("out", NYY)),
        (tx("TR", "traded", NYY, BOS), ("trade", BOS)),
        (tx("TR", "traded", NYY, BOS, person=None), None),
        (tx("SFA", "signed free agent RHP A B to a minor league contract.", new=NYY), None),
        (tx("SFA", "signed free agent RHP A B.", new=NYY), ("in", NYY)),
        (tx("ASG", "sent on a rehab assignment", NYY, FARM), None),
    ]
    for t, want in cases:
        d = mlbstats.parse_moves({"transactions": [t]}, {NYY, BOS})
        assert [tuple(r) for r in d[["action", "team_id"]].to_numpy()] == ([want] if want else []), t["description"]
