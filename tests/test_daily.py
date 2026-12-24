"""Offline tests for the daily prediction log."""

import subprocess
from datetime import datetime, timezone

import pandas as pd
import pytest

from sportsim.mlb import backtest, daily, db
from sportsim.mlb.scrapers import mlbstats

NYY, BOS = 147, 111
NINE = " ".join(map(str, range(1, 10)))
GAME = {"game_pk": 5, "date": "2027-05-02", "start": "2027-05-02T23:05:00Z", "seen": "20270502_200000", "state": "P", "loose_start": False,
        "venue_id": 3, "home_id": BOS, "away_id": NYY, "home_sp": 50, "away_sp": 60, "home_lineup": NINE, "away_lineup": NINE,
        "temp": None, "wind": None, "wind_to": None}
BEFORE, AFTER = (datetime(2027, 5, 2, h, tzinfo=timezone.utc) for h in (20, 23))
AFTER = AFTER.replace(minute=6)


def row(pk=5, date="2027-05-02", p=.6, **more):
    return {**dict.fromkeys(daily.COLUMNS), "logged_at": f"{date}T20:00:00Z", "mode": "live", "date": date, "game_pk": pk, "start": f"{date}T23:05:00Z",
            "p_final": p, "p_sim": p, "p_elo": .5, "p_home_rate": .53, "runs": 9.0, "model": "m1", "away_sp": 60, "home_sp": 50,
            "away_lineup": NINE, "home_lineup": NINE, **more}


# ---- which games ---------------------------------------------------------------- #
@pytest.mark.parametrize("change, now, ok", [
    ({}, BEFORE, True), ({}, AFTER, False), ({"loose_start": True}, AFTER, True), ({"state": "I"}, BEFORE, False), ({"state": "D"}, BEFORE, False),
    ({"home_lineup": ""}, BEFORE, False), ({"away_lineup": "1 2 3"}, BEFORE, False), ({"home_sp": None}, BEFORE, False)])
def test_only_games_with_lineups_that_have_not_started(change, now, ok):
    assert daily.ready(GAME | change, now) is ok


def test_parse_pregame():
    side = {"battingOrder": list(range(1, 10))}
    feed = {"metaData": {"timeStamp": "20270502_200000"},
            "gameData": {"game": {"pk": 5, "gameNumber": 1}, "datetime": {"dateTime": "2027-05-02T23:05:00Z", "officialDate": "2027-05-02"},
                         "status": {"codedGameState": "P", "startTimeTBD": False}, "venue": {"id": 3}, "weather": {},
                         "teams": {"home": {"id": BOS}, "away": {"id": NYY}}, "probablePitchers": {"home": {"id": 50}, "away": {"id": 60}}},
            "liveData": {"boxscore": {"teams": {"home": side, "away": side}}}}
    assert mlbstats.parse_pregame(feed) == GAME
    feed["gameData"] |= {"weather": {"temp": "71", "wind": "8 mph, Out To CF"}, "probablePitchers": {}}
    g = mlbstats.parse_pregame(feed)
    assert (g["temp"], g["wind"], g["wind_to"], g["home_sp"]) == (71, 8, "Out To CF", None)


@pytest.fixture
def one_game(monkeypatch):
    """MLB's schedule with GAME on it, and a stand-in for the simulation."""
    feed = dict(GAME)
    monkeypatch.setattr(mlbstats, "scheduled", lambda date: [5])
    monkeypatch.setattr(mlbstats, "pregame", lambda pk, at=None: dict(feed))
    monkeypatch.setattr(daily, "predict", lambda games, *a: [{k: v for k, v in row().items() if k not in ("logged_at", "mode", "model")} for _ in games])
    return feed


def test_a_game_is_logged_once(tmp_path, one_game):
    path = tmp_path / "log" / "2027.csv"
    one_game["home_lineup"] = ""
    added, waiting = daily.log_day(path, "2027-05-02", at=BEFORE)
    assert not added and [g["game_pk"] for g in waiting] == [5] and not path.exists()
    one_game["home_lineup"] = NINE
    assert len(daily.log_day(path, "2027-05-02", at=BEFORE)[0]) == 1
    before = path.read_bytes()
    one_game["home_sp"] = 51                                     # a late change doesn't touch what is saved
    assert daily.log_day(path, "2027-05-02", at=BEFORE) == ([], [])
    assert path.read_bytes() == before


def test_started_games_are_not_logged(tmp_path, one_game):
    assert daily.log_day(tmp_path / "x.csv", "2027-05-02", at=AFTER) == ([], [])


def test_replay_ignores_lineups_announced_later(tmp_path, one_game):
    one_game["seen"] = "20270502_213000"
    added, waiting = daily.log_day(tmp_path / "x.csv", "2027-05-02", at=BEFORE)
    assert not added and len(waiting) == 1


# ---- the log ------------------------------------------------------------------------ #
def test_append_only_adds(tmp_path):
    path = tmp_path / "log.csv"
    daily.append(path, [row(1), row(2)])
    before = path.read_bytes()
    assert [r["game_pk"] for r in daily.append(path, [row(2, p=.9), row(3), row(2, "2027-05-03")])] == [3, 2]
    assert path.read_bytes().startswith(before)
    assert len(daily.read_log(path)) == 4


def test_first_of_two_machines_counts(tmp_path):
    path = tmp_path / "log.csv"
    daily.append(path, [row(1, p=.7, logged_at="2027-05-02T21:00:00Z")])
    with open(path, "a") as f:                                   # another machine's line, merged in later
        pd.DataFrame([row(1, p=.6, logged_at="2027-05-02T20:00:00Z")])[daily.COLUMNS].to_csv(f, header=False, index=False)
    assert daily.read_log(path)["p_final"].tolist() == [.6]


def test_changing_a_committed_line_is_refused(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path, check=True, capture_output=True)
    path = tmp_path / "log.csv"
    git("init")
    daily.append(path, [row(1, p=.61)])
    daily.check_untouched(path)                                  # not committed yet
    git("add", "log.csv")
    git("-c", "commit.gpgsign=false", "commit", "-m", "x")
    daily.append(path, [row(2)])
    daily.check_untouched(path)                                  # adding is fine
    path.write_text(path.read_text().replace("0.61", "0.71"))
    with pytest.raises(SystemExit, match="1 saved line"):
        daily.check_untouched(path)


def test_model_version_follows_the_model_only(tmp_path):
    (tmp_path / "sim").mkdir()
    (tmp_path / "sim" / "engine.py").write_bytes(b"a = 1\nb = 2\n")
    (tmp_path / "daily.py").write_text("x")
    first = daily.model_version(tmp_path)
    (tmp_path / "daily.py").write_text("y")
    (tmp_path / "sim" / "engine.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    assert daily.model_version(tmp_path) == first
    (tmp_path / "weights.csv").write_text("1")
    assert daily.model_version(tmp_path) != first


# ---- scores ----------------------------------------------------------------------------- #
def test_results_leave_out_moved_and_unfinished_games():
    log = pd.DataFrame([row(1), row(2), row(3), row(4)])
    real = {"away_lineup": NINE, "home_lineup": NINE, "home_sp": 50.0}
    games = pd.DataFrame([{"game_pk": 1, "date": "2027-05-02", "final": 1, "home_score": 3, "away_score": 2, "away_sp": 60.0, **real},
                          {"game_pk": 2, "date": "2027-05-03", "final": 1, "home_score": 3, "away_score": 2, "away_sp": 60.0, **real},
                          {"game_pk": 3, "date": "2027-05-02", "final": 0, "home_score": None, "away_score": None, "away_sp": None, **real},
                          {"game_pk": 4, "date": "2027-05-02", "final": 1, "home_score": 0, "away_score": 2, "away_sp": 61.0, **real}])
    d = daily.results(log, games)
    assert d["game_pk"].tolist() == [1, 4]
    assert d["home_win"].tolist() == [1, 0] and d["actual_runs"].tolist() == [5, 2]
    assert d["changed"].tolist() == [False, True]


def test_score_prints_every_rival(tmp_path, capsys):
    path = tmp_path / "log.csv"
    days = [f"2027-05-{d:02d}" for d in range(1, 21)]
    daily.append(path, [row(i, d, p=.4 + .01 * i, runs=8 + i % 3) for i, d in enumerate(days)])
    games = pd.DataFrame([{"game_pk": i, "date": d, "final": 1, "home_score": 3 + i % 4, "away_score": 2 + i % 2 * 3, "home_sp": 50, "away_sp": 60,
                           "home_lineup": NINE, "away_lineup": NINE} for i, d in enumerate(days)])
    daily.score(path, games)
    text = capsys.readouterr().out
    assert "20 games logged, 20 scored" in text and all(n in text for n in ("sim + Elo over elo", "sim over home team", "too few"))


# ---- data ------------------------------------------------------------------------------------ #
def test_files_needed_follow_the_model(monkeypatch):
    monkeypatch.setattr(mlbstats, "SCRAPES", {"park_splits": None})
    need = daily.files_needed(2027)
    assert min(need) == daily.ELO_FROM and max(need) == 2026 and need[2021] == ["games"] and need[2022] == ["games", "park_splits"]
    monkeypatch.setattr(mlbstats, "SCRAPES", {"park_splits": None, "park_sides": None})
    need = daily.files_needed(2027)
    assert all("park_sides" in need[s] for s in range(2022, 2027)) and "park_sides" not in need[2021]


def test_monthly_files_are_due_once_a_month():
    due = daily.month_due
    assert due(2027, "2027-06-10", "") and due(2027, "2027-03-28", "2027-03-27")
    assert not due(2027, "2027-06-10", "2027-06-09") and not due(2027, "2027-06-10", "2027-06-01")
    assert due(2027, "2027-06-03", "2027-05-31")                 # the 1st was skipped


def test_update_stamp_waits_for_late_games(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(mlbstats, "CSV_ROOT", tmp_path)
    monkeypatch.setattr(mlbstats, "today", lambda: "2027-06-10")
    monkeypatch.setattr(mlbstats, "scrape_season", lambda s, refresh=False, only=(): asked.append((s, tuple(only))) or [])
    monkeypatch.setattr(daily, "_loaded", lambda s, files: True)
    monkeypatch.setattr(db, "load_season", lambda s: None)
    monkeypatch.setattr(daily.parks, "build_season", lambda s: None)
    (tmp_path / "2027").mkdir()
    late = {"found": pd.DataFrame({"x": [1]})}
    monkeypatch.setattr(db, "query", lambda *a, **k: late["found"])
    daily.update(2027)
    assert not (tmp_path / "2027" / "updated.txt").exists()
    late["found"] = pd.DataFrame()
    daily.update(2027)
    assert (tmp_path / "2027" / "updated.txt").read_text() == "2027-06-10"
    n = len([a for a in asked if a[0] == 2027])
    daily.update(2027)
    assert len([a for a in asked if a[0] == 2027]) == n          # done for today


def test_replay_database_knows_nothing_from_that_day_on(tmp_path):
    src = tmp_path / "all.db"
    tables = {
        "games": [{"season": 2026, "game_pk": i, "date": d, "final": 1, "home_score": 1, "away_score": 2, "home_lineup": NINE, "away_lineup": NINE,
                   "home_sp": 1, "away_sp": 2} for i, d in enumerate(("2026-06-09", "2026-06-10"))],
        "workloads": [{"season": 2026, "date": d, "mlb_id": 1} for d in ("2026-06-09", "2026-06-10")],
        "moves": [{"season": 2026, "date": d, "mlb_id": 1} for d in ("2026-06-10", "2026-06-11")],
        "player_stats": [{"season": s, "as_of": a} for s, a in ((2025, "final"), (2026, "2026-06-01"), (2026, "2026-07-01"), (2026, "final"))],
        "park_splits": [{"season": 2026, "team_id": 1, "team": "A", "venue_id": 1, "venue": "V", "split": "home", "pa": 9}],
        "people": [{"season": 2026, "mlb_id": 1}],
        "fielding": [{"season": 2025, "mlb_id": 1}, {"season": 2026, "mlb_id": 1}]}
    with db.connect(src) as con:
        for t, rows in tables.items():
            pd.DataFrame(rows).to_sql(t, con, index=False)
    known = daily.as_known("2026-06-10", tmp_path / "known.db", src)

    def q(sql):
        return db.query(sql, db_path=known).to_numpy().tolist()
    assert q("SELECT final, home_score IS NULL, home_lineup IS NULL FROM games ORDER BY date") == [[1, 0, 0], [0, 1, 1]]
    assert q("SELECT date FROM workloads") == [["2026-06-09"]] and q("SELECT date FROM moves") == [["2026-06-10"]]
    assert q("SELECT season, as_of FROM player_stats") == [[2025, "final"], [2026, "2026-06-01"]]
    assert q("SELECT pa FROM park_splits") == [[0]] and q("SELECT season FROM fielding") == [[2025]] and len(q("SELECT * FROM people")) == 1
    assert len(db.query("SELECT * FROM fielding", db_path=src)) == 2


# ---- first days of a season ---------------------------------------------------------------------- #
def test_teams_that_have_not_played_yet_get_zeros():
    d = mlbstats.fill_teams(mlbstats.parse_splits({"stats": []}, "hitting"), [NYY, BOS])
    assert len(d) == 4 and d["pa"].sum() == 0 and set(d["split"]) == {"home", "away"}


def test_elo_is_pulled_back_before_the_first_game(tmp_path):
    path = tmp_path / "e.db"
    with db.connect(path) as con:
        pd.DataFrame([{"season": 2026, "game_pk": 1, "date": "2026-09-01", "home_id": BOS, "away_id": NYY, "home_score": 5, "away_score": 1, "final": 1}]
                     ).to_sql("games", con, index=False)
    end = backtest.elo([], before="2026-10-01", db_path=path)[1][BOS] - 1500
    assert backtest.elo([], before="2027-03-24", db_path=path)[1][BOS] - 1500 == pytest.approx(end * backtest.ELO_CARRY)
    assert backtest.elo([], db_path=path)[1][BOS] - 1500 == pytest.approx(end)
