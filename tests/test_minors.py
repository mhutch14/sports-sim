"""Offline tests for minor-league stats in the projections."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, parks, projections as proj
from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.scrapers import mlbstats

DAY = "2026-06-01"
LINE = {"g": 130, "gs": 0, "pa": 550, "h": 130, "doubles": 25, "triples": 2, "hr": 18, "bb": 50, "so": 125, "hbp": 5}
STAR = {**LINE, "h": 165, "hr": 35, "bb": 75, "so": 80}
HALF = {k: v // 3 for k, v in STAR.items()}


@pytest.fixture
def path(tmp_path):
    """1 is an MLB regular, 2 a Triple-A star, 3 a Triple-A average hitter, 4 a High-A star, 5 a star from June on only."""
    p = tmp_path / "m.db"
    stats = [{**LINE, "season": 2025, "as_of": "final", "mlb_id": 1, "grp": g, "team_id": 1} for g in ("hitting", "pitching")]
    minors = [{**line, "season": 2025, "as_of": "final", "mlb_id": i, "grp": "hitting", "level": level, "league": level}
              for i, line, level in ((2, STAR, "AAA"), (3, LINE, "AAA"), (4, STAR, "A+"), *((n, LINE, lv) for n in range(10, 30) for lv in ("AAA", "A+")))]
    minors += [{**HALF, "season": 2026, "as_of": DAY, "mlb_id": 5, "grp": "hitting", "level": "AAA", "league": "AAA"},
               *({**LINE, "season": 2026, "as_of": DAY, "mlb_id": n, "grp": "hitting", "level": "AAA", "league": "AAA"} for n in range(10, 30))]
    people = [{"season": 2025, "mlb_id": i, "name": str(i), "bats": "R", "throws": "R", "position": "TWP", "birth_date": "1998-01-01"} for i in (1, 2, 3, 4, 5)]
    with db.connect(p) as con:
        for name, rows in (("player_stats", stats), ("minors", minors), ("people", people),
                           ("park_factors", [{"season": 2025, "team_id": 1, **dict.fromkeys(parks.PF_COLS, 1.0)}])):
            pd.DataFrame(rows).to_sql(name, con, index=False)
    proj.clear_cache()
    yield p
    proj.clear_cache()


def woba(p):
    return p @ np.array([0, .69, .72, .88, 1.25, 1.58, 2.03, 0])


def test_minor_league_star_beats_average_and_unknown(path):
    p = proj.project("hitting", 2026, ids=[2, 3, 4, 99], db_path=path)
    assert p.sum(axis=1).to_numpy() == pytest.approx(1)
    assert woba(p.loc[2]) > woba(p.loc[3])
    assert woba(p.loc[2]) > woba(p.loc[4]) > woba(p.loc[99])                     # High-A counts, but converts less well
    off = proj.project("hitting", 2026, ids=[2, 3], db_path=path, minors=False)
    assert woba(off.loc[2]) == pytest.approx(woba(off.loc[3]))


def test_minor_league_players_are_projected_by_default(path):
    assert {1, 2, 4} <= set(proj.project("hitting", 2026, db_path=path).index)


def test_only_stats_up_to_the_date_are_used(path):
    before = proj.project("hitting", 2026, ids=[5, 99], db_path=path)
    assert woba(before.loc[5]) == pytest.approx(woba(before.loc[99]))
    assert proj.minor_history("hitting", 2026, None, path)[0][0] == 1
    assert [b for b, _ in proj.minor_history("hitting", 2026, DAY, path)] == [0, 1]


def test_weights_cover_every_outcome():
    for g in ("hitting", "pitching"):
        w = proj.minor_weights(g)
        assert list(w.index) == OUTCOMES[:-1] and w["weight"].between(0, 1).all() and (w[proj.LEVELS] > 0).all().all()


def test_parse_minors_leaves_out_pitchers_batting():
    stat = {"gamesPlayed": 9, "plateAppearances": 30, "hits": 8, "doubles": 1, "triples": 0, "homeRuns": 1, "baseOnBalls": 2, "strikeOuts": 7, "hitByPitch": 0}
    splits = [{"player": {"id": i}, "stat": stat, "position": {"abbreviation": p}, "league": {"name": "INT"}} for i, p in ((1, "SS"), (2, "P"))]
    d = mlbstats.parse_minors({"stats": [{"totalSplits": 2, "splits": splits}]}, "hitting")
    assert d["mlb_id"].tolist() == [1] and d["league"].tolist() == ["INT"]
    assert mlbstats.parse_minors({"stats": []}, "hitting").empty
