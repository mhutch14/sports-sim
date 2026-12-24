"""Offline tests for pitch-quality projections and betting-line matching."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, odds, parks, projections as proj
from sportsim.mlb.scrapers import savant


@pytest.fixture
def pitcher_db(tmp_path):
    """Pitchers 1 and 2 have identical results; 1 throws harder and misses more bats."""
    path = tmp_path / "p.db"
    base = {"grp": "pitching", "as_of": "final", "team_id": 1, "g": 30, "gs": 30, "pa": 700, "r": 80, "h": 160,
            "doubles": 32, "triples": 3, "hr": 22, "bb": 55, "so": 160, "hbp": 6}
    stats = pd.DataFrame([{**base, "season": s, "mlb_id": i} for s in (2024, 2025, 2026) for i in (1, 2, 3)])
    good = {1: 1, 2: -1, 3: 0}
    flip = {"ground_ball": 1, "exit_velocity": -1, "barrel": -1, "contact_quality": -1, "fly_ball": -1}
    pitches = pd.DataFrame([{"season": s, "mlb_id": i, "pa": 700, **{f: 50 + 5 * z * flip.get(f, 1) for f in proj.PITCH_K}}
                            for s in (2024, 2025) for i, z in good.items()])
    people = pd.DataFrame([{"season": s, "mlb_id": i, "name": str(i), "bats": "R", "throws": "R", "position": "P",
                            "birth_date": "1998-01-01"} for s in (2024, 2025, 2026) for i in (1, 2, 3)])
    pf = pd.DataFrame([{"season": s, "team_id": 1, **dict.fromkeys(parks.PF_COLS, 1.0)} for s in (2024, 2025, 2026)])
    with db.connect(path) as con:
        for name, df in (("player_stats", stats), ("pitch_quality", pitches), ("people", people), ("park_factors", pf)):
            df.to_sql(name, con, index=False)
    proj.clear_cache()
    yield path
    proj.clear_cache()


def woba(p):
    return p @ np.array([0, .69, .72, .88, 1.25, 1.58, 2.03, 0])


def test_better_pitches_beat_identical_results(pitcher_db):
    p = proj.project("pitching", 2026, ids=[1, 2, 3], db_path=pitcher_db)
    assert p.sum(axis=1).to_numpy() == pytest.approx(1)
    assert woba(p.loc[1]) < woba(p.loc[3]) < woba(p.loc[2])
    plain = proj.project("pitching", 2026, ids=[1, 2], db_path=pitcher_db, pitch_quality=False)
    assert woba(plain.loc[1]) == pytest.approx(woba(plain.loc[2]))


def test_pitch_quality_ignores_the_season_being_predicted(pitcher_db):
    before = proj.project("pitching", 2026, ids=[1, 2], db_path=pitcher_db)
    with db.connect(pitcher_db) as con:
        pd.DataFrame([{"season": 2026, "mlb_id": i, "pa": 700, **dict.fromkeys(proj.PITCH_K, v)} for i, v in ((1, 1.0), (2, 99.0))]
                     ).to_sql("pitch_quality", con, if_exists="append", index=False)
    proj.clear_cache()
    pd.testing.assert_frame_equal(before, proj.project("pitching", 2026, ids=[1, 2], db_path=pitcher_db))


def test_unknown_pitcher_gets_no_pitch_adjustment(pitcher_db):
    z = proj.pitch_features(pd.Index([1, 999]), 2026, pitcher_db)
    assert (z.loc[999] == 0).all() and z.loc[1, "velocity"] > 0


def test_savant_parsing():
    head = ",".join(["player_id", "pa", *savant.COLUMNS.values()])
    row = "7,57," + ",".join(["50"] * len(savant.COLUMNS))
    out = savant.parse(f"{head}\n{row}\n{row}\n", 2026)
    assert len(out) == 1 and list(out.columns) == ["mlb_id", "pa", *savant.COLUMNS]
    with pytest.raises(ValueError, match="fastball_avg_speed"):
        savant.parse("player_id,pa\n1,2\n", 2026)


# ---- betting lines -------------------------------------------------------------- #
def test_team_names():
    for name, code in (("New York Yankees", "NYY"), ("Chicago White Sox", "CHW"), ("Boston Red Sox", "BOS"), ("KC", "KCR"),
                       ("Athletics", "ATH"), ("LAD", "LAD")):
        assert odds.team_code(name) == code
    with pytest.raises(ValueError):
        odds.team_code("Springfield Isotopes")


def test_matching_is_strict():
    codes = {(2026, 1): "BOS", (2026, 2): "NYY"}
    game = {"season": 2026, "home_id": 1, "away_id": 2}
    games = pd.DataFrame([
        {**game, "game_pk": 10, "date": "2026-07-04", "home_score": 5, "away_score": 3},
        {**game, "game_pk": 11, "date": "2026-07-05", "home_score": 2, "away_score": 1},      # doubleheader, both 2-1
        {**game, "game_pk": 12, "date": "2026-07-05", "home_score": 2, "away_score": 1},
        {**game, "game_pk": 13, "date": "2026-07-07", "home_score": 0, "away_score": 4},
    ])
    row = {"home_team": "Boston Red Sox", "away_team": "New York Yankees", "home_no_vig_close_prob": .55}
    lines = pd.DataFrame([
        {**row, "date_utc": "2026-07-05T00:10:00Z", "home_score": 5, "away_score": 3},        # night game, UTC next day
        {**row, "date_utc": "2026-07-05T17:00:00Z", "home_score": 2, "away_score": 1},        # can't tell which
        {**row, "date_utc": "2026-07-07T23:00:00Z", "home_score": 1, "away_score": 4},        # wrong score
    ])
    out = odds.match(lines, games, codes)
    assert out.attrs == {"unclear": 1, "not_found": 1}
    twice = pd.concat([lines.iloc[[0]], lines.iloc[[0]].assign(home_no_vig_close_prob=.6)])
    assert odds.match(twice, games, codes).empty                                              # two prices, one game
    assert list(out["game_pk"]) == [10] and out["p_market"].iloc[0] == .55
    with pytest.raises(ValueError, match="lacks columns"):
        odds.match(lines.drop(columns="away_team"), games, codes)
