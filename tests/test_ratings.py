"""Offline tests for per-PA outcome ratings, using small made-up season totals."""

import pandas as pd
import pytest

from sportsim.mlb import db, ratings

SEASON = 2026


def batting_rows():
    return pd.DataFrame([
        # slugger: 650 PA
        {"season": SEASON, "player_id": "slugger01", "name": "Big Slugger", "teams": "NYY", "bats": "R",
         "pa": 650, "ab": 550, "h": 160, "doubles": 30, "triples": 2, "hr": 45,
         "bb": 85, "so": 160, "hbp": 8, "sf": 5, "sh": 2},
        # regular: 600 PA
        {"season": SEASON, "player_id": "regular01", "name": "Joe Regular", "teams": "BOS", "bats": "L",
         "pa": 600, "ab": 545, "h": 140, "doubles": 28, "triples": 3, "hr": 15,
         "bb": 45, "so": 120, "hbp": 5, "sf": 4, "sh": 1},
        # call-up: 5 PA, 2 HR (should NOT be rated as a 40% HR hitter)
        {"season": SEASON, "player_id": "callup01", "name": "Hot Callup", "teams": "BOS", "bats": "S",
         "pa": 5, "ab": 5, "h": 3, "doubles": 0, "triples": 0, "hr": 2,
         "bb": 0, "so": 1, "hbp": 0, "sf": 0, "sh": 0},
    ])


def pitching_rows():
    return pd.DataFrame([
        {"season": SEASON, "player_id": "ace01", "name": "Ace Starter", "teams": "NYY", "throws": "L",
         "bf": 800, "outs": 600, "ip": 200.0, "h": 150, "hr": 18, "bb": 45, "so": 230, "hbp": 6},
        {"season": SEASON, "player_id": "mopup01", "name": "Mop Up", "teams": "BOS", "throws": "R",
         "bf": 10, "outs": 6, "ip": 2.0, "h": 3, "hr": 1, "bb": 1, "so": 0, "hbp": 0},
    ])


def test_outcome_counts_add_up_to_pa():
    c = ratings.batting_outcomes(batting_rows())
    assert (c[ratings.OUTCOMES].sum(axis=1) == c["pa"]).all()
    slugger = c.iloc[0]
    assert slugger["1b"] == 160 - 30 - 2 - 45
    assert slugger["out"] == 650 - 160 - 85 - 8 - 160    # PA minus SO, BB, HBP, hits


def test_league_rates_sum_to_one_and_match_totals():
    bt = batting_rows()
    lg = ratings.league_rates(bt)
    assert sum(lg.values()) == pytest.approx(1)
    assert lg["hr"] == pytest.approx((45 + 15 + 2) / (650 + 600 + 5))


def test_every_rating_row_sums_to_one():
    bt, pt = batting_rows(), pitching_rows()
    lg = ratings.league_rates(bt)
    for df in (ratings.batter_rates(bt, lg), ratings.pitcher_rates(pt, lg)):
        assert list(df.columns) == ratings.RATE_COLS
        assert df.sum(axis=1).to_numpy() == pytest.approx(1)
        assert (df >= 0).all().all()


def test_small_samples_pulled_to_league_average():
    bt = batting_rows()
    lg = ratings.league_rates(bt)
    r = ratings.batter_rates(bt, lg)
    callup_raw_hr = 2 / 5                                  # 40% raw
    callup = r.iloc[2]["p_hr"]
    # mostly league average, nudged a little by his 2 HR
    assert lg["hr"] < callup < 0.07
    assert abs(callup - lg["hr"]) < abs(callup - callup_raw_hr) / 10
    # a full-time hitter keeps most of his own rate
    slugger_raw = 45 / 650
    assert abs(r.iloc[0]["p_hr"] - slugger_raw) < abs(lg["hr"] - slugger_raw)


def test_zero_pa_player_gets_league_average():
    bt = batting_rows()
    lg = ratings.league_rates(bt)
    empty = bt.iloc[[0]].copy()
    for col in ("pa", "ab", "h", "doubles", "triples", "hr", "bb", "so", "hbp"):
        empty[col] = 0
    r = ratings.batter_rates(empty, lg).iloc[0]
    for o in ratings.OUTCOMES:
        assert r[f"p_{o}"] == pytest.approx(lg[o])


def test_pitcher_hits_split_by_league_mix():
    bt, pt = batting_rows(), pitching_rows()
    lg = ratings.league_rates(bt)
    r = ratings.pitcher_rates(pt, lg).iloc[0]
    assert r["p_2b"] / r["p_1b"] == pytest.approx(lg["2b"] / lg["1b"])
    assert r["p_so"] > lg["so"]                            # the ace strikes out more than average


def test_pitcher_without_bf_column_estimates_it():
    pt = pitching_rows().drop(columns=["bf"])
    c = ratings.pitching_outcomes(pt)
    assert c.loc[0, "bf"] == 600 + 150 + 45 + 6           # outs + hits + walks + HBP


def test_build_season_writes_tables(tmp_path):
    db_path = tmp_path / "test.db"
    with db.connect(db_path) as con:
        db.write_season(con, "batting_totals", batting_rows(), SEASON)
        db.write_season(con, "pitching_totals", pitching_rows(), SEASON)

    counts = ratings.build_season(SEASON, db_path=db_path)
    assert counts == {"league_rates": 1, "batting_ratings": 3, "pitching_ratings": 2}

    # rebuilding replaces rows rather than duplicating them
    ratings.build_season(SEASON, db_path=db_path)
    bat = db.query("SELECT * FROM batting_ratings", db_path=db_path)
    assert len(bat) == 3
    assert set(bat["bats"]) == {"R", "L", "S"}
    total = bat[ratings.RATE_COLS].sum(axis=1)
    assert total.to_numpy() == pytest.approx(1)


def test_build_season_without_data_explains_what_to_run(tmp_path):
    db_path = tmp_path / "empty.db"
    with db.connect(db_path) as con:
        db.write_season(con, "batting_totals", batting_rows(), SEASON)
    with pytest.raises(ValueError, match="db build"):
        ratings.build_season(1999, db_path=db_path)
