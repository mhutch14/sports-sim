"""Offline tests for in-season form: expected results, exit velocity and pitch speed so far."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, parks, projections as proj
from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.scrapers import savant

DAY = "2026-06-01"


@pytest.fixture
def form_db(tmp_path, monkeypatch):
    """Players 1-3 have identical results. 1 has been unlucky and hits it hard; 2 the reverse."""
    path = tmp_path / "f.db"
    line = {"team_id": 1, "g": 150, "gs": 0, "pa": 600, "r": 70, "h": 140, "doubles": 25, "triples": 2, "hr": 20, "bb": 50, "so": 130, "hbp": 5}
    half = {**line, "g": 50, "pa": 200, "h": 47, "doubles": 8, "triples": 1, "hr": 7, "bb": 17, "so": 43, "hbp": 2}
    stats = [{**line, "season": s, "as_of": "final", "mlb_id": i, "grp": g} for s in (2025, 2026) for i in (1, 2, 3) for g in ("hitting", "pitching")]
    stats += [{**half, "season": 2026, "as_of": DAY, "mlb_id": i, "grp": g} for i in (1, 2, 3) for g in ("hitting", "pitching")]
    form = [{"season": 2026, "as_of": DAY, "grp": g, "mlb_id": i, "pa": 200, "bip": 130, "woba": .320, "xwoba": .320 + .04 * z,
             "exit_velocity": 89 + 3 * z, "solid_speed": 94 + 2 * z, "whiff": 25.0 + z, "velocity": 94 + z}
            for g in ("hitting", "pitching") for i, z in ((1, 1), (2, -1), (3, 0))]
    people = [{"season": s, "mlb_id": i, "name": str(i), "bats": "R", "throws": "R", "position": "TWP", "birth_date": "1998-01-01"}
              for s in (2025, 2026) for i in (1, 2, 3)]
    pf = [{"season": s, "team_id": 1, **dict.fromkeys(parks.PF_COLS, 1.0)} for s in (2025, 2026)]
    with db.connect(path) as con:
        for name, rows in (("player_stats", stats), ("form", form), ("people", people), ("park_factors", pf)):
            pd.DataFrame(rows).to_sql(name, con, index=False)
    proj.clear_cache()
    yield path
    proj.clear_cache()


def woba(p):
    return p @ np.array([0, .69, .72, .88, 1.25, 1.58, 2.03, 0])


def test_unlucky_hard_hitter_is_expected_to_improve(form_db):
    p = proj.project("hitting", 2026, DAY, ids=[1, 2, 3], db_path=form_db)
    assert p.sum(axis=1).to_numpy() == pytest.approx(1)
    assert woba(p.loc[1]) > woba(p.loc[3]) > woba(p.loc[2])
    plain = proj.project("hitting", 2026, DAY, ids=[1, 2], db_path=form_db, form=False)
    assert woba(plain.loc[1]) == pytest.approx(woba(plain.loc[2]))


def test_pitcher_allowing_harder_contact_than_results_show_gets_worse(form_db):
    p = proj.project("pitching", 2026, DAY, ids=[1, 2], db_path=form_db)
    assert woba(p.loc[1]) > woba(p.loc[2])


def test_form_is_only_used_from_its_own_date(form_db):
    a = proj.project("hitting", 2026, ids=[1, 2], db_path=form_db)                      # preseason
    assert woba(a.loc[1]) == pytest.approx(woba(a.loc[2]))
    assert proj.form_features("hitting", pd.Index([1]), 2026, "2026-05-01", form_db) is None


def test_unknown_player_and_small_samples_stay_near_average(form_db):
    ids = pd.Index([1, 99])
    before = proj.form_features("hitting", ids, 2026, DAY, form_db)
    assert (before.loc[99] == 0).all()
    with db.connect(form_db) as con:
        con.execute("UPDATE form SET pa = 10, bip = 6 WHERE mlb_id = 1")
    proj.clear_cache()
    after = proj.form_features("hitting", ids, 2026, DAY, form_db)
    assert 0 < after.loc[1, "luck"] < before.loc[1, "luck"] / 3


def test_speed_change_needs_a_past_to_compare_with(form_db):
    assert (proj.form_features("pitching", pd.Index([1, 2, 3]), 2026, DAY, form_db)["speed_change"] == 0).all()


def test_weights_cover_every_outcome():
    for g in ("hitting", "pitching"):
        w = proj.form_weights(g)
        assert list(w.index) == OUTCOMES[:-1] and set(proj.FORM_FEATURES[g]) <= set(w.columns)
        assert not w[proj.FORM_FEATURES[g]].isna().any().any()


def test_parse_form():
    head = "player_id," + ",".join(savant.FORM_COLUMNS.values())
    d = savant.parse_form(f"{head}\n7,100,60,.300,.350,90,94,22,\n", 2024)
    assert d.loc[0, "mlb_id"] == 7 and d.loc[0, "xwoba"] == .35 and np.isnan(d.loc[0, "velocity"])
    assert savant.parse_form("", 2024).empty and savant.parse_form(head + "\n", 2024).empty
    with pytest.raises(ValueError, match="lacks"):
        savant.parse_form("player_id,pa\n1,2\n", 2024)


def test_pitchers_are_pulled_toward_the_league_but_hitters_are_not(form_db):
    cols = [f"p_{o}" for o in OUTCOMES[:-1]]
    for group in ("hitting", "pitching"):
        p, raw = (proj.project(group, 2026, DAY, ids=[1, 2], db_path=form_db, spread=s) for s in (True, False))
        assert p.sum(axis=1).to_numpy() == pytest.approx(1)
        gap, before = (np.log(x.loc[1, cols] / x.loc[2, cols]).to_numpy(float) for x in (p, raw))
        assert gap == pytest.approx(before * (proj.SPREAD if group == "pitching" else 1))
