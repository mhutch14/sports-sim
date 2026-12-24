"""Offline tests for scoring 2021-2024 fairly, and for that era's rules."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import backtest as bt, crossval, db, defense, fatigue, projections as proj
from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.sim import engine, setup

LEAGUE = np.array([.22, .085, .011, .14, .043, .004, .030, .467])


def test_using_swaps_constants_and_puts_them_back():
    before = setup.LEVEL, proj.PARAMS, proj.pitch_weights, defense.PARAMS, fatigue.RECENT
    with pytest.raises(RuntimeError):
        with crossval.using({"LEVEL": "new", "pitch": "weights", "form": {"hitting": "h"}, "defense": {}}):
            assert setup.LEVEL == "new" and proj.pitch_weights() == "weights" and proj.form_weights("hitting") == "h"
            assert proj.PARAMS is before[1]                          # not given, so unchanged
            raise RuntimeError
    assert all(a is b for a, b in zip(before, (setup.LEVEL, proj.PARAMS, proj.pitch_weights, defense.PARAMS, fatigue.RECENT)))


def test_no_constant_is_fitted_on_the_season_being_scored(monkeypatch):
    seen = {}

    def fake(name, result):
        def f(*args, **_):
            seen[name] = list(args[-1])
            return result
        monkeypatch.setattr(bt, name, f)

    for name, result in (("tune", {}), ("fit_pitch_weights", 0), ("fit_minors", 0), ("fit_form", 0), ("fit_spread", 0), ("fit_weather", (0, 0)),
                         ("fit_defense", {}), ("fit_fatigue", (1, 2, 3)), ("fit_level", 0)):
        fake(name, result)
    c = crossval.fit(2022)
    assert len(seen) == 9 and all(2022 not in s and s for s in seen.values())
    assert max(max(s) for s in seen.values()) == 2024                # and never the real test seasons
    assert set(c) == {"PARAMS", "minors", "pitch", "form", "SPREAD", "EFFECTS", "defense", "RECENT", "BASE_CHANCE", "LEVEL"}


def test_compare_matches_games_by_id(capsys):
    old = pd.DataFrame({"game_pk": [1, 2, 3, 4], "p_home": [.5] * 4, "blend": [.5] * 4})
    new = pd.DataFrame({"game_pk": [4, 3, 2], "date": ["a", "b", "c"], "home_win": [1, 0, 1], "p_home": [.6, .4, .6], "blend": [.5] * 3})
    crossval.compare(new, old, "before")
    out = capsys.readouterr().out
    assert "3 games" in out and "+182.3 (+182.3 to +182.3)" in out and "+0.0 (+0.0 to +0.0)" in out


def test_seven_inning_games():
    chances = np.empty((2, 2, 3, 9, 8))
    chances[:] = LEAGUE
    bf = np.full((2, 2), 22.0)
    s = engine.simulate(chances, bf, sims=8000, innings=np.array([9, 7]))
    assert (s[..., 0] != s[..., 1]).all()
    assert s[1].mean() / s[0].mean() == pytest.approx(7 / 9, abs=.03)
    assert (engine.simulate(chances, bf, sims=50) == engine.simulate(chances, bf, sims=50, innings=np.array([9, 9]))).all()


@pytest.fixture
def old_rules(tmp_path):
    path = tmp_path / "o.db"
    games = pd.DataFrame([(2021, 1, "2021-05-01", 10, 20), (2021, 2, "2021-05-01", 10, 20), (2021, 3, "2021-05-01", 30, 40),
                          (2021, 4, "2021-05-02", 10, 20), (2021, 5, "2021-05-03", 20, 10), (2021, 6, "2021-05-03", 10, 20)],
                         columns=["season", "game_pk", "date", "home_id", "away_id"])
    base = {"grp": "hitting", "as_of": "final", "team_id": 1, "r": 0, "doubles": 10, "triples": 0, "hr": 5, "hbp": 5}
    stats = pd.DataFrame([{**base, "season": 2019, "mlb_id": 1, "pa": 5000, "h": 600, "so": 2200, "bb": 200},
                          {**base, "season": 2019, "mlb_id": 2, "pa": 5000, "h": 1200, "so": 1000, "bb": 450}])
    people = pd.DataFrame([{"season": 2019, "mlb_id": 1, "position": "P"}, {"season": 2019, "mlb_id": 2, "position": "SS"}])
    with db.connect(path) as con:
        for name, d in (("games", games), ("player_stats", stats), ("people", people)):
            d.to_sql(name, con, index=False)
    return path


def test_doubleheaders_are_found(old_rules):
    assert setup.short_games(2021, old_rules) == {1, 2, 5, 6}        # also when the home side switches


def test_pitchers_batting(old_rules):
    p = setup.pitchers_batting(2021, old_rules)
    assert p.sum() == pytest.approx(1) and p[OUTCOMES.index("so")] == pytest.approx(.44)      # only the pitcher counts
    assert setup.pitchers_batting(2025, old_rules) is None           # nobody left who did


def test_blend_stretch_comes_from_the_other_seasons(monkeypatch):
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"season": np.repeat([2021, 2022], 500), "p_home": rng.uniform(.4, .6, 1000), "elo": rng.uniform(.4, .6, 1000)})
    d["home_win"] = (rng.random(1000) < d["p_home"]).astype(int)
    monkeypatch.setattr(bt, "add_rivals", lambda p: p.assign(blend=np.nan))
    first = crossval.add_rivals(d)["blend"]
    changed = d.copy()
    changed.loc[d["season"] == 2021, "home_win"] = 1 - d["home_win"]
    second = crossval.add_rivals(changed)["blend"]
    same = d["season"] == 2021
    assert np.allclose(first[same], second[same]) and not np.allclose(first[~same], second[~same])
