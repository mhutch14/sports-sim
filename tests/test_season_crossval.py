"""Offline tests for scoring projected standings fairly."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import backtest as bt, crossval, db, playing_time, season as sn, season_crossval as sc
from sportsim.mlb.sim import engine, setup


def situation(season, seed, weights=(.6, .6), rounds=2, left=.7):
    """A made-up date: 30 teams, sim and Elo opinions, and a finish in line with `weights` on them."""
    rng = np.random.default_rng(seed)
    games = rounds * (1 - np.eye(30))
    s = {"season": season, "date": "06-01", "sim": rng.normal(0, .2, 30), "elo": rng.normal(0, .2, 30), "home": .15,
         "games": games, "wins": rng.integers(20, 35, 30), "left": left}
    s["final"] = sc.expect({**s, "final": 0}, weights[0] * s["sim"] + weights[1] * s["elo"], 0)[0]
    return s


def test_expect_matches_playing_it_out():
    s = situation(2021, 0)
    power = .6 * (s["sim"] + s["elo"])
    left = pd.DataFrame([{"home_id": sn.TEAMS[h], "away_id": sn.TEAMS[a]} for h in range(30) for a in range(30) for _ in range(int(s["games"][h, a]))])
    total, _ = sn.play_out(s["wins"], left, power, s["home"], 6000, .16, np.random.default_rng(1))
    mean, spread, _ = sc.expect(s, power, .16)
    assert np.allclose(total.mean(axis=0), mean, atol=.4)
    assert np.allclose(total.std(axis=0), spread, rtol=.06)


def test_fit_mix_finds_the_weights_that_were_used():
    data = [situation(2021, n, (.3, .9)) for n in range(4)]
    w, _ = sc.fit_mix(data, sc.MIXES["one mix all year"])
    assert w == pytest.approx([.3, .9], abs=.01)


def test_mix_never_sees_the_season_it_scores():
    data = [situation(s, s) for s in (2021, 2022, 2023)]
    before = sc.table(data, sc.MIXES["one mix all year"])
    data[0] = {**data[0], "final": data[0]["final"][::-1]}
    after = sc.table(data, sc.MIXES["one mix all year"])
    same = before["season"] == 2021
    assert np.allclose(before.loc[same, "wins"], after.loc[same, "wins"])
    assert not np.allclose(before.loc[~same, "wins"], after.loc[~same, "wins"])


def test_gain_lines_teams_up_and_has_the_right_sign():
    old = sc.table([situation(s, s, (.2, .2)) for s in (2021, 2022)])
    better = old.assign(wins=(old["wins"] + old["final"]) / 2).sample(frac=1, random_state=0)
    mean, lo, hi = sc.gain(better, old)
    assert mean == pytest.approx(sc.miss(old).mean() / 2) and 0 < lo < mean < hi
    assert sc.gain(old, old) == (0, 0, 0)


def test_playing_time_is_refitted_without_the_season(monkeypatch):
    seen = []
    monkeypatch.setattr(crossval, "fit", lambda held_out: {})
    monkeypatch.setattr(bt, "fit_playing_time", lambda seasons: seen.extend(seasons) or "weights")
    c = sc.fit(2022)
    assert seen == [2021, 2023, 2024]
    usual = playing_time.weights
    with crossval.using(c):
        assert playing_time.weights() == "weights"
    assert playing_time.weights is usual


def test_strength_is_todays_mix_of_both_opinions(monkeypatch):
    sim, elo = np.arange(30.) - 14.5, np.arange(30.)[::-1] - 14.5
    monkeypatch.setattr(sn, "opinions", lambda *_: (2 * sim, .1, elo, .2))
    power, home = sn.strength(2026, "2026-06-01")
    assert power == pytest.approx(.6 * (2 * sim + elo)) and home == pytest.approx(.18)


def test_elo_is_pulled_toward_average_once_before_a_new_season(tmp_path, monkeypatch):
    path = tmp_path / "g.db"
    a, b = sn.TEAMS[:2]
    with db.connect(path) as con:
        pd.DataFrame([{"season": 2025, "game_pk": n, "date": f"2025-06-{n:02d}", "final": 1, "home_id": a, "away_id": b,
                       "home_score": 5, "away_score": 2} for n in range(1, 29)]).to_sql("games", con, index=False)
    pairs = pd.DataFrame([{"h": h, "a": v} for h in range(30) for v in range(30) if h != v])
    monkeypatch.setattr(sn, "matchups", lambda *_: pairs)
    monkeypatch.setattr(setup, "Season", lambda *_: type("S", (), {"prepare": lambda self, games: {"x": np.zeros(len(games))}})())
    monkeypatch.setattr(engine, "simulate", lambda x, sims, seed: np.tile([1, 2], (len(x), sims, 1)))
    during, before = (sn.opinions(year, f"{year}-{day}", 10, path)[2] for year, day in ((2025, "07-01"), (2026, "04-01")))
    assert before == pytest.approx(during * bt.ELO_CARRY) and before[0] > 0 > before[1]
