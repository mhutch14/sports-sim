"""Offline tests for park factors, using simulated home/road splits with known true effects."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, parks, ratings
from sportsim.mlb.scrapers import mlbstats

BASE = {"so": .22, "bb": .085, "hbp": .011, "1b": .14, "2b": .043, "3b": .004, "hr": .030}


def make_splits(seasons=(2024, 2025, 2026), hr_effect=None, spread=0.0, seed=1):
    """30 teams, venue ids from 1000 (clear of real parks). T00 plays in a park with `hr_effect`; the rest get random true HR effects."""
    rng = np.random.default_rng(seed)
    effects = np.exp(rng.normal(0, spread, 30))
    if hr_effect:
        effects[0] = hr_effect
    rows = []
    for season in seasons:
        for i in range(30):
            for split in ("home", "away"):
                pa = 6100
                p = dict(BASE)
                p["hr"] *= effects[i] if split == "home" else (effects.sum() - effects[i]) / 29
                x = {o: rng.binomial(pa, v) for o, v in p.items()}
                rows.append({"season": season, "team_id": i, "team": f"T{i:02d}", "venue_id": 1000 + i, "venue": f"Park {i}",
                             "split": split, "g": 81, "pa": pa, "r": rng.normal(720, 35),
                             "h": x["1b"] + x["2b"] + x["3b"] + x["hr"], "doubles": x["2b"],
                             "triples": x["3b"], "hr": x["hr"], "bb": x["bb"], "so": x["so"], "hbp": x["hbp"]})
    return pd.DataFrame(rows), effects


def test_recovers_true_effects_better_than_unshrunk():
    corr, err, raw_err = [], [], []
    for seed in range(12):                               # one league is too noisy to judge by
        splits, truth = make_splits(spread=0.10, seed=seed)
        truth = truth / np.exp(np.log(truth).mean())
        pf = parks.park_factors(splits, 2026)["pf_hr"].to_numpy()
        s = splits.groupby(["team", "split"])[["hr", "pa"]].sum().unstack()
        raw = ((s["hr"]["home"] / s["pa"]["home"]) / (s["hr"]["away"] / s["pa"]["away"])).to_numpy()
        corr.append(np.corrcoef(pf, truth)[0, 1])
        err.append(np.abs(pf - truth).mean())
        raw_err.append(np.abs(raw - truth).mean())
    assert np.mean(corr) > 0.8
    assert np.mean(err) < np.mean(raw_err)


def test_pure_noise_is_shrunk_to_almost_nothing():
    splits, _ = make_splits(spread=0.0)
    pf = parks.park_factors(splits, 2026)
    assert (pf["pf_hr"] - 1).abs().max() < 0.05
    assert (pf["pf_3b"] - 1).abs().max() < 0.12       # raw triples ratios vary by ±30% from luck


def test_new_venue_and_moved_fences_drop_old_seasons(monkeypatch):
    splits, _ = make_splits()
    splits.loc[(splits.team == "T01") & (splits.season == 2025), ["venue_id", "venue"]] = [99, "Temporary Park"]
    monkeypatch.setattr(parks, "REMODELED", {1002: 2026})
    years = parks.park_factors(splits, 2026).set_index("team")["years"]
    assert years["T00"] == 3
    assert years["T01"] == 2                             # 2024 + 2026, like the Rays
    assert years["T02"] == 1
    # looking back at 2025, the 2026 remodel hasn't happened yet
    assert parks.park_factors(splits, 2025).set_index("team").loc["T02", "years"] == 2


def flat_factors(**teams):
    """{'COL': {'pf_hr': 1.3}} → a park_factors frame with 1.0 everywhere else."""
    return pd.DataFrame([{"team": t, **dict.fromkeys(parks.PF_COLS, 1.0), **f} for t, f in teams.items()])


def test_exposure_is_half_home_and_weighted_for_trades():
    pf = flat_factors(COL={"pf_hr": 1.3}, SEA={"pf_hr": 0.9})
    rows = pd.DataFrame([{"player_id": "a", "team": "COL", "pa": 600},
                         {"player_id": "b", "team": "COL", "pa": 300}, {"player_id": "b", "team": "SEA", "pa": 100}])
    e = parks.exposure(rows, pf, "pa")
    assert e.loc["a", "pf_hr"] == pytest.approx(1.15)
    assert e.loc["b", "pf_hr"] == pytest.approx(0.75 * 1.15 + 0.25 * 0.95)


def test_apply_park_sums_to_one():
    rates = {f"p_{o}": v for o, v in BASE.items()}
    rates["p_out"] = 1 - sum(BASE.values())
    out = parks.apply_park(rates, {**dict.fromkeys(parks.PF_COLS, 1.0), "pf_hr": 1.2})
    assert sum(out.values()) == pytest.approx(1)
    assert out["p_hr"] == pytest.approx(BASE["hr"] * 1.2)
    assert out["p_out"] < rates["p_out"]


def test_identical_stats_rate_lower_from_a_hitters_park(tmp_path):
    """Same line in Coors and Seattle: the Seattle hitter is better, and so on for pitchers."""
    path = tmp_path / "t.db"
    line = {"season": 2026, "h": 150, "doubles": 30, "triples": 3, "hr": 30, "bb": 60, "so": 130, "hbp": 5}
    bat = pd.DataFrame([{**line, "player_id": p, "name": p, "team": t, "pa": 650, "ab": 580}
                        for p, t in (("col", "COL"), ("sea", "SEA"))])
    pit = pd.DataFrame([{**line, "player_id": p, "name": p, "team": t, "bf": 650, "ip": 150.0}
                        for p, t in (("pcol", "COL"), ("psea", "SEA"))])
    pf = flat_factors(COL={"pf_hr": 1.3, "pf_1b": 1.1}, SEA={"pf_hr": 0.9, "pf_1b": 0.95}).assign(season=2026)
    with db.connect(path) as con:
        for name, df in {"batting": bat, "batting_totals": db.batting_totals(bat), "pitching": pit,
                         "pitching_totals": db.pitching_totals(pit), "park_factors": pf}.items():
            db.write_season(con, name, df, 2026)
    ratings.build_season(2026, db_path=path)
    for table, a, b in (("batting_ratings", "col", "sea"), ("pitching_ratings", "pcol", "psea")):
        r = db.query(f"SELECT * FROM {table}", db_path=path).set_index("player_id")
        assert (r["park_adjusted"] == 1).all()
        assert r.loc[a, "p_hr"] < r.loc[b, "p_hr"]
        assert r.loc[a, "p_1b"] < r.loc[b, "p_1b"]
        assert r[ratings.RATE_COLS].sum(axis=1).to_numpy() == pytest.approx(1)

    with db.connect(path) as con:                         # a team we have no park for must be loud
        db.write_season(con, "park_factors", pf[pf.team == "COL"], 2026)
    with pytest.raises(ValueError, match="SEA"):
        ratings.build_season(2026, db_path=path)


def test_stats_api_parsing():
    teams = mlbstats.parse_teams({"teams": [
        {"id": 118, "abbreviation": "KC", "venue": {"id": 7, "name": "Kauffman Stadium"}}]})
    assert teams.loc[0, "team"] == "KCR"

    def payload(pa_key, hr):
        stat = {"gamesPlayed": 81, pa_key: 3000, "runs": 350, "hits": 700, "doubles": 130, "triples": 15,
                "homeRuns": hr, "baseOnBalls": 250, "strikeOuts": 650, "hitByPitch": 30}
        return {"stats": [{"splits": [{"split": {"code": c}, "team": {"id": 118}, "stat": stat} for c in "ha"]}]}
    out = mlbstats.combine(teams, mlbstats.parse_splits(payload("plateAppearances", 80), "hitting"),
                           mlbstats.parse_splits(payload("battersFaced", 95), "pitching"))
    assert list(out["split"]) == ["home", "away"]
    assert out.loc[0, "hr"] == 175 and out.loc[0, "team_id"] == 118 and out.loc[0, "pa"] == 6000 and out.loc[0, "g"] == 81
