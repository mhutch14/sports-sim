"""Offline tests for park factors, using simulated home/road splits with known true effects."""

import numpy as np
import pandas as pd
import pytest

from sportsim.mlb import db, parks, projections, ratings
from sportsim.mlb.scrapers import mlbstats, savant
from sportsim.mlb.sim import setup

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


# ---- left- and right-handed batters ------------------------------------------- #
def make_sides(splits, hr_gaps, seed=1):
    """Counts by batter side. hr_gaps: {team_id: log(left HR factor / right HR factor)}."""
    rng = np.random.default_rng(seed)
    rows = []
    for (season, team), _ in splits.groupby(["season", "team_id"]):
        for split in ("home", "away"):
            for side, pa in (("L", 2500), ("R", 3600)):
                p = dict(BASE)
                if split == "home":
                    p["hr"] *= np.exp(hr_gaps.get(team, 0) * (.59 if side == "L" else -.41))
                x = {o: rng.binomial(pa, v) for o, v in p.items()}
                rows.append({"season": season, "team_id": team, "split": split, "side": side, "pa": pa,
                             "h": x["1b"] + x["2b"] + x["3b"] + x["hr"], "doubles": x["2b"], "triples": x["3b"],
                             "hr": x["hr"], "bb": x["bb"], "so": x["so"]})
    return pd.DataFrame(rows)


def gap(pf, o):
    return np.log(pf[f"pf_{o}_l"] / pf[f"pf_{o}_r"]).to_numpy()


def test_side_factors_find_real_gaps_and_keep_the_overall_factor():
    corr, err, no_split = [], [], []
    for seed in range(12):
        splits, _ = make_splits(spread=0.10, seed=seed)
        truth = np.random.default_rng(100 + seed).normal(0, .2, 30)
        pf = parks.park_factors(splits, 2026, sides=make_sides(splits, dict(enumerate(truth)), seed)).sort_values("team_id")
        corr.append(np.corrcoef(gap(pf, "hr"), truth)[0, 1])
        err.append(np.abs(gap(pf, "hr") - (truth - truth.mean())).mean())
        no_split.append(np.abs(truth - truth.mean()).mean())
        average = np.exp(.41 * np.log(pf["pf_hr_l"]) + .59 * np.log(pf["pf_hr_r"]))
        assert average.to_numpy() == pytest.approx(pf["pf_hr"].to_numpy(), abs=.01)
    assert np.mean(corr) > 0.7
    assert np.mean(err) < 0.8 * np.mean(no_split)


def test_side_gaps_from_luck_alone_are_shrunk_away():
    splits, _ = make_splits(spread=0.10)
    widest = np.mean([np.abs(gap(parks.park_factors(splits, 2026, sides=make_sides(splits, {}, seed)), "hr")).max() for seed in range(8)])
    assert widest < 0.08                                  # unshrunk, luck alone reaches about 0.25


def test_without_side_counts_both_sides_get_the_overall_factor():
    splits, _ = make_splits(spread=0.10)
    old = parks.park_factors(splits, 2026)
    new = parks.park_factors(splits, 2026, sides=make_sides(splits, {0: .5}))
    pd.testing.assert_frame_equal(old[parks.PF_COLS], new[parks.PF_COLS])        # overall factors don't move
    for c in (parks.PF_LEFT, parks.PF_RIGHT):
        assert (old[c].to_numpy() == old[parks.PF_COLS].to_numpy()).all()
    assert (new["pf_hbp_l"] == new["pf_hbp"]).all()
    too_old = make_sides(splits, {0: .5}).assign(season=2018)                     # downloaded for other seasons only
    pd.testing.assert_frame_equal(old, parks.park_factors(splits, 2026, sides=too_old))


def test_preseason_side_factors_never_see_the_season():
    splits, _ = make_splits(spread=0.10)
    sides = make_sides(splits, {0: .5})
    changed = sides.copy()
    changed.loc[changed["season"] == 2026, "hr"] *= 3
    a, b = (parks.park_factors(splits, 2026, before=True, sides=s) for s in (sides, changed))
    pd.testing.assert_frame_equal(a, b)


def test_switch_hitters_get_the_side_opposite_the_pitcher():
    s = setup.Season.__new__(setup.Season)
    s.bats, s.throws = {1: "L", 2: "R", 3: "S"}, {10: "L", 11: "R", 12: "L"}
    late, other = np.array([.75, .25]), np.array([0., 1.])
    left = s.bats_left([1, 2, 3], 10, (11, 12), (late, other))
    assert left.tolist() == [[1, 0, 0], [1, 0, .75], [1, 0, 0]]
    assert s.bats_left([3], 11, (), (None, None))[:, 0].tolist() == [1, parks.BATS_LEFT["S"], parks.BATS_LEFT["S"]]
    out = parks.for_side((np.array([1.4, 1.0]), np.array([1.0, 1.2])), left)
    assert out.shape == (3, 3, 2)
    assert out[1, 2] == pytest.approx([1.3, 1.05])


def test_hitters_stats_are_corrected_for_their_own_side(tmp_path):
    path = tmp_path / "s.db"
    line = {"season": 2025, "as_of": "final", "grp": "hitting", "team_id": 1, "g": 150, "gs": 0, "pa": 600,
            "h": 150, "doubles": 25, "triples": 2, "hr": 30, "bb": 50, "so": 130, "hbp": 5}
    pf = {"season": 2025, "team_id": 1, **dict.fromkeys(parks.PF_COLS, 1.0), "pf_hr_l": 1.4, "pf_hr_r": 0.9}
    people = [{"season": 2025, "mlb_id": i, "bats": b, "throws": "R", "position": "1B", "birth_date": "1998-01-01"}
              for i, b in enumerate("LRS")]
    with db.connect(path) as con:
        for name, rows in (("player_stats", [{**line, "mlb_id": i} for i in range(3)]), ("people", people), ("park_factors", [pf])):
            pd.DataFrame(rows).to_sql(name, con, index=False)
    projections.clear_cache()
    hr = projections.neutral_counts("hitting", 2025, "final", path)[0]["hr"]
    projections.clear_cache()
    assert hr[0] == pytest.approx(30 / 1.2)
    assert hr[1] == pytest.approx(30 / 0.95)
    assert hr[0] < hr[2] < hr[1]


def test_park_sides_parsing():
    row = "{t},100,25,5,1,4,9,20"
    text = "player_id,pa,hits,doubles,triples,hrs,bb,so\n" + "\n".join(row.format(t=t) for t in range(108, 138))
    d = savant.parse_park_sides(text, 2025)
    assert d.loc[108].to_dict() == {"pa": 100, "h": 25, "doubles": 5, "triples": 1, "hr": 4, "bb": 9, "so": 20}
    with pytest.raises(ValueError, match="30 teams"):
        savant.parse_park_sides(text.rsplit("\n", 1)[0], 2025)
