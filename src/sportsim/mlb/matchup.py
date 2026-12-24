"""
Batter vs pitcher: combine two projections into one set of plate-appearance chances.

    chance ∝ batter × pitcher / league × handedness

Example: a 30% strikeout pitcher against a 30% strikeout hitter in a 22% league gives about
39%, not 30%. (This is the odds-ratio / "log5" idea, applied to all eight outcomes at once
and then scaled so they add up to 1.)

Handedness is the league-wide platoon effect: how much each outcome changes for, say, a
left-handed batter facing a left-handed pitcher, beyond what the two players' overall
numbers already imply. A lefty hitter's overall line already comes mostly from facing
righties, so simply multiplying in "lefties vs righties" would count part of it twice.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db
from sportsim.mlb.ratings import OUTCOMES, batting_outcomes

SIDES = ["L", "R", "S"]              # S = switch hitter
HANDS = ["L", "R"]
PLATOON_YEARS = 3


def platoon_counts(season: int, db_path: Path = None) -> pd.DataFrame:
    """Every non-pitcher's outcome counts vs LHP and RHP, for the 3 seasons before `season`."""
    d = db.query("""SELECT s.*, p.bats FROM platoon s JOIN people p USING (season, mlb_id)
                    WHERE s.season BETWEEN ? AND ? AND p.position <> 'P' AND s.pa > 0""",
                 (season - PLATOON_YEARS, season - 1), db_path=db_path)
    return pd.concat([d[["season", "mlb_id", "bats", "vs"]], batting_outcomes(d)], axis=1)


def platoon_table(counts: pd.DataFrame) -> np.ndarray:
    """
    Multipliers [batter side, pitcher hand, outcome]:
    actual rate / (batters of that side × pitchers of that hand / league).
    """
    cells = counts.groupby(["bats", "vs"])[["pa", *OUTCOMES]].sum()
    side = cells.groupby("bats").sum()
    hand = cells.groupby("vs").sum()
    total = cells.sum()

    def rate(row):
        return (row[OUTCOMES] / row["pa"]).to_numpy(float)

    table = np.ones((len(SIDES), len(HANDS), len(OUTCOMES)))
    for i, s in enumerate(SIDES):
        for j, h in enumerate(HANDS):
            if (s, h) in cells.index:
                table[i, j] = rate(cells.loc[(s, h)]) * rate(total) / (rate(side.loc[s]) * rate(hand.loc[h]))
    return table


def side_index(bats) -> np.ndarray:
    return np.array([{"L": 0, "S": 2}.get(b, 1) for b in bats])


def hand_index(throws) -> np.ndarray:
    return np.array([0 if h == "L" else 1 for h in throws])


def combine(batter: np.ndarray, pitcher: np.ndarray, league: np.ndarray, platoon=1.0) -> np.ndarray:
    """All arrays end in the 8 outcomes (ratings.OUTCOMES order) and broadcast together."""
    p = batter * pitcher / league * platoon
    return p / p.sum(axis=-1, keepdims=True)
