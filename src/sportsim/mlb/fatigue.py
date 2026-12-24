"""
Tired bullpens: how likely each reliever is to be available, given his last three days.

    workloads (who threw how many pitches each day)  ──►  0 to 1 per reliever  ──►  setup.py

1 means as likely to pitch as when fully rested. RECENT was fitted by `backtest tune` on
2023-2024: a logistic regression of "did he pitch today" on the pitches thrown on each of the
last three days, holding fixed how often he pitches in general (good relievers pitched
yesterday AND pitch today more often, which would otherwise hide the tiredness).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db

BANDS = (1, 16, 26)                  # pitches in a day: 1-15, 16-25, 26 or more
DAYS = 3
# [days ago - 1, band]: change in the log-odds of pitching today
RECENT = np.array([[-1.10, -1.50, -2.86], [-0.46, -0.53, -1.09], [-0.11, -0.19, -0.35]])
BASE_CHANCE = 0.44                   # a rested reliever's chance of pitching on a given day


def band(pitches) -> np.ndarray:
    """-1 for no pitches, else 0, 1, 2."""
    return np.digitize(pitches, BANDS) - 1


class Workloads:
    def __init__(self, season: int, db_path: Path = None):
        self.thrown = {}
        if db.has_table("workloads", db_path):
            w = db.query("SELECT date, mlb_id, SUM(pitches) AS n FROM workloads WHERE season = ? GROUP BY date, mlb_id",
                         (season,), db_path=db_path)
            self.thrown = {(d, i): n for d, i, n in w.itertuples(index=False)}

    def recent(self, arm: int, date: str) -> list:
        """Pitches thrown 1, 2 and 3 days before `date`; never the day itself."""
        day = pd.Timestamp(date)
        return [self.thrown.get(((day - pd.Timedelta(days=d)).strftime("%Y-%m-%d"), arm), 0) for d in range(1, DAYS + 1)]

    def available(self, arms, date: str) -> np.ndarray:
        """Chance of pitching relative to a rested day, at most 1."""
        out = []
        for a in arms:
            z = sum(RECENT[d, b] for d, b in enumerate(band(self.recent(a, date))) if b >= 0)
            odds = BASE_CHANCE / (1 - BASE_CHANCE) * np.exp(z)
            out.append(min(1.0, odds / (1 + odds) / BASE_CHANCE))
        return np.array(out)


def split_roles(available: np.ndarray, best: int) -> tuple:
    """
    Arms come ranked, best first. Fill `best` places from the top, each arm taking up as much
    of a place as he is available; whoever is left covers the other innings.
    Returns (weights in close late games, weights otherwise), each adding up to 1.
    """
    before = np.cumsum(available) - available
    top = np.clip(best - before, 0, available)
    rest = available - top
    if rest.sum() < 1e-9:
        rest = available
    return top / top.sum(), rest / rest.sum()
