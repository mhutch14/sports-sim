"""
Weather: warm air and wind blowing out help hitters.

    weather (temperature and wind per game)  ──►  multiplier per outcome  ──►  setup.py

What counts is how a game differs from that ballpark's usual weather over the last three
seasons, because the park factors already include the usual weather. EFFECTS was fitted by
`backtest tune` on 2018-2022, comparing games at the same park in the same season.

The weather on file was measured at first pitch. A forecast from a few hours earlier is
nearly as good for temperature, a bit less so for wind.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import db

YEARS_BACK = 3
# Share of the wind's speed that blows straight out (+) or in (-)
OUTWARD = {"Out To CF": 1.0, "Out To LF": .8, "Out To RF": .8, "In From CF": -1.0, "In From LF": -.8, "In From RF": -.8}
# Change in log rate per 10 degrees F, and per 10 mph of wind blowing out
EFFECTS = pd.DataFrame({"heat": [-0.014, -0.039, 0.025, 0.019, 0.022, 0.041, 0.079],
                        "wind": [-0.002, -0.002, -0.003, -0.006, -0.002, -0.001, 0.070]},
                       index=["so", "bb", "hbp", "1b", "2b", "3b", "hr"])


def outward(speed, direction) -> np.ndarray:
    return np.asarray(speed, float) * pd.Series(direction).map(OUTWARD).fillna(0).to_numpy()


def usual(season: int, db_path: Path = None) -> dict:
    """{venue_id: (temperature, outward wind)} averaged over the 3 seasons before."""
    if not db.has_table("weather", db_path):
        return {}
    w = db.query("SELECT venue_id, temp, wind, wind_to FROM weather WHERE season BETWEEN ? AND ?",
                 (season - YEARS_BACK, season - 1), db_path=db_path)
    w["out"] = outward(w["wind"], w["wind_to"])
    return {v: (d["temp"].mean(), d["out"].mean()) for v, d in w.groupby("venue_id") if len(d) >= 40}


def multipliers(temp: float, wind: float, wind_to: str, normal: tuple) -> np.ndarray:
    """One multiplier per outcome except "out"."""
    out = float(outward([wind], [wind_to])[0])
    return np.exp(EFFECTS.to_numpy() @ np.array([(temp - normal[0]) / 10, (out - normal[1]) / 10]))
