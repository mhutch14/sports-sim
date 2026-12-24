"""
Baseball Savant (MLB's Statcast site): how good each pitcher's pitches are.

Velocity, swings and misses, ground balls and so on settle down much faster than results,
so they say more about next season than last season's hits and home runs do.

Downloaded by scrapers.mlbstats along with everything else; one request per season.
"""

import io

import pandas as pd
import requests

URL = "https://baseballsavant.mlb.com/leaderboard/custom"

# our column → Savant's
COLUMNS = {
    "whiff": "whiff_percent", "zone_whiff": "z_swing_miss_percent", "chase": "oz_swing_percent",
    "first_strike": "f_strike_percent", "edge": "edge_percent", "velocity": "fastball_avg_speed",
    "ground_ball": "groundballs_percent", "fly_ball": "flyballs_percent", "exit_velocity": "exit_velocity_avg",
    "barrel": "barrel_batted_rate", "contact_quality": "xwobacon",
}


def parse(text: str, season: int) -> pd.DataFrame:
    d = pd.read_csv(io.StringIO(text))
    missing = {"player_id", "pa", *COLUMNS.values()} - set(d.columns)
    if missing:
        raise ValueError(f"Savant's download for {season} lacks {sorted(missing)}")
    # A pitcher who throws with both hands is listed twice, with identical numbers
    d = d.drop_duplicates("player_id").rename(columns={"player_id": "mlb_id", **{v: k for k, v in COLUMNS.items()}})
    return d[["mlb_id", "pa", *COLUMNS]]


def scrape_pitch_quality(season: int) -> pd.DataFrame:
    resp = requests.get(URL, timeout=90, params={
        "year": season, "type": "pitcher", "filter": "", "min": 1, "csv": "true",
        "selections": ",".join(["pa", *COLUMNS.values()])})
    resp.raise_for_status()
    return parse(resp.content.decode("utf-8-sig"), season)
