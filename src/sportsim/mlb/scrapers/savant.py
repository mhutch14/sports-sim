"""
Baseball Savant (MLB's Statcast site): pitch quality, fielding and base-running.

Pitch quality: velocity, swings and misses, ground balls and so on settle down much faster than results,
so they say more about next season than last season's hits and home runs do.

Fielding: runs saved by each player, and how many outs he spent at each position.
Base-running: runs added by steals and by taking (or not taking) extra bases.

Downloaded by scrapers.mlbstats along with everything else; one request per season each.
"""

import io

import pandas as pd
import requests

SITE = "https://baseballsavant.mlb.com/leaderboard"
URL = f"{SITE}/custom"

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


# --------------------------------------------------------------------------- #
# Fielding and base-running
# --------------------------------------------------------------------------- #
FIELD_OUTS = [f"outs_{pos}" for pos in range(2, 10)]          # 2 = catcher ... 9 = right field


def _need(d: pd.DataFrame, columns: set, season: int):
    missing = columns - set(d.columns)
    if missing:
        raise ValueError(f"Savant's download for {season} lacks {sorted(missing)}")


def parse_fielding(text: str, season: int) -> pd.DataFrame:
    """Runs saved: `glove` in the infield and outfield, `framing` and `catching` (throws, blocks) as a catcher."""
    d = pd.read_csv(io.StringIO(text))
    _need(d, {"id", "inf_of_runs", "framing_runs", "throwing_runs", "blocking_runs", *FIELD_OUTS}, season)
    out = pd.DataFrame({"mlb_id": d["id"], "glove": d["inf_of_runs"], "framing": d["framing_runs"],
                        "catching": d["throwing_runs"].fillna(0) + d["blocking_runs"].fillna(0)}).fillna(0)
    return pd.concat([out, d[FIELD_OUTS].fillna(0).astype(int)], axis=1).drop_duplicates("mlb_id")


def parse_running(text: str, season: int) -> pd.DataFrame:
    d = pd.read_csv(io.StringIO(text))
    _need(d, {"player_id", "runner_runs_tot", "N_runner_moved"}, season)
    return d.rename(columns={"player_id": "mlb_id", "runner_runs_tot": "runs", "N_runner_moved": "chances"})[
        ["mlb_id", "runs", "chances"]].drop_duplicates("mlb_id")


def _download(page: str, **params) -> str:
    resp = requests.get(f"{SITE}/{page}", params={**params, "csv": "true"}, timeout=90)
    resp.raise_for_status()
    return resp.content.decode("utf-8-sig")


def scrape_fielding(season: int) -> pd.DataFrame:
    return parse_fielding(_download("fielding-run-value", gameType="Regular", seasonStart=season, seasonEnd=season,
                                    type="fielder", position="", minInnings=0, minResults=1), season)


def scrape_running(season: int) -> pd.DataFrame:
    return parse_running(_download("baserunning-run-value", game_type="Regular", season_start=season, season_end=season,
                                   split="no", n=1, team="", type="Bat", with_team_only=1), season)
