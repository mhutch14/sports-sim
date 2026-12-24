"""
Baseball Savant (MLB's Statcast site): pitch quality, fielding and base-running.

Pitch quality: velocity, swings and misses, ground balls and so on settle down much faster than results,
so they say more about next season than last season's hits and home runs do.

Fielding: runs saved by each player, and how many outs he spent at each position.
Form: expected results, exit velocity, whiffs and pitch speed this season, up to a date.
Base-running: runs added by steals and by taking (or not taking) extra bases.
Park sides: what left- and right-handed batters did in each team's home and road games.

Downloaded by scrapers.mlbstats along with everything else; one request per season each
(ten for form, eight for park sides).
"""

import io
import time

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


# --------------------------------------------------------------------------- #
# Form: this season so far
# --------------------------------------------------------------------------- #
# our column → Savant's. solid_speed counts weak contact as 88 mph, so mishits don't blur it.
FORM_COLUMNS = {"pa": "pa", "bip": "bip", "woba": "woba", "xwoba": "xwoba", "exit_velocity": "launch_speed",
                "solid_speed": "hyper_speed", "whiff": "swing_miss_percent", "velocity": "velocity"}


def parse_form(text: str, season: int) -> pd.DataFrame:
    if not text.strip():
        return pd.DataFrame()
    d = pd.read_csv(io.StringIO(text))
    if d.empty:
        return d
    _need(d, {"player_id", *FORM_COLUMNS.values()}, season)
    return d.rename(columns={"player_id": "mlb_id", **{v: k for k, v in FORM_COLUMNS.items()}})[
        ["mlb_id", *FORM_COLUMNS]].drop_duplicates("mlb_id")


def scrape_form(season: int, days: list) -> pd.DataFrame:
    """Every hitter and pitcher from Opening Day up to, not including, each of `days`."""
    frames = []
    for day in days:
        before = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        for group, who in (("hitting", "batter"), ("pitching", "pitcher")):
            time.sleep(0.5)
            resp = requests.get("https://baseballsavant.mlb.com/statcast_search/csv", timeout=120, params={
                "all": "true", "hfGT": "R|", "hfSea": f"{season}|", "player_type": who, "group_by": "name",
                "game_date_gt": f"{season}-03-01", "game_date_lt": before, "min_pitches": 0, "min_results": 0, "min_pas": 0,
                **{f"chk_stats_{c}": "on" for c in ("pa", "bip", "woba", "xwoba", "launch_speed", "velocity")}})
            resp.raise_for_status()
            d = parse_form(resp.content.decode("utf-8-sig"), season)
            if not d.empty:
                frames.append(d.assign(grp=group, as_of=day))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["mlb_id", *FORM_COLUMNS, "grp", "as_of"])


# --------------------------------------------------------------------------- #
# Home and road totals by batter side, for park factors
# --------------------------------------------------------------------------- #
SIDE_COLUMNS = {"pa": "pa", "h": "hits", "doubles": "doubles", "triples": "triples", "hr": "hrs", "bb": "bb", "so": "so"}


def parse_park_sides(text: str, season: int) -> pd.DataFrame:
    """One row per team, indexed by team id."""
    d = pd.read_csv(io.StringIO(text))
    _need(d, {"player_id", *SIDE_COLUMNS.values()}, season)
    if len(d) != 30 or d["player_id"].duplicated().any():
        raise ValueError(f"Expected 30 teams in Savant's download for {season}, got {len(d)} rows")
    return d.set_index("player_id").rename_axis("team_id")[list(SIDE_COLUMNS.values())].set_axis(list(SIDE_COLUMNS), axis=1)


def scrape_park_sides(season: int) -> pd.DataFrame:
    """
    Each team's home and road games, both teams' batters added together, by the side the
    batter stood on (switch hitters count on the side they used).
    """
    frames = []
    for split, where in (("home", "Home"), ("away", "Road")):
        for side in "LR":
            total = 0
            for who in ("batter", "pitcher"):                  # the team's own hitters, then its opponents'
                time.sleep(0.5)
                resp = requests.get("https://baseballsavant.mlb.com/statcast_search/csv", timeout=120, params={
                    "all": "true", "hfGT": "R|", "hfSea": f"{season}|", "player_type": who, "group_by": "team",
                    "home_road": where, "batter_stands": side, "min_pitches": 0, "min_results": 0, "min_pas": 0, "chk_stats_pa": "on"})
                resp.raise_for_status()
                total = total + parse_park_sides(resp.content.decode("utf-8-sig"), season)
            frames.append(total.reset_index().assign(split=split, side=side))
    return pd.concat(frames, ignore_index=True)
