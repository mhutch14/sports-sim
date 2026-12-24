"""
MLB Stats API client: team home/road splits, the raw material for park factors.

For each season it saves data/mlb/<season>/park_splits_<season>.csv with two rows per
team (split = home / away). Counts cover BOTH teams in those games: what the team hit
plus what its pitchers allowed.

Usage (from the repo root):
    python -m sportsim.mlb.scrapers.mlbstats                    # 2026 and the two seasons before
    python -m sportsim.mlb.scrapers.mlbstats --season 2025 --years 1

Three requests per season.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://statsapi.mlb.com/api/v1"
DELAY_SECONDS = 1.0
REPO_ROOT = Path(__file__).resolve().parents[4]
CSV_ROOT = REPO_ROOT / "data" / "mlb"

# Stats API abbreviation → Baseball-Reference abbreviation, where they differ
TO_BREF = {"AZ": "ARI", "CWS": "CHW", "KC": "KCR", "SD": "SDP", "SF": "SFG", "TB": "TBR", "WSH": "WSN"}

# our column → Stats API key ("pa" is handled separately: pitchers have battersFaced)
STATS = {"r": "runs", "h": "hits", "doubles": "doubles", "triples": "triples", "hr": "homeRuns",
         "bb": "baseOnBalls", "so": "strikeOuts", "hbp": "hitByPitch"}


def get(path: str, **params) -> dict:
    time.sleep(DELAY_SECONDS)
    resp = requests.get(f"{BASE}/{path}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def parse_teams(payload: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "mlb_id": t["id"],
        "team": TO_BREF.get(t["abbreviation"], t["abbreviation"]),
        "venue_id": t["venue"]["id"],
        "venue": t["venue"]["name"],
    } for t in payload["teams"]])


def parse_splits(payload: dict, group: str) -> pd.DataFrame:
    """One row per team per split. A missing stat raises KeyError rather than becoming 0."""
    pa_key = "plateAppearances" if group == "hitting" else "battersFaced"
    rows = []
    for block in payload["stats"]:
        for s in block["splits"]:
            code = s["split"]["code"]
            if code not in ("h", "a"):
                continue
            st = s["stat"]
            rows.append({"mlb_id": s["team"]["id"], "split": {"h": "home", "a": "away"}[code],
                         "g": int(st["gamesPlayed"]), "pa": int(st[pa_key]),
                         **{col: int(st[key]) for col, key in STATS.items()}})
    return pd.DataFrame(rows)


def combine(teams: pd.DataFrame, hitting: pd.DataFrame, pitching: pd.DataFrame) -> pd.DataFrame:
    """Add each team's hitting and its opponents' hitting (= its pitching) together."""
    keys = ["mlb_id", "split"]
    both = hitting.merge(pitching, on=keys, suffixes=("", "_opp"), validate="one_to_one")
    for col in ["pa", *STATS]:
        both[col] = both[col] + both.pop(f"{col}_opp")
    both = both.drop(columns="g_opp")
    out = teams.merge(both, on="mlb_id", validate="one_to_many")
    if len(out) != 2 * len(teams):
        raise ValueError(f"Expected home and away rows for {len(teams)} teams, got {len(out)} rows")
    return out.drop(columns="mlb_id")


def scrape_season(season: int, csv_root: Path = None) -> Path:
    teams = parse_teams(get("teams", sportId=1, season=season))
    splits = {g: parse_splits(get("teams/stats", stats="statSplits", sitCodes="h,a", group=g,
                                  season=season, sportId=1, gameType="R",
                                  limit=500), g)          # default is only 50 rows
              for g in ("hitting", "pitching")}
    folder = Path(csv_root or CSV_ROOT) / str(season)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"park_splits_{season}.csv"
    combine(teams, splits["hitting"], splits["pitching"]).to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser(description="Download team home/road splits from the MLB Stats API")
    ap.add_argument("--season", type=int, default=2026, help="latest season to fetch")
    ap.add_argument("--years", type=int, default=3, help="how many seasons, counting back")
    args = ap.parse_args()
    for season in range(args.season - args.years + 1, args.season + 1):
        print(f"{season}: {scrape_season(season)}")


if __name__ == "__main__":
    main()
