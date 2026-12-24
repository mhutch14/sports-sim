"""
Do the MLB Stats API and Baseball-Reference agree? Compares league-wide season totals.

    python -m sportsim.mlb.crosscheck --season 2026

Needs both sources loaded (scrapers.mlbstats and scrapers.bref, then db build).
"""

import argparse
import sys

import pandas as pd

from sportsim.mlb import db

COLUMNS = ["pa", "h", "doubles", "triples", "hr", "bb", "so", "hbp"]


def compare(season: int, db_path=None) -> pd.DataFrame:
    sums = ", ".join(f"SUM({c}) AS {c}" for c in COLUMNS)
    api = db.query(f"SELECT {sums} FROM player_stats WHERE season = ? AND as_of = 'final' AND grp = 'hitting'", (season,), db_path=db_path)
    bref = db.query(f"SELECT {sums} FROM batting_totals WHERE season = ?", (season,), db_path=db_path)
    out = pd.DataFrame({"Stats API": api.iloc[0], "Baseball-Reference": bref.iloc[0]}).astype(float)
    out["difference %"] = 100 * (out["Stats API"] / out["Baseball-Reference"] - 1)
    return out


def main():
    ap = argparse.ArgumentParser(description="Compare the two data sources")
    ap.add_argument("--season", type=int, default=2026)
    args = ap.parse_args()
    if not (db.has_table("player_stats") and db.has_table("batting_totals")):
        sys.exit("Load both sources first: scrapers.mlbstats, scrapers.bref, then db build")
    print(compare(args.season).round(2).to_string())


if __name__ == "__main__":
    main()
