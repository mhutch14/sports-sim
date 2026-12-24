"""
Betting lines: the toughest test for the sim.

Sportsbooks see injuries, weather and every other model, so their closing odds are the best
public estimate of a game's true chances. This module loads closing home-win probabilities,
with the bookmakers' margin already removed, and ties each one to a game.

Getting the data (free, about ten seconds in a browser):
 1. Open https://data.mendeley.com/datasets/5mygfmbjsj/1
 2. Download mlb_2026_closing_prices_vs_results.csv
 3. Put it in the project's data/odds/ folder
 4. python -m sportsim.mlb.odds
 5. python -m sportsim.mlb.backtest market

Source: "Closing odds vs results across 14 sports leagues, 2021-2026", Bet Better,
doi:10.17632/5mygfmbjsj.1, CC BY 4.0.

Other sources work too, as CSVs with the same columns: date_utc, home_team, away_team,
home_no_vig_close_prob, home_score, away_score.
"""

import sys
from pathlib import Path

import pandas as pd

from sportsim.mlb import db

ODDS_DIR = db.DATA_DIR / "odds"
NEEDED = ["date_utc", "home_team", "away_team", "home_no_vig_close_prob", "home_score", "away_score"]

NICKNAMES = {
    "diamondbacks": "ARI", "d-backs": "ARI", "athletics": "ATH", "braves": "ATL", "orioles": "BAL", "red sox": "BOS",
    "cubs": "CHC", "white sox": "CHW", "reds": "CIN", "guardians": "CLE", "rockies": "COL", "tigers": "DET",
    "astros": "HOU", "royals": "KCR", "angels": "LAA", "dodgers": "LAD", "marlins": "MIA", "brewers": "MIL",
    "twins": "MIN", "mets": "NYM", "yankees": "NYY", "phillies": "PHI", "pirates": "PIT", "padres": "SDP",
    "mariners": "SEA", "giants": "SFG", "cardinals": "STL", "rays": "TBR", "rangers": "TEX", "blue jays": "TOR",
    "nationals": "WSN",
}
OTHER_CODES = {"AZ": "ARI", "OAK": "ATH", "CWS": "CHW", "KC": "KCR", "SD": "SDP", "SF": "SFG", "TB": "TBR",
               "WSH": "WSN", "WAS": "WSN"}


def team_code(name: str) -> str:
    """'New York Yankees', 'Yankees' or 'NYY' → 'NYY'. Unknown names raise."""
    low = str(name).strip().lower()
    for nick, code in NICKNAMES.items():
        if low.endswith(nick):
            return code
    code = OTHER_CODES.get(low.upper(), low.upper())
    if code not in NICKNAMES.values():
        raise ValueError(f"Unknown team in odds file: {name!r}")
    return code


def match(odds: pd.DataFrame, games: pd.DataFrame, codes: dict) -> pd.DataFrame:
    """
    One row per game: game_pk, season, p_market. A game matches on both teams, the final
    score, and the date (UTC dates run up to a day ahead for night games). Rows matching no
    game, or more than one, are left out rather than guessed.
    codes: (season, team_id) → team abbreviation.
    """
    missing = [c for c in NEEDED if c not in odds.columns]
    if missing:
        raise ValueError(f"Odds file lacks columns {missing}")
    o = odds.dropna(subset=NEEDED).copy()
    o["row"] = range(len(o))
    o["day"] = pd.to_datetime(o["date_utc"], utc=True).dt.tz_localize(None).dt.normalize()
    o["home"], o["away"] = o["home_team"].map(team_code), o["away_team"].map(team_code)
    g = games.copy()
    g["home"] = [codes.get(k) for k in zip(g["season"], g["home_id"])]
    g["away"] = [codes.get(k) for k in zip(g["season"], g["away_id"])]
    # The A's were OAK through 2024
    g[["home", "away"]] = g[["home", "away"]].replace(OTHER_CODES)
    g["game_day"] = pd.to_datetime(g["date"])
    m = o.merge(g[["season", "game_pk", "game_day", "home", "away", "home_score", "away_score"]],
                on=["home", "away", "home_score", "away_score"])
    m = m[(m["day"] - m["game_day"]).dt.days.isin([0, 1])]
    # Two prices for one game usually means one belongs to the next game of the series and
    # got the wrong result attached. We can't tell which, so neither is used.
    unclear = m.duplicated("row", keep=False) | m.duplicated("game_pk", keep=False)
    n_unclear, n_found = m.loc[unclear, "row"].nunique(), m["row"].nunique()
    m = m[~unclear]
    m = m[m["home_no_vig_close_prob"].between(0.01, 0.99)]
    out = m[["season", "game_pk", "home_no_vig_close_prob"]].rename(columns={"home_no_vig_close_prob": "p_market"})
    out.attrs = {"unclear": n_unclear, "not_found": len(odds) - n_found}
    return out


def main():
    files = sorted(ODDS_DIR.glob("*.csv"))
    if not files:
        sys.exit(f"No CSV files in {ODDS_DIR}.\n\n{__doc__[__doc__.index('Getting the data'):]}")
    odds = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    games = db.query("SELECT * FROM games WHERE final = 1")
    codes = {(r.season, r.team_id): r.team for r in db.query("SELECT DISTINCT season, team_id, team FROM park_splits").itertuples()}
    out = match(odds, games, codes)
    with db.connect() as con:
        out.to_sql("odds", con, if_exists="replace", index=False)
    print(f"Matched {len(out)} of {len(odds)} rows to games "
          f"({', '.join(f'{s}: {n}' for s, n in out['season'].value_counts().sort_index().items())})")
    print(f"Left out: {out.attrs['unclear']} rows where a game has two prices or a price fits two games, "
          f"{out.attrs['not_found']} with no such regular-season game")
    if out.attrs["not_found"] > 0.05 * len(odds):
        print("More than 5% fit no game - check the file's teams, dates and scores before trusting the comparison.")


if __name__ == "__main__":
    main()
