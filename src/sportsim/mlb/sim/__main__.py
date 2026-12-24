"""
Simulate one matchup.

    python -m sportsim.mlb.sim NYY BOS                     # away team first, then home
    python -m sportsim.mlb.sim NYY BOS --date 2026-08-15   # as things stood on that date
    python -m sportsim.mlb.sim NYY BOS --box               # and the box score of one simulated game

If the two teams played on that date, the real lineups and starting pitchers are used.
Otherwise each team's most recent lineup and its most recent starter.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from sportsim.mlb import backtest, db, weather
from sportsim.mlb.sim import engine, setup
from sportsim.mlb.sim.boxscore import BoxScore


def latest(games: pd.DataFrame, team: int) -> tuple:
    """(lineup, starting pitcher) from the team's last game with a full lineup."""
    for g in games.iloc[::-1].itertuples():
        side = "home" if g.home_id == team else "away" if g.away_id == team else None
        if side and len(setup.ids(getattr(g, f"{side}_lineup"))) == 9:
            return getattr(g, f"{side}_lineup"), getattr(g, f"{side}_sp")
    sys.exit("No earlier game with a full lineup for one of these teams this season - try a later --date.")


def find_game(away: int, home: int, venue: int, season: int, date: str) -> tuple:
    """(one-row frame for Season.prepare, whether it is a real scheduled game)."""
    g = db.query("SELECT * FROM games WHERE season = ? AND date <= ? ORDER BY date, game_pk", (season, date))
    real = g[(g["date"] == date) & (g["home_id"] == home) & (g["away_id"] == away)]
    real = real[[len(setup.ids(h)) == 9 and len(setup.ids(a)) == 9 for h, a in zip(real["home_lineup"], real["away_lineup"])]]
    if len(real):
        return real.head(1), True
    before = g[g["date"] < date]
    (al, asp), (hl, hsp) = latest(before, away), latest(before, home)
    return pd.DataFrame([{"date": date, "venue_id": venue, "home_id": home, "away_id": away, "home_lineup": hl,
                          "away_lineup": al, "home_sp": hsp, "away_sp": asp}]), False


def main():
    ap = argparse.ArgumentParser(description="Simulate one MLB matchup")
    ap.add_argument("away")
    ap.add_argument("home")
    ap.add_argument("--date", help="YYYY-MM-DD (default: day after the last game loaded)")
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--temp", type=float, help="temperature in F (default: on file, else usual for the park)")
    ap.add_argument("--wind", help='for example "12 mph, Out To CF"; used with --temp')
    ap.add_argument("--box", type=int, nargs="?", const=1, metavar="N", help="also print the box score of the Nth simulated game (default: the 1st)")
    args = ap.parse_args()
    if args.box is not None and not 1 <= args.box <= args.sims:
        ap.error(f"--box must be between 1 and {args.sims}, the number of sims")

    if not db.has_table("games"):
        sys.exit("No games loaded. Run: python -m sportsim.mlb.scrapers.mlbstats, then python -m sportsim.mlb.db build")
    last = db.query("SELECT MAX(date) AS d FROM games WHERE final = 1")["d"][0]
    date = args.date or (pd.Timestamp(last) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    season = int(date[:4])
    teams = db.query("SELECT DISTINCT team, team_id, venue_id, venue FROM park_splits WHERE season = ?", (season,)).set_index("team")
    away, home = args.away.upper(), args.home.upper()
    for t in (away, home):
        if t not in teams.index:
            sys.exit(f"Unknown team {t} for {season}. Choose from: {' '.join(sorted(teams.index)) or 'nothing loaded'}")

    game, real = find_game(int(teams.at[away, "team_id"]), int(teams.at[home, "team_id"]),
                           int(teams.at[home, "venue_id"]), season, date)
    if args.temp is not None:
        speed, _, to = (args.wind or "0 mph, None").partition(" mph, ")
        if not speed.isdigit() or (args.wind and to not in weather.OUTWARD and to not in ("L To R", "R To L", "Varies", "Calm", "None")):
            sys.exit(f'Write wind like "12 mph, Out To CF". Directions that matter: {", ".join(weather.OUTWARD)}')
        game = game.assign(temp=args.temp, wind=int(speed), wind_to=to)
    elif args.wind:
        sys.exit("--wind needs --temp as well")
    box = BoxScore(keep=args.box) if args.box else None
    scores = engine.simulate(**setup.Season(season).prepare(game), sims=args.sims, box=box)[0]
    p = float((scores[:, 1] > scores[:, 0]).mean())
    _, rating = backtest.elo([], before=date)
    p_elo = backtest.elo_chance(rating[int(teams.at[home, "team_id"])], rating[int(teams.at[away, "team_id"])])
    p_final = float(backtest.blend(np.clip(p, .001, .999), p_elo))

    names = db.query("SELECT mlb_id, name FROM people WHERE season = ?", (season,)).set_index("mlb_id")["name"]
    row = game.iloc[0]

    def starter(side):
        return "unknown" if pd.isna(row[f"{side}_sp"]) else names.get(int(row[f"{side}_sp"]), "unknown")

    print(f"{away} at {home}, {teams.at[home, 'venue']}, {date}  ({args.sims:,} sims)")
    print("Real lineups and starters for this game" if real else "Hypothetical game: each team's most recent lineup and starter")
    print(f"Starters: {starter('away')} vs {starter('home')}\n")
    print(f"{'':16}{away:>7}{home:>7}")
    print(f"{'Win chance':16}{1 - p_final:>7.1%}{p_final:>7.1%}   (sim {p:.1%}, Elo {p_elo:.1%} for {home})")
    print(f"{'Average runs':16}{scores[:, 0].mean():>7.2f}{scores[:, 1].mean():>7.2f}")
    top = pd.Series([f"{a}-{h}" for a, h in scores]).value_counts(normalize=True).head(5)
    print(f"\nMost common scores ({away}-{home}): " + ", ".join(f"{s} ({v:.1%})" for s, v in top.items()))
    if box:
        lineups = [[names.get(i, "unknown") for i in setup.ids(row[f"{side}_lineup"])] for side in ("away", "home")]
        print(f"\nBox score of simulated game {args.box:,} (one possible game, not a forecast)\n")
        print(box.text(0, args.box - 1, (away, home), lineups, (starter("away"), starter("home"))))


if __name__ == "__main__":
    main()
