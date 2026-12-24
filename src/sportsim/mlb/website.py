"""
Data files for the Ballpark page on mhutch14.github.io, which plays games in the browser.

    python -m sportsim.mlb.website --update --out ../mhutch14.github.io/pages/ballpark-data
    python -m sportsim.mlb.website --log-only --out ...        # just the daily log, a few seconds

    model.json    what the browser's copy of the engine needs: projected chances per player, parks,
                  handedness, how runners move, each team's likely lineup, rotation and bullpen
    season.json   projected standings, every team's strength, and the schedule with results so far
    log.json      the odds logged before each game (daily.py) and how those games ended
    check.json    (--check) some games as this package sees them, for the browser copy's tests

Only the simulator's own output goes in, plus names, birth hands and the schedule. No player's real
stats, no betting lines, and no player photos or team logos: the page is public.

A GitHub job in the site's repository (.github/workflows/ballpark.yml) runs this every morning.

Before Opening Day rosters are 40-man ones. `trim` cuts them to a likely bullpen, because relievers
who will be in the minors would otherwise pitch. Unsigned free agents are on no team.
"""

import argparse
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb import backtest, daily, db, defense, parks, playing_time, weather
from sportsim.mlb import season as standings
from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.scrapers import mlbstats
from sportsim.mlb.sim import engine, setup

CURRENT = ("park_splits", "people", "games", "moves", "workloads", "actives", "forty_man")
IN_SEASON = ("player_stats", "form")
RELIEVERS = 8                        # in a normal bullpen
ROTATION = 5
STARTERS = 6                         # offered first when picking a starter
ORDER = (2, 0, 3, 1, 4, 5, 6, 7, 8)  # lineup spots 1-9 → which best hitter bats there (0 = best)
FIELDS = .12                         # share of his games a player needs at a position to be put there
SIMS = 20000


def upcoming(today: str = None) -> int:
    """The season to show: from November on, next year's."""
    today = today or mlbstats.today()
    return int(today[:4]) + (today[5:7] >= "11")


def update(season: int):
    """Download what is missing, this season's files again, and rebuild the database."""
    today = mlbstats.today()
    for s, files in daily.files_needed(season).items():
        if old := daily._from_mid_season(s, files):
            mlbstats.scrape_season(s, refresh=True, only=old)
        mlbstats.scrape_season(s, only=files)
    mlbstats.scrape_season(season, refresh=True, only=[*CURRENT, *(IN_SEASON if today >= f"{season}-05-01" else ())])
    path = mlbstats.CSV_ROOT / str(season) / f"forty_man_{season}.csv"
    rosters = pd.read_csv(path)
    if today not in set(rosters["as_of"]):                     # the first of the month is too old to know who is injured
        pd.concat([rosters, mlbstats.scrape_forty_man(season, [today])], ignore_index=True).to_csv(path, index=False)
    for s in range(daily.ELO_FROM, season + 1):
        db.load_season(s)
    for s in range(season - 5, season + 1):
        parks.build_season(s)
    daily.clear_caches()
    playing_time.clear_cache()


def as_of(season: int, today: str = None) -> str:
    """The morning to project from: today, but never before Opening Day."""
    first = db.query("SELECT MIN(date) AS d FROM games WHERE season = ?", (season,))["d"][0]
    return max(first, today or mlbstats.today())


# ---- rosters ------------------------------------------------------------------- #
def trim(s: setup.Season, date: str):
    """Before the season, leave only each team's RELIEVERS best relievers on the active roster, which is used for nothing but bullpens."""
    arms = playing_time.shares("pitching", s.season, date, lambda g, who: s.rates(g, who, s.as_of(date)), s.db_path)
    with db.connect(s.db_path) as con:
        for team, d in arms.items():
            rotation = d.nlargest(ROTATION, "share")["mlb_id"].tolist()
            pen = [i for i in s.bullpen(team, date)[0] if i not in rotation][:RELIEVERS]
            out = sorted(set(s.rosters.pitchers(team, date)) - set(pen))
            con.executemany("DELETE FROM actives WHERE season = ? AND team_id = ? AND mlb_id = ?", [(s.season, team, i) for i in out])


def pick_nine(who: list, share: dict, fit: dict) -> list:
    """[(player, position column)] : the nine most likely starters who can cover every position."""
    best = {0: (0.0, ())}
    for i in who:
        step = dict(best)
        for taken, (total, picks) in best.items():
            for c in range(9):
                if taken >> c & 1 or (c != defense.DH and fit[i][c] < FIELDS):
                    continue
                key, value = taken | 1 << c, total + share[i] + .3 * fit[i][c]
                if key not in step or value > step[key][0]:
                    step[key] = (value, picks + ((i, c),))
        best = step
    if 511 not in best:
        raise ValueError(f"No full lineup from {len(who)} hitters")
    return list(best[511][1])


def in_order(nine: list, woba: dict) -> list:
    ranked = sorted(nine, key=lambda x: -woba[x[0]])
    return [ranked[n] for n in ORDER]


def active_first(who: list, active: set) -> list:
    return sorted(who, key=lambda i: i not in active)


# ---- the files -------------------------------------------------------------------- #
def rounded(x, digits=5):
    return np.round(np.asarray(x, float), digits).tolist()


def model(season: int, date: str, db_path: Path = None) -> dict:
    s = setup.Season(season, db_path=db_path)
    day = s.as_of(date)
    t = s.tables(day)
    rate = lambda g, who: s.rates(g, who, day)                                       # noqa: E731
    shares = {g: playing_time.shares(g, season, date, rate, db_path) for g in playing_time.SPOTS}
    active = {g: set(c.loc[c["status"] == "A", "mlb_id"]) for g in shares for c in [playing_time.candidates(g, season, date, db_path)]}
    scores, listed = defense.position_scores(season, db_path)

    def fit(i):
        return scores[i] if i in scores else np.eye(9)[listed[i]] if i in listed else np.zeros(9)
    people = db.query("SELECT mlb_id, name FROM people WHERE season <= ? ORDER BY season", (season,), db_path=db_path)
    names = dict(zip(people["mlb_id"], people["name"]))
    latest = db.query("SELECT team_id, team, venue_id, venue FROM park_splits WHERE season = ?", (season,), db_path=db_path
                      ).drop_duplicates("team_id").set_index("team_id")
    ratings = backtest.elo([], before=date, db_path=db_path)[1]
    players, teams = {}, []

    def player(i):
        i = int(i)
        return players.setdefault(str(i), {"n": names.get(i, "Unknown"), "b": s.bats.get(i) or "R", "t": s.throws.get(i) or "R"})
    for n, team in enumerate(standings.TEAMS):
        bats = shares["hitting"][team].sort_values("share", ascending=False)
        arms = shares["pitching"][team].sort_values("share", ascending=False)
        who = [int(i) for i in bats["mlb_id"]]
        share = dict(zip(who, bats["share"]))
        chances = dict(zip(who, rate("hitting", who)))
        for i in who:
            player(i).update(bat=rounded(chances[i][:-1]), fit=rounded(fit(i), 3), share=round(float(share[i]), 3), **{
                k[:2]: round(defense.rates(k, season, db_path).get(i, 0.0), 6) for k in defense.PARAMS})
        try:
            nine = pick_nine([i for i in who if i in active["hitting"]], share, {i: fit(i) for i in who})
        except ValueError:                                     # too many injuries for one position
            nine = pick_nine(who, share, {i: fit(i) for i in who})
        nine = in_order(nine, {i: c @ playing_time.WOBA for i, c in chances.items()})
        starts = dict(zip(arms["mlb_id"].astype(int), arms["share"]))
        for i, c in zip(starts, rate("pitching", list(starts))):
            player(i).update(pit=rounded(c[:-1]), bf=round(s.starter_bf(i, date), 2), start=round(float(starts[i]), 3))
        pen = [int(i) for i in s.bullpen(team, date)[0]]
        for i, c in zip(pen, rate("pitching", pen)):
            player(i).setdefault("pit", rounded(c[:-1]))
        row = latest.loc[team]
        teams.append({"id": team, "abbr": row["team"], "venue": int(row["venue_id"]), "elo": round(ratings.get(team, 1500), 1),
                      "division": list(standings.DIVISIONS)[n // 5], "lineup": [i for i, _ in nine],
                      "bench": active_first([i for i in who if i not in dict(nine)], active["hitting"]),
                      "starters": active_first(starts, active["pitching"])[:STARTERS], "arms": active_first(starts, active["pitching"])[STARTERS:], "pen": pen})
    usual = s.usual_weather
    venue = latest.drop_duplicates("venue_id").set_index("venue_id")["venue"]
    trans = pd.read_csv(Path(engine.__file__).with_name("transitions.csv"))
    trans["outcome"] = trans["outcome"].map(OUTCOMES.index)
    return {
        "season": season, "date": date, "stats": day or "preseason", "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": daily.model_version(), "outcomes": OUTCOMES, "league": rounded(t["league"], 6), "level": rounded(setup.LEVEL),
        "home": rounded(s.home_field), "platoon": rounded(s.platoon), "heat": rounded(weather.EFFECTS["heat"]), "wind": rounded(weather.EFFECTS["wind"]),
        "outward": weather.OUTWARD, "runValue": rounded(defense.RUN_VALUE, 6), "paPerGame": defense.PA_PER_GAME, "outsPerGame": defense.OUTS_PER_GAME,
        "best": setup.BEST_ARMS, "starterSd": engine.STARTER_BF_SD, "runsPerTilt": engine.RUNS_PER_TILT, "maxTilt": engine.MAX_TILT,
        "stretch": backtest.BLEND_STRETCH, "eloHome": backtest.ELO_HOME,
        "parks": {str(v): {"name": venue[v], "left": rounded(s.parks[v][0]), "right": rounded(s.parks[v][1]),
                           "temp": round(usual[v][0], 1) if v in usual else None, "out": round(usual[v][1], 2) if v in usual else 0}
                  for v in venue.index if v in s.parks},
        "transitions": trans[["outcome", "bases", "outs", "bases_after", "outs_after", "runs", "n"]].to_numpy().tolist(),
        "players": players, "teams": teams}


def season_file(season: int, date: str, sims: int = SIMS, db_path: Path = None) -> dict:
    power, home = standings.strength(season, date, db_path=db_path)
    t, total = standings.play(season, date, sims, db_path=db_path, known=(power, home))
    games = db.query("SELECT game_pk, date, venue_id, final, home_id, away_id, home_score, away_score FROM games WHERE season = ? ORDER BY date, game_pk",
                     (season,), db_path=db_path)
    teams = []
    for n, r in enumerate(t.itertuples()):
        count = np.bincount(total[:, n], minlength=163)
        low, high = int(np.flatnonzero(count)[0]), int(np.flatnonzero(count)[-1])
        teams.append({"id": r.team_id, "w": r.w, "l": r.l, "strength": round(r.strength, 4), "wins": round(r.wins, 1), "low": round(r.low), "high": round(r.high),
                      "division": round(r.division, 4), "playoffs": round(r.playoffs, 4), "pennant": round(r.pennant, 4), "title": round(r.title, 4),
                      "from": low, "count": count[low:high + 1].tolist()})
    return {"season": season, "date": date, "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "sims": sims,
            "home": round(float(home), 4), "sd": standings.STRENGTH_SD, "teams": teams,
            # [id, date, venue, home, away] and, once played, both scores (home first)
            "games": [[int(g.game_pk), g.date, int(g.venue_id), int(g.home_id), int(g.away_id),
                       *((int(g.home_score), int(g.away_score)) if g.final and g.date < date else ())] for g in games.itertuples()]}


def log_file(season: int, path: Path = None, db_path: Path = None) -> dict:
    """Live predictions only. Each: date, id, away, home, start, chance of a home win (final, sim, Elo, usual home rate), runs, and the score if played."""
    log = daily.read_log(path or daily.LOG_DIR / f"{season}.csv")
    log = log[log["mode"] == "live"]
    games = db.query("SELECT game_pk, date, final, home_score, away_score FROM games WHERE season = ?", (season,), db_path=db_path)
    played = {(g.game_pk, g.date): [int(g.home_score), int(g.away_score)] for g in games[games["final"] == 1].itertuples()}
    return {"season": season, "games": [[r.date, int(r.game_pk), r.away, r.home, r.start, r.p_final, r.p_sim, r.p_elo, r.p_home_rate, r.runs,
                                         *played.get((r.game_pk, r.date), ())] for r in log.itertuples()]}


def check_file(m: dict, season: int, date: str, sims: int = 100000, db_path: Path = None) -> dict:
    """Games between likely lineups: the chances this package works out, and what they lead to. Holds its own cut-down model, so new data can't break it."""
    s = setup.Season(season, db_path=db_path)
    rows, extra = [], [{}, {"temp": 92, "wind": 15, "wind_to": "Out To CF"}, {"temp": 48, "wind": 12, "wind_to": "In From LF"}]
    for n, (h, w) in enumerate(product((0, 7, 13, 19, 25), range(3))):
        away, home = m["teams"][(h + 5 * n + 3) % 30], m["teams"][h]
        rows.append({"date": date, "venue_id": home["venue"], "home_id": home["id"], "away_id": away["id"], "home_sp": home["starters"][w], "away_sp": away["starters"][-1 - w],
                     "home_lineup": " ".join(map(str, home["lineup"])), "away_lineup": " ".join(map(str, away["lineup"])), **extra[w]})
    out = []
    for n, row in enumerate(rows):
        x = s.prepare(pd.DataFrame([row]))
        score = engine.simulate(**x, sims=sims, seed=n)[0]
        out.append({**row, "chances": rounded(x["chances"][0]), "bf": rounded(x["starter_bf"][0]), "running": rounded(x["running"][0]),
                    "p": float((score[:, 1] > score[:, 0]).mean()), "runs": rounded(score.mean(axis=0), 4), "sd": rounded(score.std(axis=0), 4)})
    used = [t for t in m["teams"] if any(t["id"] in (r["home_id"], r["away_id"]) for r in rows)]
    ids = {str(i) for t in used for k in ("lineup", "starters", "pen") for i in t[k]}
    small = {**m, "teams": [{**t, "bench": [], "arms": []} for t in used], "players": {i: p for i, p in m["players"].items() if i in ids}}
    return {"sims": sims, "model": small, "games": out}


def main():
    ap = argparse.ArgumentParser(description="Write the data files for the Ballpark web page")
    ap.add_argument("--season", type=int, default=upcoming(), help="default: this year's, from November next year's")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--update", action="store_true", help="download the latest rosters, schedule and results first")
    ap.add_argument("--logs", type=Path, default=daily.LOG_DIR, help="folder of the daily logs, <season>.csv (default: predictions/)")
    ap.add_argument("--log-only", action="store_true", help="write only log.json")
    ap.add_argument("--check", type=Path, metavar="FILE", help="also write test games for the browser copy of the engine")
    args = ap.parse_args()
    if args.update:
        update(args.season)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {args.out / "log.json": log_file(args.season, args.logs / f"{args.season}.csv")}
    if not args.log_only:
        date = as_of(args.season)
        if mlbstats.today() < date:
            trim(setup.Season(args.season), date)
        m = model(args.season, date)
        files |= {args.out / "model.json": m, args.out / "season.json": season_file(args.season, date)}
        if args.check:
            files[args.check] = check_file(m, args.season, date)
    for path, d in files.items():
        path.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"{path}: {path.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
