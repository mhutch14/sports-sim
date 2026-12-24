"""
Log win odds before each game, then score them.

    python -m sportsim.mlb.daily run                 # update the data, log every game whose lineups are posted
    python -m sportsim.mlb.daily run --watch 20      # the same, looking again every 20 minutes until the last game
    python -m sportsim.mlb.daily score               # the season so far, next to Elo and the usual home win rate
    python -m sportsim.mlb.daily replay 2026-07-20 2026-08-02 --log predictions/dry-run-2026.csv

Lineups come out a few hours before each game, so without --watch, run it several times a day.
The first run of a day updates the data (a few minutes); on a new machine it first downloads
what is missing (about 10 minutes).

The log is predictions/<season>.csv, one line per game, kept in git. Lines are only ever added:
a game is logged once, before its first pitch, with the time, the lineups used and the model
version, and `run` and `score` stop if a line that was committed has changed since.

`replay` runs past days as if live. It works on a copy of the database without anything from
that day on, and reads the versions MLB kept of each game's page, so a lineup only counts once
it was up. MLB keeps few of them: a scratch between two versions goes unnoticed.
"""

import argparse
import csv
import hashlib
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from sportsim.mlb import backtest, db, defense, parks, projections as proj
from sportsim.mlb.scrapers import mlbstats
from sportsim.mlb.sim import engine, setup

LOG_DIR = db.REPO_ROOT / "predictions"
EASTERN = ZoneInfo("America/New_York")
SIMS = 20000                         # the odds of one game are then good to about 0.35 points
ELO_FROM = 2018                      # Elo starts here, so that every machine gets the same ratings
NOT_STARTED = ("S", "P")             # MLB's codes: scheduled, and pre-game (warm-up and delayed starts included)

# What the sim reads from past seasons, and what changes during one
PAST = ("park_splits", "player_stats", "platoon", "pitch_quality", "fielding", "running", "people", "weather", "games")
EVERY_DAY = ("park_splits", "people", "games", "moves", "workloads")
EVERY_MONTH = ("actives", "player_stats", "form")
# Parts of the package that can't change the odds. Anything else, new files included, counts as the model.
NOT_MODEL = ("daily.py", "crossval.py", "crosscheck.py", "season.py", "odds.py", "playing_time.py", "playing_time_weights.csv",
             "scrapers/bref.py", "sim/__main__.py", "sim/boxscore.py", "website.py")

COLUMNS = ["logged_at", "mode", "date", "game_pk", "start", "away", "home", "p_final", "p_sim", "p_elo", "p_home_rate", "runs", "sims",
           "model", "commit", "stats_as_of", "away_sp", "home_sp", "away_lineup", "home_lineup", "temp", "wind", "wind_to"]


# --------------------------------------------------------------------------- #
# Which model
# --------------------------------------------------------------------------- #
def model_version(package: Path = Path(__file__).parent) -> str:
    """Fingerprint of the code and weights behind the odds: the same as long as none of it changes."""
    h = hashlib.sha256()
    for f in sorted(package.rglob("*"), key=lambda f: f.relative_to(package).as_posix()):
        name = f.relative_to(package).as_posix()
        if f.suffix in (".py", ".csv") and name not in NOT_MODEL:
            h.update(name.encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")       # same on Windows
    return h.hexdigest()[:10]


def _git(*args, cwd: Path = db.REPO_ROOT):
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    except FileNotFoundError:                                  # git not installed
        return None
    return done.stdout if done.returncode == 0 else None


def commit() -> str:
    """Where to find that code: the commit, with a + if the package has uncommitted changes."""
    head = _git("rev-parse", "--short=10", "HEAD")
    return head.strip() + ("+" if _git("status", "--porcelain", "--", "src") else "") if head else "unknown"


# --------------------------------------------------------------------------- #
# The log
# --------------------------------------------------------------------------- #
def read_log(path: Path) -> pd.DataFrame:
    """One row per game and date. If two machines logged the same game, the first one counts."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    log = pd.read_csv(path, dtype={"commit": str, "model": str})
    return log.sort_values("logged_at", kind="stable").drop_duplicates(["date", "game_pk"]).reset_index(drop=True)


def append(path: Path, rows: list) -> list:
    """Add lines for games not in the log yet; existing ones are never touched. Returns the rows added."""
    path = Path(path)
    have = set(read_log(path)[["date", "game_pk"]].itertuples(index=False, name=None))
    new = [r for r in rows if (r["date"], r["game_pk"]) not in have]
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, COLUMNS, lineterminator="\n")
            if fresh:
                out.writeheader()
            out.writerows(new)
    return new


def check_untouched(path: Path):
    """Stop if a line committed to git is no longer in the file as it was."""
    path = Path(path).resolve()
    saved = _git("show", f"HEAD:./{path.name}", cwd=path.parent) if path.parent.exists() else None
    if saved:
        now = set(path.read_text(encoding="utf-8").splitlines()) if path.exists() else set()
        gone = [line for line in saved.splitlines() if line not in now]
        if gone:
            raise SystemExit(f"{len(gone)} saved line(s) of {path.name} were changed or removed. Predictions must stay as they were logged.\n"
                             f"Compare with `git diff {path.name}`. First one:\n  {gone[0][:200]}")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def files_needed(season: int) -> dict:
    """{past season: files} the odds depend on: three full seasons, two more for the park factors of the oldest, results for Elo."""
    need = {s: ["games"] for s in range(ELO_FROM, season)}
    for s in range(season - 5, season):
        need[s] = list(PAST) if s >= season - 3 else sorted({*need.get(s, []), "park_splits"})
        if "park_sides" in mlbstats.SCRAPES:                   # park factors by batter side, where the model has them
            need[s].append("park_sides")
    return dict(sorted(need.items()))


def _loaded(season: int, files) -> bool:
    return all(db.has_table(t) and len(db.query(f'SELECT 1 FROM "{t}" WHERE season = ? LIMIT 1', (season,))) for t in files)


def _from_mid_season(season: int, files) -> list:
    """Files downloaded before the season was over."""
    paths = {f: mlbstats.CSV_ROOT / str(season) / f"{f}_{season}.csv" for f in files}
    return [f for f, p in paths.items() if p.exists() and p.stat().st_mtime < datetime(season, 11, 1).timestamp()]


def clear_caches():
    proj.clear_cache()
    defense.clear_cache()


def month_due(season: int, today: str, last: str) -> bool:
    """Has a start-of-month snapshot come up since the last update?"""
    due = [d for d in (f"{season}-04-01", *mlbstats.snapshot_dates(season)) if d <= today]
    return not last or not due or last < due[-1]               # before April 1 rosters change daily


def update(season: int):
    """Bring the database up to date. Does nothing if that was already done today."""
    today, stamp = mlbstats.today(), mlbstats.CSV_ROOT / str(season) / "updated.txt"
    last = stamp.read_text().strip() if stamp.exists() else ""
    changed = False
    for s, files in files_needed(season).items():
        got = mlbstats.scrape_season(s, refresh=True, only=old) if (old := _from_mid_season(s, files)) else []
        got += mlbstats.scrape_season(s, only=files)
        if got or not _loaded(s, files):
            print(f"{s}: {', '.join(got) or 'loading'}", flush=True)
            db.load_season(s)
            changed = True
    if changed or last != today or not _loaded(season, ["games", "people"]):
        files = [*EVERY_DAY, *(EVERY_MONTH if month_due(season, today, last) else ())]
        print(f"{season}: updating {', '.join(files)}", flush=True)
        mlbstats.scrape_season(season, refresh=True, only=files)
        db.load_season(season)
        for s in range(season - 5, season + 1):
            parks.build_season(s)
        yesterday = (pd.Timestamp(today) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        if db.query("SELECT 1 FROM games WHERE date = ? AND final = 0", (yesterday,)).empty:      # else a late game is still on: again next time
            stamp.write_text(today)
    clear_caches()


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
def ready(g: dict, now: datetime) -> bool:
    """Not started, and both lineups and starters announced."""
    # Second games of a doubleheader follow the first, whatever their listed time
    early = now < datetime.fromisoformat(g["start"].replace("Z", "+00:00")) or g["loose_start"]
    return g["state"] in NOT_STARTED and early and all(
        len(setup.ids(g[f"{t}_lineup"])) == 9 and g[f"{t}_sp"] is not None for t in ("home", "away"))


def predict(games: list, season: int, date: str, sims: int = SIMS, db_path: Path = None) -> list:
    """Log rows (without time and version) for games as returned by mlbstats.pregame."""
    if not games:
        return []
    s = setup.Season(season, db_path=db_path)
    rating = backtest.elo([], before=date, db_path=db_path)[1]
    usual = backtest.home_rate(season, db_path)
    names = db.query("SELECT DISTINCT team_id, team FROM park_splits WHERE season = ?", (season,), db_path=db_path).set_index("team_id")["team"]
    rows = []
    for g in games:
        one = pd.DataFrame([g]) if g["temp"] is not None else pd.DataFrame([g]).drop(columns=["temp", "wind", "wind_to"])
        scores = engine.simulate(**s.prepare(one), sims=sims, seed=g["game_pk"])[0]      # own seed: the same odds whichever games it is run with
        p = ((scores[:, 1] > scores[:, 0]).sum() + .5) / (sims + 1)
        elo = backtest.elo_chance(rating.get(g["home_id"], 1500), rating.get(g["away_id"], 1500))
        rows.append({**{c: g[c] for c in ("date", "game_pk", "start", "away_sp", "home_sp", "away_lineup", "home_lineup", "temp", "wind", "wind_to")},
                     "away": names.get(g["away_id"], g["away_id"]), "home": names.get(g["home_id"], g["home_id"]),
                     "p_final": round(float(backtest.blend(p, elo)), 4), "p_sim": round(float(p), 4), "p_elo": round(float(elo), 4),
                     "p_home_rate": round(usual, 4), "runs": round(float(scores.sum(axis=1).mean()), 2), "sims": sims,
                     "stats_as_of": s.as_of(date) or "preseason"})
    return rows


def log_day(path: Path, date: str, sims: int = SIMS, at: datetime = None, db_path: Path = None) -> tuple:
    """
    Log the day's games that are ready and not logged yet. Returns (rows added, games still to come).
    `at`: replay the day as it stood at that moment, instead of now.
    """
    done = set(read_log(path)[["date", "game_pk"]].itertuples(index=False, name=None))
    stamp = at and at.strftime("%Y%m%d_%H%M%S")
    with ThreadPoolExecutor(4) as pool:
        games = list(pool.map(lambda pk: mlbstats.pregame(pk, stamp), [pk for pk in mlbstats.scheduled(date) if (date, pk) not in done]))
    games = [g for g in games if g["date"] == date]
    if at:                                                     # MLB kept nothing this early: not announced, as far as we know
        games = [g | ({"away_lineup": "", "home_lineup": ""} if g["seen"] > stamp else {}) for g in games]
    now = at or datetime.now(timezone.utc)
    rows = predict([g for g in games if ready(g, now)], int(date[:4]), date, sims, db_path)
    # Simulating takes a while: check the clock once more
    now, loose = at or datetime.now(timezone.utc), {g["game_pk"]: g["loose_start"] for g in games}
    rows = [r for r in rows if loose[r["game_pk"]] or now < datetime.fromisoformat(r["start"].replace("Z", "+00:00"))]
    extra = {"logged_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "mode": "replay" if at else "live",
             "model": model_version(), "commit": commit()}
    added = append(path, [r | extra for r in rows])
    logged = {r["game_pk"] for r in rows}
    waiting = [g for g in games if g["game_pk"] not in logged and g["state"] in NOT_STARTED
               and (g["loose_start"] or now < datetime.fromisoformat(g["start"].replace("Z", "+00:00")))]
    return added, waiting


def show(rows: list):
    for r in rows:
        start = datetime.fromisoformat(r["start"].replace("Z", "+00:00")).astimezone(EASTERN).strftime("%H:%M")
        print(f"  {r['date']} {start} ET  {r['away']} at {r['home']}: {r['home']} {r['p_final']:.1%}  (sim {r['p_sim']:.1%}, Elo {r['p_elo']:.1%})", flush=True)


def run(path: Path = None, sims: int = SIMS, watch: int = None):
    date = mlbstats.today()
    path = Path(path or LOG_DIR / f"{date[:4]}.csv")
    check_untouched(path)
    if not mlbstats.scheduled(date):
        print(f"No regular-season games on {date}.")
        return
    update(int(date[:4]))
    while True:
        try:
            added, waiting = log_day(path, date, sims)
            print(f"{datetime.now(EASTERN):%H:%M} ET: {len(added)} games logged, {len(waiting)} waiting for lineups", flush=True)
            show(added)
        except mlbstats.requests.RequestException as e:        # a dropped connection shouldn't end a day of watching
            if not watch:
                raise
            print(f"{datetime.now(EASTERN):%H:%M} ET: {e}. Will try again.", flush=True)
            waiting = True
        if not (watch and waiting) or mlbstats.today() != date:
            break
        time.sleep(watch * 60)
    print(f"Log: {path}")


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #
def as_known(date: str, target: Path, source: Path = None) -> Path:
    """Copy of the database holding only what was known on the morning of `date`."""
    season = int(date[:4])
    shutil.copyfile(source or db.DB_PATH, target)
    with db.connect(target) as con:
        tables = {t: {c[1] for c in con.execute(f'PRAGMA table_info("{t}")')} for (t,) in
                  con.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
        for t, cols in tables.items():
            con.execute(f'DELETE FROM "{t}" WHERE season > ?', (season,))
            this = f'DELETE FROM "{t}" WHERE season = ?'
            if t == "games":
                con.execute("UPDATE games SET final = 0, home_score = NULL, away_score = NULL, home_lineup = NULL, away_lineup = NULL, "
                            "home_sp = NULL, away_sp = NULL WHERE season = ? AND date >= ?", (season, date))
            elif t == "park_splits":                           # needed for who plays where, but not the numbers
                numbers = [c for c in cols if c not in ("season", "team_id", "team", "venue_id", "venue", "split")]
                con.execute(f"UPDATE park_splits SET {', '.join(f'{c} = 0' for c in numbers)} WHERE season = ?", (season,))
            elif t == "people":
                pass
            elif t == "moves":
                con.execute(f"{this} AND date > ?", (season, date))
            elif t == "workloads":
                con.execute(f"{this} AND date >= ?", (season, date))
            elif "as_of" in cols:                              # 'final' sorts after any date
                con.execute(f"{this} AND as_of > ?", (season, date))
            else:                                              # full-season numbers and records of games played
                con.execute(this, (season,))
    return target


def replay(first: str, last: str, path: Path, sims: int = SIMS, hours=(12, 15, 18, 21)):
    """Run every day from `first` to `last` as if live, looking at each of `hours` (ET)."""
    check_untouched(path)
    for day in pd.date_range(first, last):
        date = day.strftime("%Y-%m-%d")
        with tempfile.TemporaryDirectory() as folder:
            known = as_known(date, Path(folder) / f"{date}.db")
            n = 0
            for h in hours:
                at = datetime(day.year, day.month, day.day, tzinfo=EASTERN) + timedelta(hours=h)
                n += len(log_day(path, date, sims, at.astimezone(timezone.utc), known)[0])
            print(f"{date}: {n} of {len(mlbstats.scheduled(date))} scheduled games logged", flush=True)
        clear_caches()


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #
def results(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The logged games that were played on the day they were logged for, in backtest's columns."""
    played = games[(games["final"] == 1) & (games["home_score"] != games["away_score"])].dropna(subset=["home_score", "away_score"])
    d = log.merge(played, on=["game_pk", "date"], suffixes=("", "_real"))
    d["changed"] = False
    for side in ("away", "home"):
        d["changed"] |= (d[f"{side}_lineup"] != d[f"{side}_lineup_real"]) | (d[f"{side}_sp"].astype(float) != d[f"{side}_sp_real"].astype(float))
    return d.rename(columns={"p_sim": "p_home", "p_final": "blend", "p_elo": "elo", "p_home_rate": "home team"}).assign(**{
        "coin flip": .5, "home_win": (d["home_score"] > d["away_score"]).astype(int), "actual_runs": d["home_score"] + d["away_score"]})


def score(path: Path, games: pd.DataFrame = None) -> pd.DataFrame:
    check_untouched(path)
    log = read_log(path)
    if log.empty:
        raise SystemExit(f"Nothing logged in {path}")
    if games is None:
        games = pd.concat([mlbstats.scrape_games(s) for s in sorted({int(d[:4]) for d in log["date"]})], ignore_index=True)
    d = results(log, games)
    span = games[(games["final"] == 1) & games["date"].between(log["date"].min(), log["date"].max())]
    missed = ~pd.MultiIndex.from_frame(span[["date", "game_pk"]]).isin(pd.MultiIndex.from_frame(log[["date", "game_pk"]]))
    kind = "Replay, not real predictions" if (log["mode"] == "replay").any() else "Logged before each game"
    print(f"{kind}: {log['date'].min()} to {log['date'].max()}, model {', '.join(log['model'].unique())}")
    print(f"{len(log)} games logged, {len(d)} scored, {len(log) - len(d)} not finished or moved to another day. "
          f"{missed.sum()} finished games in those days were not logged.")
    if d.empty:
        return d
    print(f"{d['changed'].sum()} had a lineup or starter changed after logging; they count as logged.\n")
    backtest.print_scores(d)
    if len(d) < 1000:
        print(f"\n{len(d)} games are too few to tell close models apart. Look at the 95% ranges.")
    return d


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Log win odds before each game, then score them")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="update the data and log today's games whose lineups are posted")
    r.add_argument("--watch", type=int, metavar="MINUTES", help="keep looking until every game is logged or started")
    p = sub.add_parser("replay", help="run past days as if live, to check that everything works")
    p.add_argument("first")
    p.add_argument("last")
    s = sub.add_parser("score", help="compare the log with the results")
    s.add_argument("--season", type=int, default=int(mlbstats.today()[:4]))
    for x in (r, p):
        x.add_argument("--sims", type=int, default=SIMS)
    for x in (r, p, s):
        x.add_argument("--log", type=Path, required=x is p, help="default: predictions/<season>.csv")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.log, args.sims, args.watch)
    elif args.cmd == "replay":
        replay(args.first, args.last, args.log, args.sims)
    else:
        score(args.log or LOG_DIR / f"{args.season}.csv")


if __name__ == "__main__":
    main()
