"""
MLB Stats API client: the project's main data source.

For each season it saves these CSVs in data/mlb/<season>/ (then run `db build`):

    park_splits_<season>.csv    team home/road totals and venue        → park factors
    park_sides_<season>.csv     the same for left- and right-handed batters (from Baseball Savant)
    player_stats_<season>.csv   every player's outcome counts, for the full season
                                (as_of = "final") and up to the start of each month
    platoon_<season>.csv        batters' counts vs left- and right-handed pitchers
    pitch_quality_<season>.csv  pitchers' velocity, whiffs, ground balls... (from Baseball Savant)
    form_<season>.csv           expected results, exit velocity... up to the start of each month (Savant)
    fielding_<season>.csv       runs saved and outs played per position (from Baseball Savant)
    running_<season>.csv        base-running runs (from Baseball Savant)
    forty_man_<season>.csv      40-man rosters with who is injured, at the start of each month
    people_<season>.csv         bats / throws / birth date
    games_<season>.csv          every game: score, starting pitchers, starting lineups
    actives_<season>.csv        active rosters at the start of each month
    moves_<season>.csv          who joined or left an active roster, and when
    workloads_<season>.csv      who pitched on each day, and how many pitches
    positions_<season>.csv      who started each game at which position
    weather_<season>.csv        temperature, wind and roof for each game
    team_games_<season>.csv     each team's batting line in each game

The month-by-month snapshots are what make an honest backtest possible: a June game can be
predicted using only what was known on June 1.

Usage (from the repo root):
    python -m sportsim.mlb.scrapers.mlbstats                     # 2026 and the three seasons before
    python -m sportsim.mlb.scrapers.mlbstats --season 2026 --years 9    # everything the backtest needs
    python -m sportsim.mlb.scrapers.mlbstats --refresh           # re-download (e.g. mid-season)
    python -m sportsim.mlb.scrapers.mlbstats --years 1 --refresh --only games moves workloads    # each morning, ~3 minutes

About 75 requests per season, plus 360 for rosters, 185 for daily workloads and 15 for
positions (~8 minutes),
which are only fetched for seasons since 2021. Files that already exist are skipped unless you pass --refresh.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from sportsim.mlb.scrapers.savant import scrape_fielding, scrape_form, scrape_park_sides, scrape_pitch_quality, scrape_running

BASE = "https://statsapi.mlb.com/api/v1"
FEED = "https://statsapi.mlb.com/api/v1.1/game/{}/feed/live"
DELAY_SECONDS = 0.5
REPO_ROOT = Path(__file__).resolve().parents[4]
CSV_ROOT = REPO_ROOT / "data" / "mlb"

# Stats API abbreviation → Baseball-Reference abbreviation, where they differ
TO_BREF = {"AZ": "ARI", "CWS": "CHW", "KC": "KCR", "SD": "SDP", "SF": "SFG", "TB": "TBR", "WSH": "WSN"}

# our column → Stats API key ("pa" is handled separately: pitchers have battersFaced)
STATS = {"r": "runs", "h": "hits", "doubles": "doubles", "triples": "triples", "hr": "homeRuns",
         "bb": "baseOnBalls", "so": "strikeOuts", "hbp": "hitByPitch"}


def today() -> str:
    """The date in baseball's time zone, wherever this runs (cloud machines are usually on UTC)."""
    return pd.Timestamp.now("America/New_York").strftime("%Y-%m-%d")


def get(path: str, **params) -> dict:
    """`path`: under BASE, or a full address."""
    time.sleep(DELAY_SECONDS)
    resp = requests.get(path if path.startswith("https://") else f"{BASE}/{path}", params=params, timeout=90)
    resp.raise_for_status()
    return resp.json()


def parse_teams(payload: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "mlb_id": t["id"],
        "team_id": t["id"],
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
    return pd.DataFrame(rows, columns=["mlb_id", "split", "g", "pa", *STATS])


def fill_teams(splits: pd.DataFrame, teams) -> pd.DataFrame:
    """Zeros for teams that haven't played at home or away yet: normal in the first days of a season."""
    every = pd.MultiIndex.from_product([teams, ["home", "away"]], names=["mlb_id", "split"])
    return splits.set_index(["mlb_id", "split"]).reindex(every, fill_value=0).reset_index()


def combine(teams: pd.DataFrame, hitting: pd.DataFrame, pitching: pd.DataFrame) -> pd.DataFrame:
    """
    Add each team's hitting and its opponents' hitting (= its pitching) together.
    The team's own hitting is also kept as bat_*: home vs road hitters = home-field advantage.
    """
    keys = ["mlb_id", "split"]
    both = hitting.merge(pitching, on=keys, suffixes=("", "_opp"), validate="one_to_one")
    for col in ["pa", *STATS]:
        both[f"bat_{col}"] = both[col]
        both[col] = both[col] + both.pop(f"{col}_opp")
    both = both.drop(columns="g_opp")
    out = teams.merge(both, on="mlb_id", validate="one_to_many")
    if len(out) != 2 * len(teams):
        raise ValueError(f"Expected home and away rows for {len(teams)} teams, got {len(out)} rows")
    return out.drop(columns="mlb_id")


def scrape_parks(season: int) -> pd.DataFrame:
    teams = parse_teams(get("teams", sportId=1, season=season))
    splits = {g: parse_splits(get("teams/stats", stats="statSplits", sitCodes="h,a", group=g,
                                  season=season, sportId=1, gameType="R",
                                  limit=500), g)          # default is only 50 rows
              for g in ("hitting", "pitching")}
    if season >= int(today()[:4]):
        splits = {g: fill_teams(d, teams["mlb_id"]) for g, d in splits.items()}
    return combine(teams, splits["hitting"], splits["pitching"])


# --------------------------------------------------------------------------- #
# Players
# --------------------------------------------------------------------------- #
def snapshot_dates(season: int) -> list:
    """Start of each month from May: by then there are current-season stats worth using."""
    return [f"{season}-{m:02d}-01" for m in range(5, 10)]


def parse_players(payload: dict, group: str) -> pd.DataFrame:
    """One row per player (traded players come back combined, tagged with their last team)."""
    pa_key = "plateAppearances" if group == "hitting" else "battersFaced"
    rows = []
    for block in payload["stats"]:
        if block.get("totalSplits", 0) > len(block["splits"]):
            raise ValueError(f"Stats API cut the list off at {len(block['splits'])} rows - raise `limit`")
        for s in block["splits"]:
            st = s["stat"]
            row = {"mlb_id": s["player"]["id"], "name": s["player"].get("fullName"), "grp": group,
                   "team_id": s.get("team", {}).get("id"), "g": st["gamesPlayed"],
                   "gs": st.get("gamesStarted", 0), "pa": st[pa_key],
                   **{col: st[key] for col, key in STATS.items() if col != "r"}}     # splits have no runs
            if "split" in s:
                row["vs"] = {"vl": "L", "vr": "R"}[s["split"]["code"]]
            rows.append(row)
    return pd.DataFrame(rows)


def scrape_players(season: int) -> pd.DataFrame:
    common = dict(season=season, sportId=1, gameType="R", playerPool="ALL", limit=5000)
    frames = []
    for group in ("hitting", "pitching"):
        frames.append(parse_players(get("stats", stats="season", group=group, **common), group).assign(as_of="final"))
        for day in snapshot_dates(season):
            if pd.Timestamp(day) > pd.Timestamp(today()):
                continue
            before = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            df = parse_players(get("stats", stats="byDateRange", group=group, startDate=f"{season}-02-15",
                                   endDate=before, **common), group)
            if not df.empty:
                frames.append(df.assign(as_of=day))
    return pd.concat(frames, ignore_index=True)


def scrape_platoon(season: int) -> pd.DataFrame:
    return parse_players(get("stats", stats="statSplits", sitCodes="vl,vr", group="hitting", season=season,
                             sportId=1, gameType="R", playerPool="ALL", limit=5000), "hitting").drop(columns="grp")


def scrape_current_form(season: int) -> pd.DataFrame:
    return scrape_form(season, [d for d in snapshot_dates(season) if pd.Timestamp(d) <= pd.Timestamp(today())])


def scrape_people(season: int) -> pd.DataFrame:
    return pd.DataFrame([{"mlb_id": p["id"], "name": p["fullName"], "bats": p.get("batSide", {}).get("code"),
                          "throws": p.get("pitchHand", {}).get("code"), "birth_date": p.get("birthDate"),
                          "position": p.get("primaryPosition", {}).get("abbreviation")}
                         for p in get("sports/1/players", season=season)["people"]])


# --------------------------------------------------------------------------- #
# Games and rosters: who is actually playing
# --------------------------------------------------------------------------- #
def parse_games(payload: dict) -> pd.DataFrame:
    """One row per game. Lineups are MLB ids in batting order, joined with spaces."""
    rows = {}
    for day in payload["dates"]:
        for g in day["games"]:
            if g["status"].get("codedGameState") in ("D", "C"):      # postponed / cancelled
                continue
            row = {"game_pk": g["gamePk"], "date": g["officialDate"], "venue_id": g["venue"]["id"],
                   "final": int(g["status"].get("abstractGameState") == "Final")}
            for side in ("home", "away"):
                t = g["teams"][side]
                row[f"{side}_id"] = t["team"]["id"]
                row[f"{side}_score"] = t.get("score")
                row[f"{side}_sp"] = t.get("probablePitcher", {}).get("id")
                row[f"{side}_lineup"] = " ".join(str(p["id"]) for p in g.get("lineups", {}).get(f"{side}Players", []))
            rows[g["gamePk"]] = row                                  # resumed games: keep the last entry
    return pd.DataFrame(rows.values())


def scrape_games(season: int) -> pd.DataFrame:
    frames = [parse_games(get("schedule", sportId=1, gameType="R", hydrate="lineups,probablePitcher",
                              startDate=f"{season}-{a}", endDate=f"{season}-{b}"))
              for a, b in (("03-01", "04-30"), ("05-01", "05-31"), ("06-01", "06-30"), ("07-01", "07-31"),
                           ("08-01", "08-31"), ("09-01", "10-15"))]
    return pd.concat([f for f in frames if not f.empty], ignore_index=True).drop_duplicates("game_pk", keep="last")


FEED_FIELDS = ("metaData,timeStamp,gameData,game,pk,gameNumber,doubleHeader,datetime,dateTime,officialDate,startTimeTBD,status,codedGameState,"
               "teams,home,away,id,venue,weather,temp,wind,probablePitchers,liveData,boxscore,battingOrder")


def parse_pregame(payload: dict) -> dict:
    """One game as it stands before first pitch: like a row of parse_games, plus start time, state and weather."""
    d, box = payload["gameData"], payload["liveData"]["boxscore"]["teams"]
    when, w = d["datetime"], d.get("weather") or {}
    row = {"game_pk": d["game"]["pk"], "date": when["officialDate"], "start": when["dateTime"], "seen": payload["metaData"]["timeStamp"],
           "state": d["status"]["codedGameState"], "loose_start": bool(d["status"].get("startTimeTBD") or d["game"].get("gameNumber", 1) > 1),
           "venue_id": d["venue"]["id"], **(parse_reading(w) if w.get("temp") else {"temp": None, "wind": None, "wind_to": None})}
    for side in ("home", "away"):
        row[f"{side}_id"] = d["teams"][side]["id"]
        row[f"{side}_sp"] = d.get("probablePitchers", {}).get(side, {}).get("id")
        row[f"{side}_lineup"] = " ".join(map(str, box[side].get("battingOrder", [])))
    return row


def pregame(game_pk: int, at: str = None) -> dict:
    """`at` (YYYYMMDD_HHMMSS, UTC): as MLB's feed stood then. Check `seen`: if nothing was kept from that time, a later version comes back."""
    return parse_pregame(get(FEED.format(game_pk), fields=FEED_FIELDS, **({"timecode": at} if at else {})))


def scheduled(date: str) -> list:
    """Ids of the day's regular-season games."""
    days = get("schedule", sportId=1, gameType="R", date=date, fields="dates,games,gamePk")["dates"]
    return list(dict.fromkeys(g["gamePk"] for d in days for g in d["games"]))


def scrape_actives(season: int) -> pd.DataFrame:
    ids = parse_teams(get("teams", sportId=1, season=season))["team_id"]
    rows = []
    for day in [min(f"{season}-04-01", today()), *snapshot_dates(season)]:       # before April 1, today's rosters
        if pd.Timestamp(day) > pd.Timestamp(today()):
            continue
        for team in ids:
            roster = get(f"teams/{team}/roster", rosterType="active", date=day).get("roster", [])
            rows += [{"as_of": day, "team_id": team, "mlb_id": p["person"]["id"],
                      "pos": p["position"]["abbreviation"]} for p in roster]
    return pd.DataFrame(rows)


def parse_moves(payload: dict, teams: set) -> pd.DataFrame:
    """
    Transactions that change an MLB active roster. action: "in" (called up, off the injured list, signed, claimed),
    "out" (sent down, injured, cut) or "trade" (new team, same status). team_id: the team joined or left.
    """
    rows = []
    for t in payload["transactions"]:
        kind, text = t["typeCode"], t.get("description", "")
        old, new = t.get("fromTeam", {}).get("id"), t.get("toTeam", {}).get("id")
        action = None
        if kind == "SC":                                       # status change: the team is always `new`
            action = "out" if " placed " in text else "in" if " activated " in text or " reinstated " in text else None
        elif kind in ("CU", "SE", "CLW") or (kind == "SFA" and "minor league" not in text):
            action = "in" if new in teams else "out"
        elif kind in ("OPT", "OUT", "RTN", "DES", "REL"):
            action = "out"
        elif kind == "TR":
            action = "trade" if new in teams else "out"
        team = new if action in ("in", "trade") or kind in ("SC", "DES", "REL") else old
        if action and team in teams and t.get("person", {}).get("id"):
            rows.append({"date": t["date"], "mlb_id": t["person"]["id"], "action": action, "team_id": team})
    return pd.DataFrame(rows, columns=["date", "mlb_id", "action", "team_id"])


def scrape_moves(season: int) -> pd.DataFrame:
    teams = set(parse_teams(get("teams", sportId=1, season=season))["team_id"])
    months = [(f"{season}-{m:02d}-01", (pd.Timestamp(season, m, 1) + pd.offsets.MonthEnd()).strftime("%Y-%m-%d")) for m in range(3, 11)]
    found = [parse_moves(get("transactions", sportId=1, startDate=a, endDate=b), teams) for a, b in months if pd.Timestamp(a) <= pd.Timestamp(today())]
    return pd.concat([parse_moves({"transactions": []}, teams), *found], ignore_index=True).drop_duplicates()


def parse_forty_man(payload: dict, day: str, team: int) -> pd.DataFrame:
    """40-man roster with each player's status: A active, D7-D60 injured list, RM in the minors, others on leave."""
    return pd.DataFrame([{"as_of": day, "team_id": team, "mlb_id": p["person"]["id"], "pos": p["position"]["abbreviation"],
                          "status": p["status"]["code"]} for p in payload.get("roster", [])])


def scrape_forty_man(season: int, days=None) -> pd.DataFrame:
    teams = parse_teams(get("teams", sportId=1, season=season))["team_id"]
    days = days or [d for d in [min(f"{season}-04-01", today()), *snapshot_dates(season)] if pd.Timestamp(d) <= pd.Timestamp(today())]
    return pd.concat([parse_forty_man(get(f"teams/{t}/roster", rosterType="40Man", date=d), d, t) for d in days for t in teams],
                     ignore_index=True)


def parse_workloads(payload: dict, day: str) -> pd.DataFrame:
    """One row per pitcher who pitched that day (doubleheaders combined)."""
    rows = []
    for block in payload["stats"]:
        if block.get("totalSplits", 0) > len(block["splits"]):
            raise ValueError(f"Stats API cut the list off at {len(block['splits'])} rows - raise `limit`")
        rows += [{"date": day, "team_id": s["team"]["id"], "mlb_id": s["player"]["id"], "gs": s["stat"]["gamesStarted"],
                  "pitches": s["stat"]["numberOfPitches"], "bf": s["stat"]["battersFaced"]} for s in block["splits"]]
    return pd.DataFrame(rows)


def scrape_workloads(season: int) -> pd.DataFrame:
    schedule = get("schedule", sportId=1, gameType="R", startDate=f"{season}-03-01", endDate=f"{season}-10-15",
                   fields="dates,date")
    now = today()
    days = [parse_workloads(get("stats", stats="byDateRange", group="pitching", startDate=d["date"], endDate=d["date"],
                                season=season, sportId=1, gameType="R", playerPool="ALL", limit=5000), d["date"])
            for d in schedule["dates"] if d["date"] < now]
    return pd.concat([pd.DataFrame(columns=["date", "team_id", "mlb_id", "gs", "pitches", "bf"]), *[d for d in days if not d.empty]], ignore_index=True)


POSITION_BATCH = 50


def parse_positions(payload: dict) -> pd.DataFrame:
    """One row per game started in the field (or as DH), from a batch of players' fielding logs."""
    return pd.DataFrame([{"game_pk": s["game"]["gamePk"], "mlb_id": p["id"], "pos": s["position"]["abbreviation"]}
                         for p in payload["people"] for block in p.get("stats", []) for s in block["splits"]
                         if s["stat"].get("gamesStarted")], columns=["game_pk", "mlb_id", "pos"])


def scrape_positions(season: int) -> pd.DataFrame:
    ids = [p["id"] for p in get("sports/1/players", season=season)["people"]
           if p.get("primaryPosition", {}).get("abbreviation") != "P"]
    frames = [parse_positions(get("people", personIds=",".join(map(str, ids[i:i + POSITION_BATCH])),
                                  hydrate=f"stats(group=[fielding],type=[gameLog],season={season},gameType=R)",
                                  fields="people,id,stats,splits,stat,gamesStarted,position,abbreviation,game,gamePk"))
              for i in range(0, len(ids), POSITION_BATCH)]
    return pd.concat(frames, ignore_index=True).drop_duplicates(["game_pk", "mlb_id"])


def parse_reading(w: dict) -> dict:
    speed, _, direction = w.get("wind", "0 mph, None").partition(" mph, ")
    return {"temp": int(w["temp"]), "wind": int(speed) if speed.isdigit() else 0, "wind_to": direction or "None"}


def parse_weather(payload: dict) -> pd.DataFrame:
    """Wind comes as '7 mph, Out To CF'. Games without a reading are left out."""
    rows = {}
    for day in payload["dates"]:
        for g in day["games"]:
            w = g.get("weather") or {}
            if g["status"].get("codedGameState") in ("D", "C") or not w.get("temp"):
                continue
            rows[g["gamePk"]] = {"game_pk": g["gamePk"], "venue_id": g["venue"]["id"], **parse_reading(w), "sky": w.get("condition")}
    return pd.DataFrame(rows.values())


def scrape_weather(season: int) -> pd.DataFrame:
    return parse_weather(get("schedule", sportId=1, gameType="R", hydrate="weather", startDate=f"{season}-03-01", endDate=f"{season}-10-15",
                             fields="dates,games,gamePk,status,codedGameState,venue,id,weather,condition,temp,wind"))


def parse_team_games(payload: dict, team_id: int) -> pd.DataFrame:
    return pd.DataFrame([{"game_pk": s["game"]["gamePk"], "team_id": team_id, "home": int(s["isHome"]),
                          "pa": s["stat"]["plateAppearances"], **{col: s["stat"][key] for col, key in STATS.items()}}
                         for block in payload["stats"] for s in block["splits"]])


def scrape_team_games(season: int) -> pd.DataFrame:
    teams = parse_teams(get("teams", sportId=1, season=season))["team_id"]
    return pd.concat([parse_team_games(get(f"teams/{t}/stats", stats="gameLog", group="hitting", season=season, gameType="R"), t)
                      for t in teams], ignore_index=True)


SCRAPES = {"park_splits": scrape_parks, "park_sides": scrape_park_sides, "player_stats": scrape_players, "platoon": scrape_platoon,
           "pitch_quality": scrape_pitch_quality, "form": scrape_current_form, "fielding": scrape_fielding, "running": scrape_running,
           "people": scrape_people, "games": scrape_games, "actives": scrape_actives, "moves": scrape_moves, "forty_man": scrape_forty_man, "workloads": scrape_workloads,
           "positions": scrape_positions, "weather": scrape_weather, "team_games": scrape_team_games}
ROSTER_FILES = ("actives", "moves", "forty_man", "workloads", "positions")     # many requests, so only for the seasons we score
ROSTERS_FROM = 2021


def scrape_season(season: int, csv_root: Path = None, refresh: bool = False, rosters: bool = True, only=None) -> list:
    folder = Path(csv_root or CSV_ROOT) / str(season)
    folder.mkdir(parents=True, exist_ok=True)
    done = []
    for name, scrape in SCRAPES.items():
        path = folder / f"{name}_{season}.csv"
        if (only and name not in only) or (path.exists() and not refresh) or (name in ROSTER_FILES and not rosters):
            continue
        scrape(season).to_csv(path, index=False)
        done.append(name)
    return done


def main():
    ap = argparse.ArgumentParser(description="Download MLB data from the MLB Stats API")
    ap.add_argument("--season", type=int, default=2026, help="latest season to fetch")
    ap.add_argument("--years", type=int, default=4, help="how many seasons, counting back")
    ap.add_argument("--refresh", action="store_true", help="re-download files that already exist")
    ap.add_argument("--only", nargs="+", choices=list(SCRAPES), metavar="FILE", help=f"just these: {' '.join(SCRAPES)}")
    args = ap.parse_args()
    for season in range(args.season - args.years + 1, args.season + 1):
        print(f"{season}: {', '.join(scrape_season(season, refresh=args.refresh, only=args.only, rosters=season >= min(ROSTERS_FROM, args.season - 3))) or 'already downloaded'}", flush=True)


if __name__ == "__main__":
    main()
