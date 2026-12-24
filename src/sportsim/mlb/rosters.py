"""
Active rosters for any day, from the monthly rosters plus every move in between.

    actives (start of each month) + moves (injured list, call-ups, trades, ...)  ──►  who can pitch today

A move counts from the day it is dated. That isn't peeking: on 2021-2024 fewer than 1 in 100
pitchers sent down or put on the injured list pitched that same day, while 24-41% had the
day before. Teams make moves before a game, and those made after it carry the next day's date.

Check on 2021-2024: rolled forward to the next month, 99.6% of pitchers are where the real
roster has them (75% without the moves), and 99% of relief appearances were made by someone
on the list (83% without).
"""

from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from sportsim.mlb import db

ORDER = {"trade": 0, "out": 1, "in": 2}      # within a day


class Rosters:
    """`daily=False` ignores the moves and keeps each month's first roster."""

    def __init__(self, season: int, db_path: Path = None, daily: bool = True):
        a = db.query("SELECT as_of, team_id, mlb_id, pos FROM actives WHERE season = ?", (season,), db_path=db_path)
        self.listed = {day: {i: t for i, t, p in zip(d["mlb_id"], d["team_id"], d["pos"]) if p in ("P", "TWP")}
                       for day, d in a.groupby("as_of")}
        self.days = sorted(self.listed)
        self.moves = []
        if daily and self.days and db.has_table("moves", db_path):
            # Call-ups need a position, which only `people` has
            m = db.query("""SELECT m.date, m.mlb_id, m.action, m.team_id FROM moves m JOIN people p USING (season, mlb_id)
                            WHERE m.season = ? AND p.position IN ('P', 'TWP')""", (season,), db_path=db_path)
            self.moves = sorted(m.itertuples(index=False, name=None), key=lambda r: (r[0], ORDER[r[2]]))
        self.move_days = [r[0] for r in self.moves]

    @lru_cache(maxsize=512)
    def _all(self, date: str) -> dict:
        """{team_id: pitchers} on `date`."""
        start = max([d for d in self.days if d <= date], default=self.days[0])
        where = dict(self.listed[start])
        for _, i, action, team in self.moves[bisect_right(self.move_days, start):bisect_right(self.move_days, date)]:
            if action == "out":
                where.pop(i, None)
            elif action == "in" or i in where:                 # a traded player keeps his status
                where[i] = team
        out = {}
        for i, team in where.items():
            out.setdefault(team, []).append(i)
        return {t: tuple(sorted(arms)) for t, arms in out.items()}

    def pitchers(self, team_id: int, date: str) -> tuple:
        return self._all(date).get(team_id, ()) if self.days else ()
