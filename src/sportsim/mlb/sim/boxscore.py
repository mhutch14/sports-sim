"""
Box scores: what each batter and pitcher did in simulated games.

    box = BoxScore()                                            # or BoxScore(keep=1): only the first sim, for speed
    scores = engine.simulate(**inputs, sims=1000, box=box)      # same scores as without the box
    print(box.text(0, 7, ("NYY", "BOS"), lineups, starters))    # game 0, sim 7 (counting from 0)

engine.py hands over every plate appearance; this file works out who was on base. The engine
rolls only which bases are full afterwards, so `move` picks the most natural way to get there:
runners never pass each other, the batter is the first to be out on an out or strikeout, and
the lead runner is the one thrown out on a hit or walk. No extra random numbers are drawn.

What a box score can't know, because the engine doesn't:
 - Which reliever pitched: the engine plays against the bullpen as a whole, so it gets one line.
 - Errors, steals, wild pitches and sacrifices: they are inside the measured base-running. So
   there are no earned runs, at-bats include sacrifices, and RBI are close but not exact.
"""

from functools import lru_cache
from itertools import product

import numpy as np

from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.sim.engine import transitions

SO, BB, HBP, SINGLE, DOUBLE, TRIPLE, HR, OUT = (OUTCOMES.index(o) for o in ("so", "bb", "hbp", "1b", "2b", "3b", "hr", "out"))
NATURAL = {SO: 0, OUT: 0, BB: 1, HBP: 1, SINGLE: 1, DOUBLE: 2, TRIPLE: 3, HR: 4}    # where the batter should end up
GONE, SCORED = 0, 4                  # where a runner can end up, besides bases 1-3
STARTER, BULLPEN = 0, 1
R, RBI = len(OUTCOMES), len(OUTCOMES) + 1        # batting columns after the outcome counts
OUTS, RUNS = len(OUTCOMES), len(OUTCOMES) + 1    # pitching columns after the outcome counts
GHOST = 2                            # bases when an extra inning starts with a runner on second


def move(outcome: int, bases: int, outs: int, bases_after: int, outs_after: int, runs: int):
    """Where the batter and the runners from 1st, 2nd and 3rd end up: 1-3, SCORED, or GONE (out, or left on base)."""
    start = [0] + [b for b in (1, 2, 3) if bases >> (b - 1) & 1]
    made = outs_after - outs
    best, least = None, None
    for ends in product(range(5), repeat=len(start)):
        on = [e for e in ends if 0 < e < 4]
        safe = [e for e in ends if e]
        if ends.count(SCORED) != runs or sum(1 << (e - 1) for e in on) != bases_after or len(set(on)) != len(on):
            continue
        if safe != sorted(safe) or any(0 < e < s for s, e in zip(start, ends)):
            continue                                                   # passed a runner, or ran backwards
        if ends.count(GONE) != made and outs_after < 3 or ends.count(GONE) < made:
            continue
        batter, runners = ends[0], ends[1:]
        natural = NATURAL[outcome]
        cost = 0 if batter == natural else 20 + abs(batter - natural) if batter else 40
        if outs_after < 3:                                             # else nobody's base matters any more
            lead_out = outcome not in (SO, OUT)                        # else the trailing runner: double play, caught stealing
            cost += sum((3 - s if lead_out else s) for s, e in zip(start[1:], runners) if e == GONE)
        cost += sum(e - s for s, e in zip(start[1:], runners) if e) / 10
        if least is None or cost < least:
            best, least = ends, cost
    if best is None:
        raise ValueError(f"no way from bases {bases}, {outs} out to {bases_after}, {outs_after} out, {runs} runs")
    where = [GONE] * 4
    for s, e in zip(start, best):
        where[s] = e
    return where


def batted_in(outcome: int, bases: int, outs: int, outs_after: int, runs: int) -> int:
    if outcome in (SINGLE, DOUBLE, TRIPLE, HR):
        return runs
    if outcome in (BB, HBP):
        return int(bases == 7 and runs > 0)
    # A fly or grounder that costs one out. Not a double play, an error (no out), or the third out.
    return runs if outcome == OUT and outs_after - outs == 1 and outs < 2 else 0


@lru_cache(maxsize=1)
def moves() -> np.ndarray:
    """`move` and `batted_in` for everything in the engine's table: [outcome, bases, outs, bases after, outs after, runs]."""
    table = transitions()
    out = np.full((len(OUTCOMES), 8, 3, 8, 4, 5, 5), -1, dtype=np.int8)
    for o, b, k in np.ndindex(table.shape[:3]):
        for after in np.unique(table[o, b, k], axis=0).tolist():
            out[o, b, k, *after] = [*move(o, b, k, *after), batted_in(o, b, k, *after[1:])]
    return out


class BoxScore:
    """
    Pass one to engine.simulate as `box`. Afterwards it holds, with side 0 = away, 1 = home:

    batting:  [game, sim, side, lineup spot, stat]   the eight OUTCOMES, then R, RBI
    pitching: [game, sim, side, starter or bullpen, stat]   the eight OUTCOMES, then OUTS, RUNS.
              Side is the pitchers' own team. A run counts against whoever put the runner on base.
    line:     [game, sim, side, inning]   runs per inning
    batted:   [game, sim, side, inning]   whether that side came to bat at all
    """
    def __init__(self, keep: int = None):
        self.keep = keep                                               # record only this many sims of each game; None = all

    def start(self, games: int, sims: int):
        kept = sims if self.keep is None else min(self.keep, sims)
        self.shape = (games, kept)
        n = games * kept
        # The engine numbers its games [game, sim] in one long row. Ours has gaps taken out; -1 = not kept
        self.number = np.where(np.arange(sims) < kept, np.arange(games)[:, None] * kept + np.arange(sims), -1).ravel()
        self.batting = np.zeros((n, 2, 9, len(OUTCOMES) + 2), dtype=np.uint8)
        self.pitching = np.zeros((n, 2, 2, len(OUTCOMES) + 2), dtype=np.uint8)
        self.line = np.zeros((n, 2, 9), dtype=np.uint8)
        self.batted = np.zeros((n, 2, 9), dtype=bool)
        self.runner = np.full((n, 4), -1, dtype=np.int8)               # lineup spot on each base; column 0 is the batter
        self.charged = np.zeros((n, 4), dtype=np.int8)                 # the pitcher who put him there

    def add(self, live, side, spot, bullpen, inning, outcome, bases, outs, after):
        """One plate appearance in each game of `live`. `after`: bases, outs and runs."""
        live = self.number[live]
        if self.keep is not None:
            k = np.flatnonzero(live >= 0)
            if not len(k):
                return
            live, side, spot, bullpen, inning, outcome, bases, outs, after = (
                x[k] for x in (live, side, spot, bullpen, inning, outcome, bases, outs, after))
        pitcher = bullpen.astype(np.int8)
        runner, charged = self.runner[live], self.charged[live]
        ghost = (bases == GHOST) & (runner[:, 2] < 0)                  # the last man to bat, put there by no one
        runner[ghost, 2] = (spot[ghost] - 1) % 9
        charged[ghost, 2] = pitcher[ghost]
        runner[:, 0], charged[:, 0] = spot, pitcher

        m = moves()[outcome, bases, outs, after[:, 0], after[:, 1], after[:, 2]]
        self.batting[live, side, spot, outcome] += 1
        self.batting[live, side, spot, RBI] += m[:, 4].view(np.uint8)
        self.pitching[live, 1 - side, pitcher, outcome] += 1
        self.pitching[live, 1 - side, pitcher, OUTS] += (after[:, 1] - outs).astype(np.uint8)
        new_runner, new_charged = np.full_like(runner, -1), np.zeros_like(charged)
        for b in range(4):
            to = m[:, b]
            i = np.flatnonzero(to == SCORED)
            self.batting[live[i], side[i], runner[i, b], R] += 1
            self.pitching[live[i], 1 - side[i], charged[i, b], RUNS] += 1
            i = np.flatnonzero((to > GONE) & (to < SCORED))
            new_runner[i, to[i]], new_charged[i, to[i]] = runner[i, b], charged[i, b]
        self.runner[live], self.charged[live] = new_runner, new_charged

        extra = int(inning.max()) - self.line.shape[2]
        if extra > 0:
            self.line, self.batted = (np.pad(x, ((0, 0), (0, 0), (0, extra))) for x in (self.line, self.batted))
        self.line[live, side, inning - 1] += after[:, 2].view(np.uint8)
        self.batted[live, side, inning - 1] = True

    def finish(self):
        for name in ("batting", "pitching", "line", "batted"):
            x = getattr(self, name)
            setattr(self, name, x.reshape(*self.shape, *x.shape[1:]))
        del self.runner, self.charged, self.number

    # ---- printing ------------------------------------------------------------ #
    def text(self, game: int, sim: int, teams, lineups, starters) -> str:
        """teams: (away, home). lineups: nine names for each side. starters: a name for each side."""
        line, batted = self.line[game, sim], self.batted[game, sim]
        innings = int(batted[0].sum())
        rows = ["".join([f"{'':6}", *(f"{i + 1:>3}" for i in range(innings)), f"{'R':>5}{'H':>4}"])]
        for s in (0, 1):
            runs = [str(line[s, i]) if batted[s, i] else "x" for i in range(innings)]
            hits = self.batting[game, sim, s][:, SINGLE:HR + 1].sum()
            rows.append("".join([f"{teams[s]:6}", *(f"{r:>3}" for r in runs), f"{line[s].sum():>5}{hits:>4}"]))
        for s in (0, 1):
            rows += ["", _table(f"{teams[s]} batting", ("AB", "R", "H", "2B", "3B", "HR", "RBI", "BB", "SO"),
                                lineups[s], _batting(self.batting[game, sim, s].astype(int)))]
        for s in (0, 1):
            p = self.pitching[game, sim, s].astype(int)
            used = [i for i in (STARTER, BULLPEN) if p[i].any()]
            rows += ["", _table(f"{teams[s]} pitching", ("IP", "H", "R", "BB", "SO", "HR", "BF"),
                                [(starters[s], "Bullpen")[i] for i in used], _pitching(p[used]))]
        return "\n".join(rows)


def _batting(b: np.ndarray) -> np.ndarray:
    pa, hits = b[:, :len(OUTCOMES)].sum(axis=1), b[:, SINGLE:HR + 1].sum(axis=1)
    return np.stack([pa - b[:, BB] - b[:, HBP], b[:, R], hits, b[:, DOUBLE], b[:, TRIPLE], b[:, HR], b[:, RBI], b[:, BB], b[:, SO]], axis=1)


def _pitching(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, OUTS], p[:, SINGLE:HR + 1].sum(axis=1), p[:, RUNS], p[:, BB], p[:, SO], p[:, HR],
                     p[:, :len(OUTCOMES)].sum(axis=1)], axis=1)


def _table(title: str, columns, names, values: np.ndarray) -> str:
    def show(row):
        return "".join(f"{f'{v // 3}.{v % 3}' if c == 'IP' else v:>5}" for c, v in zip(columns, row))
    return "\n".join([f"{title:24}" + "".join(f"{c:>5}" for c in columns),
                      *(f"{n[:23]:24}{show(v)}" for n, v in zip(names, values)), f"{'Total':24}{show(values.sum(axis=0))}"])
