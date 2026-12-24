"""
The game engine: plays many games at once, one plate appearance at a time.

Each plate appearance:
 1. Roll the outcome from the batter-vs-pitcher chances (see setup.py).
 2. Roll what happens on the bases from transitions.csv: how often each outcome led to each
    new situation in 900 real 2024 games (67,671 plate appearances). Double plays, steals,
    errors, wild pitches and sacrifice flies are all in there, so they need no extra rules.

Rules covered: 9 innings, no bottom of the 9th if the home team leads, walk-offs, and a
runner on second in extra innings. Pitching: the starter goes until his batter limit, then
the bullpen; its best arms pitch late in close games.

Not modelled: pinch hitters, pitcher fatigue, individual speed or fielding.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from sportsim.mlb.ratings import OUTCOMES

SLOTS = 4096                         # resolution of the transition lookup
STARTER, PEN_BEST, PEN_REST = 0, 1, 2
STARTER_BF_SD = 4.6                  # spread in batters faced by starters, same 900 games
MAX_PA = 400                         # safety stop


@lru_cache(maxsize=1)
def transitions() -> np.ndarray:
    """Lookup [outcome, bases, outs, slot] → (bases after, outs after, runs). Bases: 1 + 2 + 4 for 1st, 2nd, 3rd."""
    t = pd.read_csv(Path(__file__).with_name("transitions.csv"))
    # Runners move the same way on a walk and a hit batter, so pool them
    t["kind"] = t["outcome"].replace("hbp", "bb")
    t = t.groupby(["kind", "bases", "outs", "bases_after", "outs_after", "runs"], as_index=False)["n"].sum()
    table = np.zeros((len(OUTCOMES), 8, 3, SLOTS, 3), dtype=np.int8)
    for i, outcome in enumerate(OUTCOMES):
        for bases in range(8):
            for outs in range(3):
                c = t[(t["kind"] == ("bb" if outcome == "hbp" else outcome)) & (t["bases"] == bases) & (t["outs"] == outs)]
                if outcome in ("3b", "hr") and c["n"].sum() < 10:      # rare, but no mystery: everyone scores
                    table[i, bases, outs] = (4, outs, bases.bit_count()) if outcome == "3b" else (0, outs, bases.bit_count() + 1)
                    continue
                edges = np.round(np.cumsum(c["n"]) / c["n"].sum() * SLOTS).astype(int)
                table[i, bases, outs] = np.repeat(c[["bases_after", "outs_after", "runs"]].to_numpy(),
                                                  np.diff(edges, prepend=0), axis=0)
    return table


def simulate(chances: np.ndarray, starter_bf: np.ndarray, sims: int = 1000, seed: int = 0) -> np.ndarray:
    """
    chances:    [game, batting side, pitcher role, lineup spot, outcome]; side 0 = away, 1 = home.
                Roles: STARTER, PEN_BEST, PEN_REST of the OTHER team.
    starter_bf: [game, side] expected batters faced by the starter that side is batting against.
    Returns final scores [game, sim, (away, home)].
    """
    rng = np.random.default_rng(seed)
    table = transitions()
    games = len(chances)
    n = games * sims
    cum = np.cumsum(chances, axis=-1)[..., :-1].astype(np.float32)

    game = np.repeat(np.arange(games), sims)
    limit = np.maximum(3, rng.normal(starter_bf[game], STARTER_BF_SD)).astype(np.float32)
    score = np.zeros((n, 2), dtype=np.int16)
    spot = np.zeros((n, 2), dtype=np.int8)
    faced = np.zeros((n, 2), dtype=np.int16)
    inning = np.ones(n, dtype=np.int16)
    side = np.zeros(n, dtype=np.int8)
    bases = np.zeros(n, dtype=np.int8)
    outs = np.zeros(n, dtype=np.int8)
    live = np.arange(n)

    for _ in range(MAX_PA):
        if not len(live):
            break
        s, g = side[live], game[live]
        lead = score[live, 1 - s] - score[live, s]                 # from the pitching team's view
        close = (inning[live] >= 7) & (lead >= -1) & (lead <= 3)
        role = np.where(faced[live, s] < limit[live, s], STARTER, np.where(close, PEN_BEST, PEN_REST))
        u = rng.random((2, len(live)), dtype=np.float32)
        outcome = (u[0][:, None] > cum[g, s, role, spot[live, s]]).sum(axis=1)
        after = table[outcome, bases[live], outs[live], (u[1] * SLOTS).astype(np.int32) % SLOTS]

        score[live, s] += after[:, 2]
        faced[live, s] += 1
        spot[live, s] = (spot[live, s] + 1) % 9
        bases[live], outs[live] = after[:, 0], after[:, 1]

        home_leads = score[live, 1] > score[live, 0]
        walk_off = (s == 1) & (inning[live] >= 9) & home_leads
        end = outs[live] >= 3
        # After the top of the 9th or later the home team may already have won;
        # after the bottom, any difference ends it.
        over = walk_off | (end & (inning[live] >= 9)
                           & np.where(s == 0, home_leads, score[live, 1] != score[live, 0]))
        flip = live[end & ~over]
        inning[flip] += side[flip]
        side[flip] = 1 - side[flip]
        outs[flip] = 0
        bases[flip] = np.where(inning[flip] >= 10, 2, 0)           # 2 = runner on second
        live = live[~over]
    return score.reshape(games, sims, 2)
