"""Offline tests for box scores: they must add up to the score and never change it."""

import numpy as np
import pytest

from sportsim.mlb.ratings import OUTCOMES
from sportsim.mlb.sim import engine
from sportsim.mlb.sim.boxscore import (BB, HR, OUT, OUTS, R, RBI, RUNS, SCORED, SINGLE, SO, BoxScore, move, moves)

LEAGUE = np.array([.22, .085, .011, .14, .043, .004, .030, .467])
CHANCES = np.tile(LEAGUE, (2, 2, 3, 9, 1))
INPUTS = {"chances": CHANCES, "starter_bf": np.full((2, 2), 22.0), "running": np.array([[.3, -.2], [0, .1]]), "innings": np.array([9, 7])}


@pytest.fixture(scope="module")
def played():
    box = BoxScore()
    return engine.simulate(**INPUTS, sims=3000, seed=5, box=box), box


def test_recording_changes_no_score(played):
    assert (played[0] == engine.simulate(**INPUTS, sims=3000, seed=5)).all()


def test_players_add_up_to_the_score(played):
    score, box = played
    assert (box.batting[..., R].sum(axis=-1) == score).all()
    assert (box.pitching[..., RUNS].sum(axis=-1)[..., ::-1] == score).all()       # the other team's pitchers gave them up
    assert (box.line.sum(axis=-1) == score).all()
    assert (box.batting[..., RBI].sum(axis=-1) <= score).all()
    n = len(OUTCOMES)
    assert (box.batting[..., :n].sum(axis=3) == box.pitching[..., :n].sum(axis=3)[:, :, ::-1]).all()


def test_batting_order_and_outs(played):
    score, box = played
    pa = box.batting[..., :len(OUTCOMES)].sum(axis=-1).astype(int)
    assert (np.diff(pa, axis=-1) <= 0).all() and (pa[..., 0] - pa[..., 8] <= 1).all()
    outs, innings = box.pitching[..., OUTS].sum(axis=-1), box.batted.sum(axis=-1)
    assert (outs[..., 1] == 3 * innings[..., 0]).all()                             # the away team always bats to the end
    home_won = score[..., 1] > score[..., 0]
    assert (outs[..., 0] == 3 * innings[..., 1])[~home_won].all()
    assert innings[0].max() > 9 and innings[1, :, 0].min() == 7                    # extra innings and 7-inning games are in here


def test_every_measured_play_moves_real_runners():
    table, m = engine.transitions(), moves()
    for o, b, k in np.ndindex(table.shape[:3]):
        for b2, k2, runs in np.unique(table[o, b, k], axis=0):
            where = m[o, b, k, b2, k2, runs, :4]
            assert (where >= 0).all()
            assert (where == SCORED).sum() == runs
            assert sorted(w for w in where if 0 < w < SCORED) == [i + 1 for i in range(3) if b2 >> i & 1]


@pytest.mark.parametrize("play, where", [
    ((OUT, 1, 0, 1, 1, 0), [0, 1, 0, 0]),          # fly out, the runner stays
    ((OUT, 3, 0, 4, 2, 0), [0, 0, 3, 0]),          # double play, the lead runner reaches third
    ((SINGLE, 2, 0, 1, 0, 1), [1, 0, 4, 0]),       # single scores the man on second
    ((SINGLE, 3, 0, 3, 1, 0), [1, 2, 0, 0]),       # lead runner thrown out at the plate
    ((BB, 7, 2, 7, 2, 1), [1, 2, 3, 4]),           # bases-loaded walk
    ((HR, 5, 1, 0, 1, 3), [4, 4, 0, 4]),
    ((SO, 1, 0, 0, 2, 0), [0, 0, 0, 0]),           # strikeout, caught stealing
])
def test_runners_move_sensibly(play, where):
    assert move(*play) == where


def play(box, *plays):
    """Feed one game's plays by hand: (spot, bullpen, inning, outcome, bases, outs, after)."""
    box.start(1, 1)
    for spot, pen, inning, outcome, bases, outs, after in plays:
        box.add(*(np.array([x]) for x in (0, 0, spot, pen, inning, outcome, bases, outs)), np.array([after], dtype=np.int8))
    box.finish()
    return box.batting[0, 0, 0], box.pitching[0, 0, 1]


def test_run_is_charged_to_the_pitcher_who_let_him_on():
    """The starter walks a man, the bullpen gives up the homer: one run each, two batted in."""
    bat, pit = play(BoxScore(), (3, False, 6, BB, 0, 0, (1, 0, 0)), (4, True, 6, HR, 1, 0, (0, 0, 2)))
    assert bat[[3, 4], R].tolist() == [1, 1] and bat[4, RBI] == 2
    assert pit[:, RUNS].tolist() == [1, 1]


def test_extra_inning_runner_is_the_last_man_to_bat():
    bat, pit = play(BoxScore(), (0, True, 10, SINGLE, 2, 0, (1, 0, 1)))
    assert bat[8, R] == 1 and bat[0, RBI] == 1 and pit[1, RUNS] == 1


def test_keeping_a_few_sims_gives_the_same_boxes(played):
    score, box = played
    few = BoxScore(keep=4)
    assert (engine.simulate(**INPUTS, sims=3000, seed=5, box=few) == score).all()
    innings = few.line.shape[-1]
    assert (few.batting == box.batting[:, :4]).all() and (few.pitching == box.pitching[:, :4]).all()
    assert (few.line == box.line[:, :4, :, :innings]).all()


def test_text_shows_the_score_and_an_unplayed_ninth(played):
    score, box = played
    sim = int(np.flatnonzero(~box.batted[0, :, 1, 8])[0])                          # home team led after the top of the 9th
    text = box.text(0, sim, ("NYY", "BOS"), [[f"{t}{i}" for i in range(9)] for t in "ab"], ("Ace", "Other"))
    lines = text.splitlines()
    assert lines[1].split()[0] == "NYY" and int(lines[1].split()[-2]) == score[0, sim, 0]
    assert lines[2].split()[9] == "x" and int(lines[2].split()[-2]) == score[0, sim, 1]
    assert "Ace" in text and "NYY batting" in text and "BOS pitching" in text
