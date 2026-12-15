"""Checks for all twelve techniques. Run with:  python -m pytest"""
import os
import random
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ["SDL_VIDEODRIVER"] = "dummy"        # test the window without opening one

import main
from maze_runner import experiments
from maze_runner.algorithms import uncertainty as night
from maze_runner.algorithms.adversarial import Chase, alpha_beta, alpha_beta_chase, minimax, minimax_chase
from maze_runner.algorithms.maze import DIFFICULTY, DIRECTIONS, Maze, check_rules, csp, distances, finish, generate, move
from maze_runner.algorithms.planning import mdp, nest_reward, outcomes, value_iteration
from maze_runner.algorithms.search import RUNNERS, astar, bfs, dfs, path_cost, race, ucs
from maze_runner.algorithms.uncertainty import (certainty_factors, combine, hidden_markov_model, hmm_update,
                                                markov_chain, transition_matrix, walls_around)
from maze_runner.recorder import BRAINS, measure

MAZES = [generate(21, 21, level, seed) for level in DIFFICULTY for seed in range(10)]


def is_a_real_path(maze, path):
    """Every tile is open, and each step goes to a neighbour (or stays put)."""
    return all(maze.is_open(t) for t in path) and all(
        b == a or b in maze.neighbours(a) for a, b in zip(path, path[1:]))


# ---------------------------------------------------- Backtracking and CSP

@pytest.mark.parametrize("difficulty", DIFFICULTY)
@pytest.mark.parametrize("size", [(10, 10), (21, 21), (35, 27), (50, 50)])
def test_every_maze_follows_every_rule(size, difficulty):
    for seed in range(5):
        maze = generate(*size, difficulty, seed)
        assert all(check_rules(maze).values())
        assert len(maze.nests) == DIFFICULTY[difficulty]["nests"]
        for (ax, ay), (bx, by) in combinations([maze.exit, *maze.nests], 2):
            assert abs(ax - bx) + abs(ay - by) >= 4
        assert {maze.cost(t) for t in maze.open_tiles()} <= {1, 3, 5}


def test_even_sizes_round_up():
    assert (Maze(10, 50).width, Maze(10, 50).height) == (11, 51)


def test_same_seed_same_maze_and_new_seed_new_maze():
    a, b, c = generate(seed=5), generate(seed=5), generate(seed=6)
    assert (a.grid, a.exit, a.nests) == (b.grid, b.exit, b.nests)
    assert a.grid != c.grid


def test_replaying_the_csp_gives_the_same_maze():
    maze = generate(21, 21, "Hard", 3)
    before = (maze.exit, list(maze.nests), [row[:] for row in maze.grid])
    assert finish(csp(maze))["solved"]
    assert (maze.exit, maze.nests, maze.grid) == before


def test_nests_never_cut_off_part_of_the_maze():
    for maze in MAZES:
        reached = distances(maze, maze.start, blocked=set(maze.nests))
        assert len(reached) == len(maze.open_tiles()) - len(maze.nests)


# ------------------------------------------------------ BFS, DFS, UCS, A*

def test_searches_keep_their_promises():
    ucs_tiles = astar_tiles = 0
    for maze in MAZES:
        result = {name: finish(brain(maze)) for name, brain in BRAINS["RUN"].items()}
        paths = {name: r["path"] for name, r in result.items()}
        cost = {name: path_cost(maze, p) for name, p in paths.items()}
        for path in paths.values():
            assert path[0] == maze.start and path[-1] == maze.exit
            assert is_a_real_path(maze, path)
        assert len(paths["BFS"]) - 1 == distances(maze, maze.start)[maze.exit]
        assert len(paths["BFS"]) == min(len(p) for p in paths.values())
        assert cost["A*"] == cost["UCS"] == min(cost.values())
        assert result["A*"]["checked"] <= result["UCS"]["checked"]
        ucs_tiles, astar_tiles = ucs_tiles + result["UCS"]["checked"], astar_tiles + result["A*"]["checked"]
    assert astar_tiles < 0.75 * ucs_tiles          # the guess of the distance left must really help


def test_ucs_takes_the_cheap_detour_and_bfs_does_not():
    # Straight ahead is 2 rubble tiles. The detour below is longer but all floor.
    maze = Maze(11, 11)
    maze.grid = [[0] * 11 for _ in range(11)]
    for tile, cost in {(1, 1): 1, (2, 1): 5, (3, 1): 5, (4, 1): 1,
                       (1, 2): 1, (2, 2): 1, (3, 2): 1, (4, 2): 1}.items():
        maze.set(tile, cost)
    maze.start, maze.exit = (1, 1), (4, 1)
    assert path_cost(maze, finish(bfs(maze))["path"]) == 11
    assert path_cost(maze, finish(ucs(maze))["path"]) == 5
    assert path_cost(maze, finish(astar(maze))["path"]) == 5


def test_race_tick_equals_tiles_checked():
    for maze in MAZES[:10]:
        results = finish(race(maze))
        assert set(results) == set(RUNNERS)
        for name, (_, brain) in RUNNERS.items():
            assert results[name]["tick"] == finish(brain(maze))["checked"]


# ------------------------------------------------------ Certainty Factors

def test_certainty_factor_rules():
    assert combine(0.6, 0.5) == pytest.approx(0.8)
    assert combine(-0.6, -0.5) == pytest.approx(-0.8)
    assert combine(0.6, -0.5) == pytest.approx(0.2)
    assert combine(0.3, 0) == pytest.approx(0.3)
    for a, b in [(0.6, 0.5), (0.6, -0.4), (-0.2, -0.9)]:
        assert combine(a, b) == pytest.approx(combine(b, a))


def test_certainty_factors_always_find_the_exit():
    for maze in MAZES:
        result = finish(certainty_factors(maze))
        assert result["path"][-1] == maze.exit and is_a_real_path(maze, result["path"])


def test_a_note_is_only_called_wrong_when_it_was():
    for maze in MAZES:
        before = {}
        for step in certainty_factors(maze):
            if step.kind == "dead end":            # he walked into a shut corridor
                believed_open = before[step.tile][1]
                assert ("note was wrong" in step.note) == believed_open
            before = step.labels


def cost_of_all(brain):
    return sum(path_cost(maze, finish(brain(maze))["path"]) for maze in MAZES)


def test_true_notes_help_and_false_notes_hurt(monkeypatch):
    honest = cost_of_all(certainty_factors)
    assert honest < 0.9 * cost_of_all(experiments.ignore_notes)
    monkeypatch.setattr(night, "write_note", lambda cf, is_open, rng: -cf if is_open else cf)      # all lies
    assert cost_of_all(certainty_factors) > 1.1 * honest       # a brain that peeked would not care


# --------------------------------------------------- Markov Chain and HMM

def test_transition_matrix_rows_add_up_to_one():
    tiles, index, matrix = transition_matrix(MAZES[0])
    assert np.allclose(matrix.sum(axis=1), 1)
    tile = MAZES[0].start
    reachable = {tiles[j] for j in np.nonzero(matrix[index[tile]])[0]}
    assert reachable == {tile, *MAZES[0].neighbours(tile)}


def test_markov_forecast_matches_real_walks():
    maze = MAZES[0]
    tiles, index, matrix = transition_matrix(maze)
    start = np.zeros(len(tiles))
    start[index[maze.nests[0]]] = 1
    forecast = start @ np.linalg.matrix_power(matrix, 5)
    rng, seen, walks = random.Random(1), np.zeros(len(tiles)), 20_000
    for _ in range(walks):
        tile = maze.nests[0]
        for _ in range(5):
            tile = rng.choice([tile] + maze.neighbours(tile))
        seen[index[tile]] += 1
    assert np.abs(seen / walks - forecast).max() < 0.02


def test_hmm_belief_adds_up_to_one_and_finds_thomas():
    maze = MAZES[0]
    tiles, index, matrix = transition_matrix(maze)
    walls = np.array([walls_around(maze, t) for t in tiles])
    belief = np.full(len(tiles), 1 / len(tiles))
    path = finish(bfs(maze))["path"]
    for tile in path:                              # perfect touch along a known walk
        belief = hmm_update(belief, matrix, walls, np.array(walls_around(maze, tile)))
        assert belief.sum() == pytest.approx(1)
    assert tiles[belief.argmax()] == path[-1]


def test_night_brains_escape_most_mazes():
    for brain in (markov_chain, hidden_markov_model):
        results = [finish(brain(maze)) for maze in MAZES]
        assert sum(r["solved"] for r in results) >= 0.9 * len(MAZES)
        assert all(is_a_real_path(m, r["path"]) for m, r in zip(MAZES, results))


def test_hmm_only_knows_what_it_feels(monkeypatch):
    monkeypatch.setattr(night, "touch", lambda maze, tile, rng: [rng.random() < 0.5 for _ in range(4)])
    assert sum(finish(hidden_markov_model(maze))["solved"] for maze in MAZES) < 0.7 * len(MAZES)


# -------------------------------------------------------------------- MDP

def test_slips_are_80_10_10_and_walls_stop_you():
    maze = MAZES[0]
    for tile in maze.open_tiles():
        for direction in DIRECTIONS:
            options = outcomes(maze, tile, direction)
            assert [chance for chance, _ in options] == [0.8, 0.1, 0.1]
            assert all(t == tile or t in maze.neighbours(tile) for _, t in options)


def test_policy_never_aims_into_a_nest():
    for maze in MAZES + [generate(31, 31, "Hard", seed) for seed in range(5)]:
        _, policy, _ = finish(value_iteration(maze))
        assert not any(move(tile, d) in maze.nests for tile, d in policy.items())


def test_mdp_walks_around_a_gap_where_a_slip_would_be_fatal():
    # Straight on is 8 moves, but it passes between two nests. The way round is 14 moves and safe.
    maze = Maze(11, 11)
    maze.grid = [[0] * 11 for _ in range(11)]
    for tile in [(x, 5) for x in range(1, 10)] + [(x, 8) for x in range(1, 10)] + [
            (x, y) for x in (1, 9) for y in (6, 7)] + [(5, 4), (5, 6)]:
        maze.set(tile, 1)
    maze.start, maze.exit, maze.nests = (1, 5), (9, 5), [(5, 4), (5, 6)]
    _, policy, _ = finish(value_iteration(maze))
    assert policy[maze.start] == (0, 1)
    for maze.seed in range(20):                    # and Thomas really follows the arrows
        path = finish(mdp(maze))["path"]
        assert path[-1] == maze.exit and (5, 8) in path


def test_nest_reward_is_the_decks_value_up_to_size_21():
    assert nest_reward(generate(11, 11, "Easy", 1)) == nest_reward(MAZES[0]) == -100
    assert nest_reward(generate(31, 31, "Easy", 1)) == -300


def test_a_careless_reward_makes_thomas_stand_still():
    """The report's reward failure: with a discount, staying put for ever looks cheap."""
    maze = generate(31, 31, "Hard", 18)

    def standing_still(**reward):
        _, policy, _ = finish(value_iteration(maze, **reward))
        walls = [tile for tile, way in policy.items() if not maze.is_open(move(tile, way))]
        return sum(not set(maze.neighbours(tile)) & set(maze.nests) for tile in walls)

    assert standing_still(penalty=-100, discount=0.99) > 50
    assert standing_still() == 0


def test_mdp_ends_at_the_exit_or_a_nest():
    results = [(maze, finish(mdp(maze))) for maze in MAZES]
    for maze, result in results:
        assert result["path"][-1] in [maze.exit, *maze.nests]
    assert sum(r["solved"] for _, r in results) >= 0.8 * len(MAZES)


# ------------------------------------------------ Minimax and Alpha Beta

def test_alpha_beta_agrees_with_minimax_and_checks_less():
    rng = random.Random(0)
    full_total = pruned_total = 0
    for maze in MAZES:
        tiles = maze.open_tiles()
        thomas, griever = rng.sample([t for t in tiles if t != maze.exit], 2)
        for thomas_turn in (True, False):
            full, pruned = Chase(maze), Chase(maze)
            assert (minimax(full, thomas, griever, 6, thomas_turn)
                    == alpha_beta(pruned, thomas, griever, 6, thomas_turn))
            assert pruned.checked <= full.checked
            full_total, pruned_total = full_total + full.checked, pruned_total + pruned.checked
    assert pruned_total < 0.5 * full_total


def test_thomas_never_steps_next_to_certain_death():
    # A straight corridor: exit on the left, Griever on the right. Thomas must go left.
    maze = Maze(11, 11)
    maze.grid = [[0] * 11 for _ in range(11)]
    for x in range(0, 9):
        maze.set((x, 1), 1)
    maze.exit = (0, 1)
    for think in (minimax, alpha_beta):
        assert think(Chase(maze), (4, 1), (7, 1), 4, True)[1] == (3, 1)


def test_a_near_griever_is_worse_than_a_far_one():
    maze = MAZES[0]
    away = distances(maze, maze.start)
    near, far = (next(t for t, d in away.items() if d == moves) for moves in (2, 8))
    assert Chase(maze).score(maze.start, near, 0) < Chase(maze).score(maze.start, far, 0)


def test_both_chases_play_out_the_same():
    for maze in MAZES[:4]:
        a, b = finish(minimax_chase(maze)), finish(alpha_beta_chase(maze))
        assert a["path"] == b["path"] and b["checked"] < a["checked"]


# --------------------------------------------------------------- Recorder

def test_chance_of_luck_matches_coin_tosses():
    assert experiments.chance_of_luck(0, 0) == experiments.chance_of_luck(3, 3) == 1
    assert experiments.chance_of_luck(8, 0) == 2 / 2 ** 8
    assert experiments.chance_of_luck(5, 1) == experiments.chance_of_luck(1, 5) == 2 * (1 + 6) / 2 ** 6


def test_recorder_measures_everything():
    row = measure("DFS", dfs, MAZES[0])
    assert row["solved"] and row["time_ms"] > 0 and row["memory_kb"] > 0
    assert row["backtracks"] > 0
    assert measure("BFS", bfs, MAZES[0])["backtracks"] == 0


def test_there_are_twelve_brains():
    assert sum(len(group) for group in BRAINS.values()) == 12


# ----------------------------------------------------------------- Window

def test_every_tab_and_brain_runs_to_the_end():
    app = main.App(7)
    saved = []
    app.record = saved.extend                      # keep test scores out of results/
    app.choose_size((21, 21, "Medium"))
    for tab in main.TABS:
        app.choose_tab(tab)
        for brain in BRAINS.get(tab, ["RACE"]):
            app.choose_brain(brain)
            app.draw()
            while not app.finished():
                app.advance()
            app.draw()
    assert len(saved) == 12 + 4                    # twelve brains, then four Runners in the race
    assert next(row for row in saved if row["brain"] == "Backtracking")["backtracks"] > 0


def test_the_build_counter_does_not_jump_at_the_end():
    counts, generator = [], BRAINS["BUILD"]["Backtracking"](generate(21, 21, "Medium", 7))
    try:
        while True:
            counts.append(next(generator).checked)
    except StopIteration as stop:
        assert counts == sorted(counts) and counts[-1] == stop.value["checked"]


def test_a_click_on_a_button_from_the_old_tab_does_nothing():
    app = main.App(7)
    app.choose_tab("CHASE")
    app.draw()
    old = next(box for box, _ in app.buttons if box.width and box.y > app.panel.y + app.px(150))     # a brain button
    app.choose_tab("RUN")                          # the window has not been drawn again yet
    app.click(old.center)
    app.advance()
    assert app.brain in BRAINS["RUN"]


# ----------------------------------------------------------- Command line

@pytest.mark.parametrize("command, advice", [(("main.py", "abc"), "whole number"),
                                             (("src/maze_runner/experiments.py", "2"), "at least 20")])
def test_a_wrong_number_gets_advice_not_a_crash(command, advice):
    run = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True)
    assert advice in run.stderr and "Traceback" not in run.stderr
