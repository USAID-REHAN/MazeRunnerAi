"""Trial 3: NIGHT IN THE MAZE. Thinking with doubt.

Techniques in this file: CERTAINTY FACTORS, MARKOV CHAIN and HIDDEN MARKOV MODEL.

Fair play: the hidden truth (which corridors are shut, where the Griever walks,
where Thomas stands) only moves the world along. Brains never read it directly.
"""
import random

import numpy as np

from .maze import DIRECTIONS, Step, distances, finish, move
from .search import astar

# ---------------------------------------------------------- CERTAINTY FACTORS

NOTE_STRENGTH = {"Minho": 0.6, "Newt": 0.5, "Alby": 0.4}


def combine(a, b):
    """Merge two certainty factors (-1 = surely false, +1 = surely true)."""
    if a >= 0 and b >= 0:
        return a + b * (1 - a)
    if a <= 0 and b <= 0:
        return a + b * (1 + a)
    return (a + b) / (1 - min(abs(a), abs(b)))


def doubtful_corridors(maze, rng):
    """Pick corridors that may have shut tonight. Returns tile -> is it really open?"""
    route = finish(astar(maze))["path"]
    corridors = [t for t in maze.open_tiles()
                 if len(maze.neighbours(t)) == 2 and t not in maze.glade and t != maze.exit]
    on_route = [t for t in corridors if t in route]
    elsewhere = [t for t in corridors if t not in route]
    picked = rng.sample(on_route, min(3, len(on_route))) + rng.sample(elsewhere, min(3, len(elsewhere)))
    truth, shut = {}, set()
    for tile in picked:
        still_escapes = maze.exit in distances(maze, maze.start, blocked=shut | {tile})
        truth[tile] = not (still_escapes and rng.random() < 0.5)
        if not truth[tile]:
            shut.add(tile)
    return truth


def write_note(strength, is_open, rng):
    """A note with CF 0.6 is right 80% of the time: (1 + 0.6) / 2."""
    right = rng.random() < (1 + strength) / 2
    return strength if is_open == right else -strength


def certainty_factors(maze, use_notes=True, careful=True):
    """Merge the Runners' notes, then walk the route Thomas believes in.

    The experiments switch parts off: use_notes=False distrusts every doubtful
    corridor equally, and careful=False ignores the doubt altogether.
    """
    rng = random.Random(maze.seed)
    truth = doubtful_corridors(maze, rng)
    belief = {}

    def labels():
        return {tile: (f"{cf:+.1f}", cf > 0) for tile, cf in belief.items()}

    for number, (tile, is_open) in enumerate(truth.items(), start=1):
        belief[tile] = 0
        for runner in rng.sample(list(NOTE_STRENGTH), 2):
            note = write_note(NOTE_STRENGTH[runner], is_open, rng)
            before = belief[tile]
            belief[tile] = combine(before, note)
            yield Step(tile=tile, checked=0, labels=labels(),
                       note=f"{runner}: corridor {number} is {'open' if note > 0 else 'shut'}, CF {note:+.1f}. "
                            f"Belief {before:+.2f} becomes {belief[tile]:+.2f}")

    touched_shut = set()

    def doubt(tile):
        if tile in touched_shut:
            return 10_000
        if tile not in belief or not careful:
            return 0
        return 20 * (1 - belief[tile]) if use_notes else 20

    walked = [maze.start]
    checked = 0
    while walked[-1] != maze.exit:
        plan = finish(astar(maze, start=walked[-1], extra_cost=doubt))
        checked += plan["checked"]
        for tile in plan["path"][1:]:
            if tile in truth and not truth[tile]:       # he bumps into it
                touched_shut.add(tile)
                news = "The note was wrong: this" if belief[tile] > 0 else "As feared, this"
                belief[tile] = -1
                yield Step(tile=tile, kind="dead end", thomas=walked[-1], path=list(walked), checked=checked,
                           labels=labels(), note=f"{news} corridor is shut. Plan again")
                break
            walked.append(tile)
            yield Step(kind="move", thomas=tile, path=list(walked), checked=checked, labels=labels(),
                       note="Follow the most believable route")
    return {"solved": True, "path": walked, "checked": checked,
            "note": f"Escaped. Shut corridors he walked into: {len(touched_shut)}."}


# --------------------------------------------------------------- MARKOV CHAIN

def transition_matrix(maze):
    """P[i, j] = chance of going from tile i to tile j in one move.

    The walker stays put or steps to any open neighbour, all equally likely.
    """
    tiles = maze.open_tiles()
    index = {tile: i for i, tile in enumerate(tiles)}
    matrix = np.zeros((len(tiles), len(tiles)))
    for tile in tiles:
        options = [tile] + maze.neighbours(tile)
        for n in options:
            matrix[index[tile], index[n]] = 1 / len(options)
    return tiles, index, matrix


def heat_map(tiles, belief):
    return {tile: float(p) for tile, p in zip(tiles, belief) if p > 0.002}


def markov_chain(maze, fear=None):
    """Forecast where the Griever will be, then take a route that avoids it.

    fear(tile) is the extra cost of a tile. The experiments swap in simpler rules.
    """
    rng = random.Random(maze.seed)
    tiles, index, matrix = transition_matrix(maze)
    griever = maze.nests[0]
    belief = np.zeros(len(tiles))
    belief[index[griever]] = 1.0                # seen once, at sunset

    forecast = [belief]
    for t in range(1, 41):
        forecast.append(forecast[-1] @ matrix)  # tomorrow depends only on today
        if t <= 10:
            yield Step(heat=heat_map(tiles, forecast[-1]), thomas=maze.start, checked=0,
                       note=f"Forecast for move {t}: hottest tile {forecast[-1].max():.0%}")

    danger = sum(forecast)                      # expected visits to each tile
    plan = finish(astar(maze, extra_cost=fear or (lambda tile: 20 * danger[index[tile]])))
    walked = [maze.start]
    for t, tile in enumerate(plan["path"][1:], start=1):
        old, griever = griever, rng.choice([griever] + maze.neighbours(griever))
        caught = griever == tile or (griever == walked[-1] and old == tile)
        walked.append(tile)
        yield Step(kind="move", thomas=tile, griever=griever, path=list(walked), checked=plan["checked"],
                   heat=heat_map(tiles, forecast[min(t, 40)]), note="Keep away from the hot tiles")
        if caught:
            return {"solved": False, "path": walked, "checked": plan["checked"],
                    "note": "The Griever was somewhere unlikely. Caught!"}
    return {"solved": True, "path": walked, "checked": plan["checked"],
            "note": "Escaped without meeting the Griever."}


# -------------------------------------------------------- HIDDEN MARKOV MODEL

TOUCH_ERROR = 0.1      # each of the four feels is wrong 10% of the time
MAX_TURNS = 400


def walls_around(maze, tile):
    return [not maze.is_open(move(tile, d)) for d in DIRECTIONS]


def touch(maze, tile, rng):
    """Feel up, right, down and left in the dark. Sometimes wrong."""
    return [wall != (rng.random() < TOUCH_ERROR) for wall in walls_around(maze, tile)]


def hmm_update(belief, matrix, walls, felt):
    """One turn of the HMM filter: predict the step, then weigh by the touch."""
    predicted = belief @ matrix
    chance_of_feel = np.where(walls == felt, 1 - TOUCH_ERROR, TOUCH_ERROR).prod(axis=1)
    updated = predicted * chance_of_feel
    return updated / updated.sum()


def hidden_markov_model(maze, remember=True):
    """Thomas knows the layout but not where he is. Work it out by touch, then escape.

    remember=False forgets every earlier feel. The experiments use it as a rival.
    """
    rng = random.Random(maze.seed)
    tiles, index, matrix = transition_matrix(maze)
    walls = np.array([walls_around(maze, tile) for tile in tiles])
    to_exit = distances(maze, maze.exit)

    thomas = rng.choice([t for t in tiles if to_exit[t] >= 8])      # hidden from the brain
    anywhere = np.full(len(tiles), 1 / len(tiles))
    belief = anywhere
    walked = [thomas]
    for turn in range(1, MAX_TURNS + 1):
        belief = hmm_update(belief if remember else anywhere, matrix, walls, touch(maze, thomas, rng))
        guess = tiles[int(belief.argmax())]
        yield Step(kind="move", thomas=thomas, path=list(walked), checked=turn, heat=heat_map(tiles, belief),
                   note=f"Move {turn}: {belief.max():.0%} sure, and {'right' if guess == thomas else 'wrong'}")
        # Act as if the best guess is true. A few random steps stop him getting stuck.
        if rng.random() < 0.1 or guess == maze.exit:
            direction = rng.choice(DIRECTIONS)
        else:
            direction = min(DIRECTIONS, key=lambda d: to_exit.get(move(guess, d), 9999))
        if maze.is_open(move(thomas, direction)):
            thomas = move(thomas, direction)
            walked.append(thomas)
        if thomas == maze.exit:
            yield Step(kind="move", thomas=thomas, path=list(walked), checked=turn, note="Daylight!")
            return {"solved": True, "path": walked, "checked": turn,
                    "note": f"Escaped the dark after {turn} turns."}
    return {"solved": False, "path": walked, "checked": MAX_TURNS, "note": "Still lost at sunrise."}
