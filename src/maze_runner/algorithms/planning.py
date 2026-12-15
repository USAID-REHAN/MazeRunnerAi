"""Trial 4: THE DOORS ARE CLOSING. Planning when every step is a gamble.

Technique in this file: MARKOV DECISION PROCESS, solved by value iteration.

States: open tiles.   Actions: up, right, down, left.
Moves:  80% as aimed, 10% slip left, 10% slip right. Hitting a wall = stay put.
Reward: +100 exit, -100 Griever nest, otherwise minus the cost of the tile.
"""
import random

from .maze import DIRECTIONS, Step, distances, move

EXIT_REWARD, NEST_REWARD = 100, -100
UNKNOWN = -10_000      # every tile starts out looking hopeless
SMALL = 0.01           # stop when no value changes by more than this


def nest_reward(maze):
    """-100 up to size 21, then another -20 for every extra tile of size.

    In a huge maze the walk itself costs over 100. With a flat -100, jumping into
    a nest would look cheaper than walking to the exit.
    """
    return NEST_REWARD - 20 * max(0, max(maze.width, maze.height) - 21)


def outcomes(maze, tile, direction):
    """Where a move can end up: a list of (chance, tile)."""
    i = DIRECTIONS.index(direction)
    result = []
    for chance, way in ((0.8, i), (0.1, i - 1), (0.1, (i + 1) % 4)):
        target = move(tile, DIRECTIONS[way])
        result.append((chance, target if maze.is_open(target) else tile))
    return result


def action_value(maze, values, options, discount=1):
    """Average reward of one action: each reward times its chance, added up."""
    return sum(chance * (discount * values[t] - maze.cost(t)) for chance, t in options)


def value_iteration(maze, penalty=None, discount=1):
    """Score every tile, sweep after sweep, until the scores settle.

    No discount is needed: the walk always ends, and every wasted step costs.
    Sweeping outwards from the exit spreads the good news in fewer sweeps.
    The experiments pass a flat penalty or a discount to show what goes wrong.
    """
    nest_value = nest_reward(maze) if penalty is None else penalty
    fixed = {maze.exit: EXIT_REWARD, **{nest: nest_value for nest in maze.nests}}
    values = {tile: fixed.get(tile, UNKNOWN) for tile in distances(maze, maze.exit)}
    moves = {tile: {d: outcomes(maze, tile, d) for d in DIRECTIONS}
             for tile in values if tile not in fixed}
    sweep = 0
    while True:
        sweep += 1
        biggest_change = 0
        policy = {}
        for tile, actions in moves.items():
            scores = {d: action_value(maze, values, options, discount) for d, options in actions.items()}
            policy[tile] = max(scores, key=scores.get)
            biggest_change = max(biggest_change, abs(scores[policy[tile]] - values[tile]))
            values[tile] = scores[policy[tile]]
        yield Step(arrows=policy, thomas=maze.start, checked=sweep,
                   note=f"Sweep {sweep}: biggest change {biggest_change:.2f}")
        if biggest_change < SMALL:
            return values, policy, sweep


def mdp(maze):
    """Solve the MDP, then let Thomas follow the arrows on the wet stone."""
    _, policy, sweeps = yield from value_iteration(maze)
    return (yield from follow(maze, policy, sweeps))


def follow(maze, policy, sweeps=0):
    """Walk along a map of arrows. Any step may slip."""
    rng = random.Random(maze.seed)
    walked = [maze.start]
    while walked[-1] != maze.exit and walked[-1] not in maze.nests:
        here, aim = walked[-1], policy[walked[-1]]
        options = outcomes(maze, here, aim)
        landed = rng.choices([t for _, t in options], [chance for chance, _ in options])[0]
        walked.append(landed)
        slipped = landed != options[0][1]
        yield Step(kind="move", thomas=landed, path=list(walked), arrows=policy, checked=sweeps,
                   note="Slipped! The arrow here still knows the way" if slipped else "Follow the arrow")
    solved = walked[-1] == maze.exit
    return {"solved": solved, "path": walked, "checked": sweeps,
            "note": "Escaped before the Doors closed." if solved else "Slipped into a Griever nest."}
