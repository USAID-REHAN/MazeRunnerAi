"""Trial 1: RUN THE MAZE, and the bonus Runner Race.

Techniques in this file: BFS, DFS, UCS and A*.

All four keep a frontier of tiles to look at next. The only real difference is
which tile comes out of the frontier first:
    BFS  the oldest              DFS  the newest
    UCS  the cheapest so far     A*   the cheapest so far + distance left
"""
import heapq
from collections import deque

from .maze import Step


def trace_back(came_from, tile):
    """Follow the parent links back to the start to get the route."""
    path = []
    while tile is not None:
        path.append(tile)
        tile = came_from[tile]
    return path[::-1]


def path_cost(maze, path):
    """Cost of walking a path. The starting tile is free."""
    return sum(maze.cost(tile) for tile in path[1:])


def found(came_from, goal, checked):
    return {"solved": True, "path": trace_back(came_from, goal), "checked": checked}


def bfs(maze):
    """Breadth First Search: spread out in rings."""
    came_from = {maze.start: None}
    frontier = deque([maze.start])
    checked = 0
    while frontier:
        tile = frontier.popleft()
        checked += 1
        new = [n for n in maze.neighbours(tile) if n not in came_from]
        yield Step(tile=tile, kind="check" if new or tile == maze.exit else "dead end",
                   note=f"Oldest tile first. {len(frontier)} tiles waiting")
        if tile == maze.exit:
            return found(came_from, tile, checked)
        for n in new:
            came_from[n] = tile
            frontier.append(n)
    return {"solved": False, "path": [], "checked": checked}


def dfs(maze):
    """Depth First Search: run until stuck, then back up."""
    came_from = {maze.start: None}
    trail = [maze.start]
    checked = 1
    yield Step(tile=maze.start, note="Pick a corridor and run")
    while trail:
        tile = trail[-1]
        if tile == maze.exit:
            return found(came_from, tile, checked)
        new = [n for n in maze.neighbours(tile) if n not in came_from]
        if new:
            came_from[new[0]] = tile
            trail.append(new[0])
            checked += 1
            stuck = new[0] != maze.exit and all(n in came_from for n in maze.neighbours(new[0]))
            yield Step(tile=new[0], kind="dead end" if stuck else "check",
                       note="Dead end!" if stuck else f"Keep running. {len(trail)} tiles deep")
        else:
            trail.pop()
            yield Step(tile=tile, kind="backtrack", note="Nothing new here. Back up one tile")
    return {"solved": False, "path": [], "checked": checked}


def cheapest_first(maze, start, goal, distance_left, extra_cost):
    """The shared engine of UCS and A*.

    distance_left(tile) is the guess of what remains (always 0 for UCS).
    extra_cost(tile) lets the night brains make some tiles less attractive.
    """
    best = {start: 0}
    came_from = {start: None}
    done = set()
    frontier = [(distance_left(start), distance_left(start), start)]
    while frontier:
        total, _, tile = heapq.heappop(frontier)
        if tile in done:
            continue                           # an older, worse entry for this tile
        done.add(tile)
        improved = []
        for n in maze.neighbours(tile):
            cost = best[tile] + maze.cost(n) + extra_cost(n)
            if n not in best or cost < best[n]:
                best[n] = cost
                came_from[n] = tile
                improved.append(n)
                heapq.heappush(frontier, (cost + distance_left(n), distance_left(n), n))
        yield Step(tile=tile, kind="check" if improved or tile == goal else "dead end",
                   note=f"Cost so far {best[tile]:g} + guess {distance_left(tile)} = {total:g}")
        if tile == goal:
            return found(came_from, tile, len(done))
    return {"solved": False, "path": [], "checked": len(done)}


def ucs(maze, start=None, extra_cost=lambda tile: 0):
    """Uniform Cost Search (Dijkstra): always grow the cheapest route."""
    return (yield from cheapest_first(maze, start or maze.start, maze.exit, lambda tile: 0, extra_cost))


def astar(maze, start=None, extra_cost=lambda tile: 0):
    """A* Search: cheapest so far plus the grid distance to the exit."""
    gx, gy = maze.exit

    def distance_left(tile):
        return abs(tile[0] - gx) + abs(tile[1] - gy)

    return (yield from cheapest_first(maze, start or maze.start, maze.exit, distance_left, extra_cost))


RUNNERS = {"Thomas": ("A*", astar), "Minho": ("BFS", bfs), "Newt": ("UCS", ucs), "Alby": ("DFS", dfs)}


def race(maze):
    """Four brains, one maze. Every Runner checks one new tile per tick; walking back is free."""
    running = {name: brain(maze) for name, (_, brain) in RUNNERS.items()}
    results = {}
    tick = 0
    while running:
        tick += 1
        steps = {}
        for name in list(running):
            try:
                step = next(running[name])
                while step.kind == "backtrack":     # walking back checks nothing new
                    step = next(running[name])
                steps[name] = step
            except StopIteration as stop:
                del running[name]
                results[name] = {**stop.value, "tick": tick - 1, "cost": path_cost(maze, stop.value["path"])}
        yield tick, steps, results
    return results
