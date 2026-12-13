"""The maze world, and how WICKED builds it.

Techniques in this file: BACKTRACKING (carving) and CSP (exit and Griever nests).

The grid is a list of rows. Each number is the cost of stepping on that tile:
    0 = wall, 1 = floor, 3 = ivy, 5 = rubble
"""
import random
from collections import deque
from dataclasses import dataclass, field

WALL, FLOOR, IVY, RUBBLE = 0, 1, 3, 5
UP, RIGHT, DOWN, LEFT = (0, -1), (1, 0), (0, 1), (-1, 0)
DIRECTIONS = [UP, RIGHT, DOWN, LEFT]

# loops  = share of spare walls removed, so there is more than one way out
# ivy, rubble = share of open tiles covered
# route  = allowed moves from Glade to Exit, as a multiple of the maze size
DIFFICULTY = {
    "Easy":   {"loops": 0.15, "ivy": 0.08, "rubble": 0.03, "nests": 1, "route": (0.5, 1.2)},
    "Medium": {"loops": 0.10, "ivy": 0.14, "rubble": 0.06, "nests": 2, "route": (0.8, 1.8)},
    "Hard":   {"loops": 0.06, "ivy": 0.18, "rubble": 0.09, "nests": 3, "route": (1.2, 3.0)},
}


@dataclass
class Step:
    """One thing a brain did. The screen draws whatever is filled in."""
    tile: tuple = None         # the tile being looked at
    kind: str = "check"        # check, dead end, backtrack, or move
    path: list = ()            # route to draw in gold
    thomas: tuple = None       # where Thomas is, if he has moved
    griever: tuple = None      # where the Griever is
    heat: dict = None          # tile -> probability
    arrows: dict = None        # tile -> direction
    labels: dict = None        # tile -> (text, is it good news?)
    checked: int = None        # work done so far, if the brain keeps its own count
    note: str = ""             # one line explaining what just happened


def odd_size(n):
    """Walls and corridors alternate, so a side must be odd: 10 -> 11, 50 -> 51."""
    n = min(max(n, 10), 51)
    return n + 1 if n % 2 == 0 else n


@dataclass
class Maze:
    width: int
    height: int
    difficulty: str = "Medium"
    seed: int = 0
    grid: list = None
    start: tuple = None
    exit: tuple = None
    nests: list = field(default_factory=list)
    glade: set = field(default_factory=set)

    def __post_init__(self):
        self.width = odd_size(self.width)
        self.height = odd_size(self.height)
        self.clear()

    def clear(self):
        """Fill everything with stone, then open the Glade in the centre."""
        self.grid = [[WALL] * self.width for _ in range(self.height)]
        self.exit, self.nests = None, []
        cx, cy = self.width // 2, self.height // 2
        self.start = (cx, cy)
        self.glade = {(x, y) for x in range(cx - 1, cx + 2) for y in range(cy - 1, cy + 2)}
        for tile in self.glade:
            self.set(tile, FLOOR)

    def cost(self, tile):
        x, y = tile
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.grid[y][x]
        return WALL

    def set(self, tile, value):
        self.grid[tile[1]][tile[0]] = value

    def is_open(self, tile):
        return self.cost(tile) != WALL

    def neighbours(self, tile):
        """Open tiles up, right, down and left of this one."""
        return [n for n in (move(tile, d) for d in DIRECTIONS) if self.is_open(n)]

    def open_tiles(self):
        return [(x, y) for y in range(self.height) for x in range(self.width) if self.grid[y][x]]


def move(tile, direction):
    return (tile[0] + direction[0], tile[1] + direction[1])


def distances(maze, start, blocked=()):
    """Moves from start to every tile that can be reached (a plain flood fill)."""
    found = {start: 0}
    queue = deque([start])
    while queue:
        tile = queue.popleft()
        for n in maze.neighbours(tile):
            if n not in found and n not in blocked:
                found[n] = found[tile] + 1
                queue.append(n)
    return found


def finish(generator):
    """Run a brain to the end without drawing it, and give back its result."""
    while True:
        try:
            next(generator)
        except StopIteration as stop:
            return stop.value


# ---------------------------------------------------------------- BACKTRACKING

def carve(maze, rng):
    """Dig corridors. Walk forward through stone; when boxed in, back up."""
    x, y = maze.start
    first = (x - 1 + x % 2, y - 1 + y % 2)     # nearest tile with odd x and y
    trail = [first]                            # the way back: this is the stack
    visited = {first}
    yield Step(tile=first, path=list(trail), note="Start carving from the Glade")
    while trail:
        here = trail[-1]
        choices = []
        for dx, dy in DIRECTIONS:
            room = (here[0] + 2 * dx, here[1] + 2 * dy)
            inside = 0 < room[0] < maze.width - 1 and 0 < room[1] < maze.height - 1
            if inside and room not in visited:
                choices.append((room, (here[0] + dx, here[1] + dy)))
        if choices:
            room, wall_between = rng.choice(choices)
            maze.set(wall_between, FLOOR)
            maze.set(room, FLOOR)
            visited.add(room)
            trail.append(room)
            yield Step(tile=room, path=list(trail), note="Carve forward: knock down a random wall")
        else:
            trail.pop()
            yield Step(tile=here, kind="backtrack", path=list(trail),
                       note="Boxed in! Back up along the gold trail")


def add_loops(maze, rng, share):
    """Remove a few extra walls so there is more than one way out."""
    spare = []
    for y in range(1, maze.height - 1):
        for x in range(1, maze.width - 1):
            if maze.is_open((x, y)):
                continue
            left_right = maze.is_open((x - 1, y)) and maze.is_open((x + 1, y))
            up_down = maze.is_open((x, y - 1)) and maze.is_open((x, y + 1))
            if left_right != up_down:
                spare.append((x, y))
    for tile in rng.sample(spare, round(len(spare) * share)):
        maze.set(tile, FLOOR)


def add_terrain(maze, rng, terrain, share):
    """Grow patches of ivy or rubble. The Glade always stays clear."""
    plain = [t for t in maze.open_tiles() if t not in maze.glade]
    left = round(len(plain) * share)
    while left > 0:
        tile = rng.choice(plain)
        for _ in range(8):                     # a short random walk makes a patch
            if left > 0 and tile not in maze.glade and maze.cost(tile) == FLOOR:
                maze.set(tile, terrain)
                left -= 1
            tile = rng.choice(maze.neighbours(tile))


# ------------------------------------------------------------------------- CSP

def solve_csp(variables, domains, constraints, chosen):
    """Backtracking search for a CSP. Fills in `chosen`; returns True if solved."""
    if len(chosen) == len(variables):
        return True
    variable = variables[len(chosen)]
    for value in domains[variable]:
        chosen[variable] = value
        broken = next((name for name, rule in constraints if not rule(variable, chosen)), None)
        if broken:
            yield Step(tile=value, kind="dead end", labels=labels_for(chosen, variable),
                       note=f"{variable} at {value}: breaks '{broken}'")
        else:
            yield Step(tile=value, labels=labels_for(chosen), note=f"{variable} at {value}: all rules hold")
            if (yield from solve_csp(variables, domains, constraints, chosen)):
                return True
        del chosen[variable]
    return False


def labels_for(chosen, bad=None):
    return {tile: (name[0].upper(), name != bad) for name, tile in chosen.items()}


def place_exit_and_nests(maze):
    """CSP. Variables: the exit and each nest. Returns True if every rule holds."""
    rng = random.Random(maze.seed)
    if maze.exit:
        maze.set(maze.exit, WALL)              # forget the old answer
    maze.exit, maze.nests = None, []

    level = DIFFICULTY[maze.difficulty]
    size = (maze.width + maze.height) / 2
    shortest, longest = level["route"][0] * size, level["route"][1] * size
    away = distances(maze, maze.start)

    def inner(tile):                           # the open tile just inside an outer-wall tile
        return next((n for n in maze.neighbours(tile)), None)

    edge = [(x, y) for x in range(maze.width) for y in (0, maze.height - 1)]
    edge += [(x, y) for y in range(1, maze.height - 1) for x in (0, maze.width - 1)]
    edge = [t for t in edge if inner(t)]

    nest_names = [f"nest {i + 1}" for i in range(level["nests"])]
    variables = ["exit"] + nest_names
    domains = {"exit": rng.sample(edge, len(edge))}
    for name in nest_names:
        domains[name] = rng.sample(maze.open_tiles(), len(maze.open_tiles()))

    def nests_in(chosen):
        return [tile for name, tile in chosen.items() if name != "exit"]

    def route_fits(variable, chosen):
        return variable != "exit" or shortest <= away[inner(chosen["exit"])] + 1 <= longest

    def outside_glade(variable, chosen):
        return variable == "exit" or away[chosen[variable]] >= 4

    def nests_apart(variable, chosen):
        x, y = chosen[variable]
        others = [t for name, t in chosen.items() if name != variable]
        return all(abs(x - ox) + abs(y - oy) >= 4 for ox, oy in others)

    def nothing_cut_off(variable, chosen):
        nests = set(nests_in(chosen))
        return len(distances(maze, maze.start, blocked=nests)) == len(away) - len(nests)

    constraints = [
        ("route length fits the difficulty", route_fits),
        ("no Griever in or beside the Glade", outside_glade),
        ("nests and exit keep apart", nests_apart),
        ("a nest never cuts off part of the maze", nothing_cut_off),
    ]
    chosen = {}
    solved = yield from solve_csp(variables, domains, constraints, chosen)
    if solved:
        maze.exit = chosen["exit"]
        maze.nests = nests_in(chosen)
        maze.set(maze.exit, FLOOR)
    return solved


def check_rules(maze):
    """The four rules from the proposal, checked on the finished maze."""
    away = distances(maze, maze.start)
    low, high = DIFFICULTY[maze.difficulty]["route"]
    size = (maze.width + maze.height) / 2
    x, y = maze.exit
    return {
        "Exit sits on the outer wall": x in (0, maze.width - 1) or y in (0, maze.height - 1),
        "Every path connects to the Glade": len(away) == len(maze.open_tiles()),
        "Route length fits the difficulty": low * size <= away.get(maze.exit, 0) <= high * size,
        "No Griever spawns in the Glade": not maze.glade & set(maze.nests),
    }


# ---------------------------------------------------------- the whole building

def build(maze):
    """Build a complete maze, one Step at a time. Rebuild if the CSP has no answer."""
    rng = random.Random(maze.seed)
    level = DIFFICULTY[maze.difficulty]
    steps = 0
    while True:
        maze.clear()
        for step in carve(maze, rng):
            steps += 1
            step.checked = steps
            yield step
        add_loops(maze, rng, level["loops"])
        add_terrain(maze, rng, IVY, level["ivy"])
        add_terrain(maze, rng, RUBBLE, level["rubble"])
        yield Step(checked=steps, note="A few extra walls fall, ivy and rubble spread")
        if finish(place_exit_and_nests(maze)) and all(check_rules(maze).values()):
            return {"solved": True, "path": [], "checked": steps, "note": "Maze built. All four rules hold."}


def backtracking(maze):
    """BUILD tab: show the maze being carved again from solid stone."""
    return (yield from build(maze))


def csp(maze):
    """BUILD tab: show how the exit and the Griever nests were chosen."""
    tried = 0
    search = place_exit_and_nests(maze)
    while True:
        try:
            step = next(search)
        except StopIteration as stop:
            return {"solved": stop.value, "path": [], "checked": tried,
                    "note": "Exit and nests placed. Every constraint holds."}
        tried += 1
        yield step


def generate(width=31, height=31, difficulty="Medium", seed=None):
    """Make a finished maze. The same seed always gives the same maze."""
    if seed is None:
        seed = random.randrange(1_000_000)
    maze = Maze(width, height, difficulty, seed)
    finish(build(maze))
    return maze
