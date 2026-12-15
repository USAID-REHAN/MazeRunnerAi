"""How the maze looks: a stone model seen from above, lit by whoever is thinking.

Model   paints the stone, ivy, rubble and shadows once, and keeps the picture.
Pane    shows one brain at work on that picture. Every tile a brain checks gives
        off light, so you watch the search spread through a dark maze.
"""
import math
import random

import numpy as np
import pygame

from ..algorithms.maze import IVY, RUBBLE, distances

CREAM, INK = (240, 234, 216), (20, 28, 30)
AMBER, MINT, RED = (255, 186, 92), (126, 236, 164), (242, 84, 62)
BLUE, VIOLET, TEAL, YELLOW = (96, 176, 240), (186, 132, 244), (70, 212, 178), (255, 222, 84)
BRAIN_COLOUR = {"BFS": BLUE, "DFS": VIOLET, "UCS": TEAL, "A*": AMBER}

# How bright the maze is (red, green, blue) while waiting, and while a brain is at work.
DAY, DUSK, NIGHT, RAIN = (1.0, .97, .90), (.42, .48, .60), (.38, .48, .68), (.66, .76, .84)
SKY = {"RUN": (DAY, DUSK), "RACE": (DAY, DUSK), "BUILD": (DAY, DAY), "NIGHT": (NIGHT, NIGHT),
       "DOORS": (RAIN, RAIN), "CHASE": (NIGHT, NIGHT)}

STONE, STONE_FRONT, STONE_WEST, STONE_EAST = (158, 163, 156), (84, 93, 97), (186, 178, 154), (66, 75, 82)
EARTH, GRASS = (136, 129, 110), (96, 142, 64)
SHARP = 2                                       # paint at double size, then shrink: smooth edges


# ----------------------------------------------------------------- the stone model

class Model:
    """A picture of the maze. Walls lean away from the centre, as they would from above."""

    def __init__(self, maze, size):
        self.maze, self.size = maze, size
        self.pad = size                         # room around the edge for walls and glow
        self.s = s = size * SHARP
        self.lift, self.lean = 0.36 * s, 0.14 * s / max(maze.width, maze.height) * 2
        wide, high = maze.width * size + 2 * self.pad, maze.height * size + 2 * self.pad
        self.big = pygame.Surface((wide * SHARP, high * SHARP))
        self.picture = pygame.Surface((wide, high))
        self.grain = self.make_grain(wide * SHARP, high * SHARP)
        # The part of the picture the model fills; the rest is empty padding.
        tilt, rise = int(0.14 * size), int(0.50 * size)
        self.outline = pygame.Rect(self.pad - tilt, self.pad - rise, maze.width * size + 2 * tilt,
                                   maze.height * size + rise)
        self.painted, self.version = None, 0
        self.refresh()

    @staticmethod
    def make_grain(wide, high):
        """Soft random blotches, so the stone looks weathered and never flat."""
        rng = np.random.default_rng(4)
        grain = pygame.Surface((512, 512))
        grain.fill((255, 255, 255))
        for cells, strength in ((9, 34), (40, 22), (170, 20)):
            spots = np.repeat(rng.integers(0, strength, (cells, cells, 1), np.uint8), 3, axis=2)
            spots = pygame.transform.smoothscale(pygame.surfarray.make_surface(spots), (512, 512))
            grain.blit(spots, (0, 0), special_flags=pygame.BLEND_SUB)
        return pygame.transform.smoothscale(grain, (wide, high))

    def refresh(self):
        """Paint the tiles that changed since last time (all of them, the first time)."""
        maze = self.maze
        now = {(x, y): maze.grid[y][x] for y in range(maze.height) for x in range(maze.width)}
        changed = [t for t in now if self.painted is None or self.painted[t] != now[t]]
        self.painted = now
        self.version += bool(changed)
        if changed:
            xs, ys = [t[0] for t in changed], [t[1] for t in changed]
            self.paint(min(xs) - 1, min(ys) - 1, max(xs) + 1, max(ys) + 1)

    def paint(self, left, top, right, bottom):
        s, pad, big, maze = self.s, self.pad * SHARP, self.big, self.maze
        area = pygame.Rect(left * s + pad, top * s + pad, (right - left + 1) * s, (bottom - top + 1) * s)
        if left <= 0 and right >= maze.width - 1:
            area = big.get_rect()
        area = area.clip(big.get_rect())
        big.set_clip(area)
        big.fill(STONE_EAST)
        tiles = [(x, y) for y in range(max(top - 1, 0), min(bottom + 2, maze.height))
                 for x in range(max(left - 1, 0), min(right + 2, maze.width))]
        walls = [t for t in tiles if not maze.is_open(t)]
        ground = [t for t in tiles if maze.is_open(t)]
        for tile in ground:
            self.paint_ground(tile)
        for tile in ground:                     # drawn second, so leaves can spill over the edges
            if maze.cost(tile) in (IVY, RUBBLE):
                (self.paint_ivy if maze.cost(tile) == IVY else self.paint_rubble)(tile)
        shade = pygame.Surface(area.size, pygame.SRCALPHA)
        long = 0.42 * s                         # the sun is low in the north west
        for x, y in walls:
            x, y = x * s + pad - area.x, y * s + pad - area.y
            pygame.draw.polygon(shade, (10, 16, 28, 84), [
                (x, y), (x + s, y), (x + s + long, y + long), (x + s + long, y + s + long),
                (x + long, y + s + long), (x, y + s)])
        big.blit(shade, area)
        for tile in walls:
            self.paint_wall(tile)
        big.blit(self.grain, area, area, pygame.BLEND_MULT)
        big.set_clip(None)
        small = pygame.Rect(area.x // SHARP, area.y // SHARP, area.width // SHARP, area.height // SHARP)
        self.picture.blit(pygame.transform.smoothscale(big.subsurface(area), small.size), small)

    def base(self, x, y):
        """Where a corner of the grid touches the ground."""
        return (x * self.s + self.pad * SHARP, y * self.s + self.pad * SHARP)

    def roof(self, x, y):
        """The same corner at the top of the wall: higher, and leaning outwards."""
        bx, by = self.base(x, y)
        return (bx + (x - self.maze.width / 2) * self.lean, by - self.lift + (y - self.maze.height / 2) * self.lean)

    def paint_ground(self, tile):
        rng, s = random.Random(hash(tile)), self.s
        x, y = self.base(*tile)
        glade = tile in self.maze.glade
        shade = rng.randint(-7, 7)
        pygame.draw.rect(self.big, [c + shade for c in (GRASS if glade else EARTH)], (x, y, s, s))
        for _ in range(26 if glade else 5):
            px, py = x + rng.random() * s, y + rng.random() * s
            if glade:                           # blades of grass
                colour = rng.choice([(112, 156, 72), (70, 110, 48), (136, 172, 84)])
                pygame.draw.line(self.big, colour, (px, py), (px + rng.uniform(-3, 3), py - s * 0.13), 2)
            else:                               # grit
                pygame.draw.circle(self.big, rng.choice([(160, 152, 132), (108, 102, 88)]), (px, py), s * 0.03)

    def leaf(self, rng, px, py, r):
        colour = rng.choice([(70, 128, 46), (92, 158, 56), (118, 186, 66), (150, 212, 84)])
        pygame.draw.circle(self.big, (26, 50, 28), (px + r * 0.4, py + r * 0.6), r)
        pygame.draw.circle(self.big, colour, (px, py), r)

    def paint_ivy(self, tile):
        rng, s = random.Random(hash(tile) + 1), self.s
        x, y = self.base(*tile)
        for _ in range(30):
            self.leaf(rng, x + rng.uniform(0, 1) * s, y + rng.uniform(0, 1) * s, s * rng.uniform(0.05, 0.10))

    def paint_rubble(self, tile):
        rng, s = random.Random(hash(tile) + 2), self.s
        x, y = self.base(*tile)
        pygame.draw.rect(self.big, (112, 92, 70), (x, y, s, s))
        for _ in range(11):
            px, py, r = x + rng.random() * s, y + rng.random() * s, s * rng.uniform(0.08, 0.18)
            turn = rng.random() * 6
            rock = [(math.cos(turn + i * 1.26) * r, math.sin(turn + i * 1.26) * r * 0.85) for i in range(5)]
            tone = rng.randint(-16, 16)
            for shift, colour in ((r * 0.35, (52, 42, 34)), (0, (136 + tone, 112 + tone, 86 + tone))):
                pygame.draw.polygon(self.big, colour, [(px + a + shift, py + b + shift) for a, b in rock])
            pygame.draw.polygon(self.big, (184 + tone, 158 + tone, 126 + tone),
                                [(px + a * 0.6 - r * 0.15, py + b * 0.6 - r * 0.2) for a, b in rock])

    def paint_wall(self, tile):
        (x, y), maze, big, s = tile, self.maze, self.big, self.s
        rng = random.Random(hash(tile) + 3)
        a, b, c, d = self.roof(x, y), self.roof(x + 1, y), self.roof(x + 1, y + 1), self.roof(x, y + 1)
        west, east, south, north = ((x - 1, y), (x + 1, y), (x, y + 1), (x, y - 1))
        if not self.is_wall(west) and d[0] > self.base(x, y)[0]:
            pygame.draw.polygon(big, STONE_WEST, [a, d, self.base(x, y + 1), self.base(x, y)])
        if not self.is_wall(east) and c[0] < self.base(x + 1, y)[0]:
            pygame.draw.polygon(big, STONE_EAST, [b, c, self.base(x + 1, y + 1), self.base(x + 1, y)])
        if not self.is_wall(south):
            pygame.draw.polygon(big, STONE_FRONT, [d, c, self.base(x + 1, y + 1), self.base(x, y + 1)])
        tone = rng.randint(-9, 9)
        pygame.draw.polygon(big, [v + tone for v in STONE], [a, b, c, d])
        if rng.random() < 0.5:                  # a joint between two blocks
            pygame.draw.line(big, (126, 131, 127), a, d, 2)
        if rng.random() < 0.5:
            pygame.draw.line(big, (126, 131, 127), a, b, 2)
        edge = max(2, s // 14)
        for near, start, end, colour in ((south, d, c, (120, 126, 122)), (east, b, c, (126, 132, 128)),
                                         (north, a, b, (206, 204, 186)), (west, a, d, (214, 208, 186))):
            if not self.is_wall(near):
                pygame.draw.line(big, colour, start, end, edge)
        for near in (west, east, south, north):  # ivy climbs the walls beside it
            if maze.cost(near) == IVY:
                for _ in range(9):
                    along, inward = rng.random(), rng.uniform(0, 0.34) ** 1.3
                    spot = {west: (inward, along), east: (1 - inward, along),
                            north: (along, inward), south: (along, 1.2 - inward)}[near]
                    px = a[0] + (b[0] - a[0]) * spot[0]
                    py = a[1] + (d[1] - a[1]) * spot[1]
                    self.leaf(rng, px, py, s * rng.uniform(0.04, 0.08))

    def is_wall(self, tile):
        x, y = tile
        return 0 <= x < self.maze.width and 0 <= y < self.maze.height and not self.maze.is_open(tile)


# --------------------------------------------------------------- small drawn things

pictures = {}                                   # drawn once, then reused


def sprite(name, size, draw):
    """Draw something at four times its size and shrink it, so its edges are smooth."""
    if (name, size) not in pictures:
        big = pygame.Surface((size * 4, size * 4), pygame.SRCALPHA)
        draw(big, size * 4)
        pictures[name, size] = pygame.transform.smoothscale(big, (size, size))
    return pictures[name, size]


def rounded(size, colour, radius):
    """A box with smooth round corners."""
    size = (int(size[0]), int(size[1]))
    key = ("box", size, colour, radius)
    if key not in pictures:
        big = pygame.Surface((size[0] * 4, size[1] * 4), pygame.SRCALPHA)
        big.fill((*colour[:3], 0))
        pygame.draw.rect(big, colour, big.get_rect(), border_radius=radius * 4)
        pictures[key] = pygame.transform.smoothscale(big, size)
    return pictures[key]


def soft_shadow(size, spread):
    """A blurred dark patch, for the ground under the model."""
    small = pygame.Surface((size[0] // 12 + 12, size[1] // 12 + 12), pygame.SRCALPHA)
    for ring in range(7):
        pygame.draw.rect(small, (6, 12, 14, 26 * ring), small.get_rect().inflate(-2 * ring, -2 * ring),
                         border_radius=8 - ring)
    return pygame.transform.smoothscale(small, (size[0] + 2 * spread, size[1] + 2 * spread))


def draw_thomas(image, n):
    pygame.draw.circle(image, INK, (n / 2, n / 2), n * 0.44)
    pygame.draw.circle(image, AMBER, (n / 2, n / 2), n * 0.35)
    pygame.draw.circle(image, (255, 250, 236), (n / 2, n / 2), n * 0.27)


def draw_griever(image, n, phase):
    """Eight jointed legs, a dark shell and red lights."""
    middle = n / 2
    for i in range(8):
        angle = math.tau * (i + 0.5) / 8
        swing = 0.22 * math.sin(math.tau * phase / 8 + i * math.pi / 2)
        knee = (middle + n * 0.31 * math.cos(angle + swing), middle + n * 0.31 * math.sin(angle + swing))
        foot = (middle + n * 0.47 * math.cos(angle - swing), middle + n * 0.47 * math.sin(angle - swing))
        for colour, thick in ((INK, 0.12), (RED, 0.065)):
            pygame.draw.line(image, colour, (middle, middle), knee, int(n * thick))
            pygame.draw.line(image, colour, knee, foot, int(n * thick * 0.8))
            pygame.draw.circle(image, colour, knee, n * thick * 0.5)
    pygame.draw.circle(image, INK, (middle, middle), n * 0.26)
    pygame.draw.circle(image, (150, 36, 30), (middle, middle), n * 0.21)
    pygame.draw.circle(image, (255, 196, 160), (middle, middle), n * 0.09)


def draw_arrow(image, n, way):
    dx, dy = way
    spot = [(n / 2 + (dx * a - dy * b) * n, n / 2 + (dy * a + dx * b) * n)
            for a, b in ((0.32, 0), (-0.02, 0.24), (-0.02, 0.07), (-0.30, 0.07),
                         (-0.30, -0.07), (-0.02, -0.07), (-0.02, -0.24))]
    pygame.draw.polygon(image, (*INK, 150), [(x + n * 0.04, y + n * 0.06) for x, y in spot])
    pygame.draw.polygon(image, CREAM, spot)


def from_numbers(array):
    """Turn an array of colours into a picture. 32 bits a pixel is the quickest kind to draw."""
    return pygame.surfarray.make_surface(array.astype(np.uint8)).convert(32)


def glow(radius, colour):
    """A soft round light, to be added to the picture."""
    key = ("glow", radius, colour)
    if key not in pictures:
        line = np.linspace(-1, 1, radius * 2)
        far = np.clip(1 - np.hypot(line[:, None], line[None, :]), 0, 1) ** 2.2
        pictures[key] = from_numbers(far[..., None] * np.array(colour))
    return pictures[key]


# ------------------------------------------------------------- one brain at work

class Pane:
    """One view of the maze with one brain running in it. The race uses four."""
    models = {}

    def __init__(self, maze, area, colour, title=None):
        self.maze, self.colour, self.title = maze, colour, title
        self.size = size = max(4, int(min(area.width / (maze.width + 0.7), area.height / (maze.height + 0.9))))
        self.left = area.x + (area.width - size * maze.width) // 2
        self.top = area.y + (area.height - size * maze.height) // 2 + size // 5
        if (id(maze), size) not in Pane.models:       # the four race panes share one model
            Pane.models = {k: m for k, m in Pane.models.items() if m.maze is maze}
            Pane.models[id(maze), size] = Model(maze, size)
        self.model = Pane.models[id(maze), size]
        self.outline = self.model.outline.move(self.left - self.model.pad, self.top - self.model.pad)
        self.when = np.zeros((maze.width, maze.height), np.float32)   # the step each tile was checked at
        self.lost = self.when.copy()           # the step each tile turned out to be a dead end
        self.taken, self.step, self.result, self.shown = 0, None, None, 0
        self.light = None                      # brightness now; it drifts to what it should be
        self.lit = pygame.Surface(self.outline.size, 0, 32)      # the model with that light on it
        self.lit_for = None
        self.floors, self.floors_for = [], None         # open tiles, and the version of the model they belong to
        self.thomas_at = self.griever_at = None
        self.frame, self.lamps = 0, {}

    def take(self, step):
        """Remember what this Step showed us."""
        self.step = step
        self.taken += 1
        if step.tile and step.kind != "move":
            self.when[step.tile] = self.taken
            if step.kind == "dead end":
                self.lost[step.tile] = self.taken

    def copy_progress(self, other):
        """Carry on from another Pane. Used when the window changes size."""
        for name in ("when", "lost", "taken", "step", "result", "shown", "light", "frame"):
            setattr(self, name, getattr(other, name))
        if self.light is not None:
            self.sky = other.sky

    def centre(self, tile):
        """The middle of the part of a tile you can see: the wall below hides a little of it."""
        return (self.left + (tile[0] + 0.5) * self.size, self.top + (tile[1] + 0.5 - 0.14) * self.size)

    # ---- light

    def target_light(self, tab, brain, heat):
        """The light falling on every tile, on top of the light from the sky."""
        maze, step = self.maze, self.step
        light = np.zeros((maze.width, maze.height, 3), np.float32)

        def add(tile, colour, strength):
            light[tile] += np.array(colour, np.float32) / 255 * strength

        if tab in ("RUN", "RACE"):              # the newest tiles shine brightest
            fresh = 0 if self.result else 0.7 * np.exp((self.when - self.taken) / 10)
            light += ((self.when > 0) * (0.55 + fresh))[..., None] * np.array(self.colour, np.float32) / 255
            if not self.result:
                light[(self.lost > 0) & (self.taken - self.lost < 12)] = np.array(RED) / 255 * 1.3
        if heat:
            hottest = max(heat.values())
            for tile, p in heat.items():
                add(tile, YELLOW if brain == "Hidden Markov Model" else RED, 1.6 * math.sqrt(p / hottest))
        if maze.exit:
            self.shine(light, maze.exit, MINT, 1.2, 1.5)
        for griever in self.grievers(tab, brain):
            self.shine(light, griever, RED, 0.9, 1.2)
        thomas = self.thomas(brain)
        if tab not in ("BUILD", "RACE") and brain != "Hidden Markov Model" and thomas and step:
            self.shine(light, thomas, AMBER, 0.9, 2.4)
        return light

    def shine(self, light, tile, colour, strength, reach):
        """Light runs along the corridors and fades. It does not pass through walls."""
        key = (tile, reach, self.maze.exit)
        if key not in self.lamps:
            if len(self.lamps) > 40:
                self.lamps.clear()
            away = distances(self.maze, tile) if self.maze.is_open(tile) else {tile: 0}
            self.lamps[key] = [(t, math.exp(-d / reach)) for t, d in away.items() if d < reach * 4]
        colour = np.array(colour, np.float32) / 255 * strength
        for t, share in self.lamps[key]:
            light[t] += colour * share

    def draw_model(self, screen, tab, brain, heat):
        """The stone model with the light on it. Only painted again when something changed."""
        sky = np.array(SKY[tab][1 if self.step else 0], np.float32)
        target = self.target_light(tab, brain, heat)
        if self.light is None:
            self.light, self.sky = target, sky
        self.light = self.light + (target - self.light) * 0.22
        self.sky = self.sky + (sky - self.sky) * 0.08         # dusk falls slowly
        self.model.refresh()                    # BUILD knocks walls down while we watch
        now = np.vstack([self.light.reshape(-1, 3), self.sky, np.full((1, 3), self.model.version)])
        if self.lit_for is None or self.frame % 2 and np.abs(now - self.lit_for).max() > 0.006:
            self.lit_for = now
            self.paint_light()
        screen.blit(self.lit, self.outline)

    def paint_light(self):
        self.lit.blit(self.model.picture, (0, 0), self.model.outline)
        left, top = self.left - self.outline.x, self.top - self.outline.y
        size, lift = self.size, int(self.size * 0.36)
        floor = (np.clip(self.light, 0, 1.6) * 115).astype(int).tolist()
        if self.floors_for != self.model.version:           # BUILD opens new tiles while we watch
            self.floors = [(t, not self.maze.is_open((t[0], t[1] + 1))) for t in self.maze.open_tiles()]
            self.floors_for = self.model.version
        for (x, y), hidden in self.floors:      # `hidden`: the wall below covers part of this tile
            colour = floor[x][y]
            if max(colour) > 3:
                box = (left + x * size, top + y * size, size - 1, size - 1 - lift * hidden)
                self.lit.fill(colour, box, special_flags=pygame.BLEND_ADD)

        # The walls catch the light of the tiles beside them.
        edge = np.pad(self.light, ((2, 2), (2, 2), (0, 0)))
        near = sum(np.roll(edge, shift, axis) for shift in (1, -1) for axis in (0, 1)) / 4
        sheet = np.clip(self.sky + edge * 0.5 + near * 0.35, 0, 1)[1:-1, 1:-1] * 255
        sheet = pygame.transform.smoothscale(from_numbers(sheet), self.model.picture.get_size())
        self.lit.blit(sheet, (0, 0), self.model.outline, special_flags=pygame.BLEND_MULT)

    # ---- everything else

    def draw_shadow(self, ground):
        shadow = soft_shadow(self.outline.size, self.size)
        ground.blit(shadow, (self.outline.x - self.size * 0.6, self.outline.y - self.size * 0.4))

    def draw(self, screen, tab, brain, font):
        step, size, maze = self.step, self.size, self.maze
        self.frame += 1
        self.draw_model(screen, tab, brain, step.heat if step else None)

        if maze.exit:
            pulse = 0.5 + 0.5 * math.sin(self.frame / 18)
            self.add_glow(screen, maze.exit, int(size * (2.2 + 0.4 * pulse)), (60, 150, 92))
        if step and step.arrows:
            covered = set(self.route())
            for tile, way in step.arrows.items():
                if tile in covered:
                    continue
                self.stamp(screen, self.centre(tile),
                           sprite(("arrow", way), int(size * 0.8), lambda i, n, w=way: draw_arrow(i, n, w)))
        thomas = self.thomas(brain)
        if thomas:                              # he glides, but keeps up with a gold line that is still growing
            spot, growing = self.centre(thomas), self.result and self.shown < len(self.result["path"])
            self.thomas_at = spot if growing else self.glide(self.thomas_at, spot)
        self.draw_route(screen)
        if step and step.tile and not self.result:     # the tile being looked at right now
            colour = {"check": CREAM, "dead end": RED, "backtrack": AMBER}[step.kind]
            x, y = self.centre(step.tile)
            box = pygame.Rect(0, 0, size, size * 0.86)
            box.center = (x, y)
            pygame.draw.rect(screen, colour, box, max(2, size // 9), border_radius=size // 6)
        for i, griever in enumerate(self.grievers(tab, brain)):
            spot = self.centre(griever)
            if step and step.griever:
                spot = self.griever_at = self.glide(self.griever_at, spot)
            phase = (self.frame // 5 + 3 * i) % 8
            self.stamp(screen, spot, sprite(("griever", phase), int(size * 1.8),
                                            lambda image, n: draw_griever(image, n, phase)))
        if tab != "BUILD" and thomas:
            self.add_glow(screen, None, int(size * 1.7), (110, 78, 34), self.thomas_at)
            self.stamp(screen, self.thomas_at, sprite("thomas", max(9, int(size * 0.92)), draw_thomas))
        for tile, (words, good) in (step.labels if step and step.labels else {}).items():
            picture = font.render(words.replace("-", "\u2013"), True, INK)
            box = picture.get_rect(center=self.centre(tile)).inflate(size // 3, size // 8)
            pygame.draw.rect(screen, INK, box.inflate(4, 4), border_radius=5)
            pygame.draw.rect(screen, MINT if good else (255, 128, 104), box, border_radius=4)
            screen.blit(picture, picture.get_rect(center=box.center))

    def draw_route(self, screen):
        points = [self.centre(tile) for tile in self.route()]
        if self.result and self.thomas_at and points:
            points[-1] = self.thomas_at
        for colour, thick in (((120, 66, 18), 0.30), ((255, 214, 130), 0.17)):
            wide = max(2, int(self.size * thick))
            for (ax, ay), (bx, by) in zip(points, points[1:]):
                if abs(ax - bx) > 1 and abs(ay - by) > 1:     # only while Thomas slides round a corner
                    pygame.draw.line(screen, colour, (ax, ay), (bx, by), wide)
                else:
                    box = pygame.Rect(min(ax, bx) - wide / 2, min(ay, by) - wide / 2,
                                      abs(ax - bx) + wide, abs(ay - by) + wide)
                    pygame.draw.rect(screen, colour, box)

    def glide(self, at, goal):
        """Slide towards the next tile. Jump if it is far away."""
        if at is None or math.dist(at, goal) > self.size * 3:
            return goal
        return (at[0] + (goal[0] - at[0]) * 0.35, at[1] + (goal[1] - at[1]) * 0.35)

    def stamp(self, screen, spot, picture):
        screen.blit(picture, (spot[0] - picture.get_width() / 2, spot[1] - picture.get_height() / 2))

    def add_glow(self, screen, tile, radius, colour, spot=None):
        x, y = spot or self.centre(tile)
        screen.blit(glow(radius, colour), (x - radius, y - radius), special_flags=pygame.BLEND_ADD)

    def route(self):
        """The gold line: the escape route once found, or the path walked so far."""
        if self.result and self.result["path"]:
            return self.result["path"][:self.shown]
        return list(self.step.path) if self.step else []

    def thomas(self, brain):
        if brain == "Hidden Markov Model" and self.step is None:
            return None                         # he is lost: we have not seen him yet
        if self.step and self.step.thomas and not self.result:
            return self.step.thomas
        route = self.route()
        return route[-1] if route else self.maze.start

    def grievers(self, tab, brain):
        if self.step and self.step.griever:
            return [self.step.griever]
        if tab == "CHASE" or brain == "Markov Chain":
            return self.maze.nests[:1]
        return self.maze.nests if tab in ("DOORS", "BUILD") else []
