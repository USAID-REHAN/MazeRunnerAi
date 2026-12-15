"""Maze Runner AI: the game window.

Run:  python main.py            (a random maze)
      python main.py 42         (maze number 42, the same every time)

Keys: 1-6 tabs, G new maze, Space start/pause, S step, R reset, Esc quit
"""
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")     # sharp text on every screen

import pygame

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from maze_runner.algorithms.maze import FLOOR, IVY, RUBBLE, Maze, check_rules, generate, odd_size
from maze_runner.algorithms.search import RUNNERS, path_cost, race
from maze_runner.recorder import BRAINS, make_row, measure, save
from maze_runner.ui.art import (AMBER, BRAIN_COLOUR, CREAM, INK, MINT, RED, Model, Pane, draw_griever, draw_thomas,
                                from_numbers, pictures, rounded, sprite)

WIDTH, HEIGHT = 1280, 760                      # the layout is designed at this size, then scaled to fit
SLATE, RAISED, LIT = (30, 42, 43), (47, 62, 62), (66, 84, 82)
SOFT, FAINT = (176, 188, 178), (126, 142, 136)

TABS = ["RUN", "BUILD", "NIGHT", "DOORS", "CHASE", "RACE"]
SIZES = [(10, 10, "Easy"), (21, 21, "Easy"), (21, 21, "Medium"), (31, 31, "Medium"),
         (35, 27, "Hard"), (41, 41, "Hard"), (50, 50, "Hard")]
START_SPEED = {"RUN": 60, "BUILD": 120, "NIGHT": 6, "DOORS": 12, "CHASE": 6, "RACE": 60}   # steps a second
SLOWEST, FASTEST = 1, 1000
FIRST_BRAIN = {"RUN": "A*", "BUILD": "Backtracking", "NIGHT": "Certainty Factors", "DOORS": "MDP",
               "CHASE": "Alpha Beta", "RACE": "RACE"}
WORK_LABEL = {"Backtracking": "steps", "CSP": "tries", "Hidden Markov Model": "turns", "MDP": "sweeps",
              "Minimax": "positions", "Alpha Beta": "positions"}
FULL_NAME = {"BFS": "Breadth First Search", "DFS": "Depth First Search", "UCS": "Uniform Cost Search",
             "A*": "A* Search", "CSP": "Constraint Satisfaction", "MDP": "Markov Decision Process",
             "RACE": "Four brains, one maze"}
ABOUT = {
    "BFS": "Spreads out in rings, one step at a time. Fewest moves, but walks right through ivy and rubble.",
    "DFS": "Dashes down one corridor until stuck, then backs up. Finds a way, rarely a good one.",
    "UCS": "Always grows the cheapest route so far. Guaranteed cheapest path.",
    "A*": "Cost so far plus a smart guess of the distance left. Same best path, far less searching.",
    "Backtracking": "Knock down a random wall and keep going. Boxed in? Walk back along the gold trail.",
    "CSP": "Tries places for the Exit (E) and the Griever nests (N) until every rule holds.",
    "Certainty Factors": "Runners leave notes about doubtful corridors. CF rules merge them into one belief.",
    "Markov Chain": "The Griever's next step depends only on where it is now. Red shows where it will probably be.",
    "Hidden Markov Model": "Thomas is lost. He feels the walls around him, and his touch is sometimes wrong. "
                           "Yellow shows where he might be.",
    "MDP": "The stone is wet: 80% as aimed, 10% slip left, 10% slip right. Every tile gets its best arrow.",
    "Minimax": "Thomas picks the move that is best for him if the Griever always answers perfectly.",
    "Alpha Beta": "Same answer as Minimax, but it skips lines of play that cannot change the result.",
    "RACE": "Every Runner checks one tile per tick. First to the exit wins.",
}


class App:
    def __init__(self, seed=None):
        pygame.init()
        pygame.display.set_caption("Maze Runner AI")
        desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
        share = min(desk_w * 0.9 / WIDTH, desk_h * 0.85 / HEIGHT)
        self.screen = pygame.display.set_mode((int(WIDTH * share), int(HEIGHT * share)), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()
        self.tab, self.brain, self.size = "RUN", "A*", SIZES[3]
        self.speed = START_SPEED[self.tab]
        self.dragging = False
        self.buttons = []                      # (rectangle, what to do), rebuilt every frame
        self.scores = {}                       # what each brain scored on this maze
        self.seed = random.randrange(1_000_000) if seed is None else seed
        self.fit_window()
        self.reset()

    # ---- running a brain

    def reset(self):
        """Same maze again, nothing searched yet."""
        self.maze = generate(*self.size, self.seed)
        self.running, self.owed, self.thinking = False, 0.0, 0.0
        self.generator, self.count, self.tick, self.standings = None, 0, 0, {}
        self.kinds = {}                        # how often each kind of Step came up
        self.message, self.panes = "", {}
        self.buttons = []                      # the old ones may belong to another tab
        self.make_panes()

    def fit_window(self):
        """Fit everything to the window. The maze takes the left, the controls the right."""
        width, height = self.screen.get_size()
        self.unit = min(width / WIDTH, height / HEIGHT)
        self.fonts = {}
        pictures.clear()                       # they were drawn for the old window size
        gap = self.px(26)
        square = height - 2 * gap
        panel = int(min(max(width - square - 3 * gap, self.px(440)), self.px(540)))
        self.panel = pygame.Rect(width - panel - gap, gap, panel, square)
        self.maze_area = pygame.Rect(gap, gap, self.panel.x - 2 * gap, square)
        self.backdrop = self.make_backdrop(width, height)
        self.key_tiles = self.make_key_tiles()

    def make_panes(self):
        """One view of the maze, or four for the race."""
        old, gap = self.panes, self.px(26)
        if self.tab == "RACE":
            title = self.px(30)
            w, h = (self.maze_area.width - gap) // 2, (self.maze_area.height - gap // 2) // 2
            self.panes = {}
            for i, (name, (brain, _)) in enumerate(RUNNERS.items()):
                x, y = self.maze_area.x + (i % 2) * (w + gap), self.maze_area.y + (i // 2) * (h + gap // 2)
                self.panes[name] = Pane(self.maze, pygame.Rect(x, y + title, w, h - title),
                                        BRAIN_COLOUR[brain], (name, brain))
        else:
            self.panes = {"only": Pane(self.maze, self.maze_area, BRAIN_COLOUR.get(self.brain, AMBER))}
        self.ground = self.backdrop.copy()
        for pane in self.panes.values():
            pane.draw_shadow(self.ground)
        for name in old:                       # the window changed size: carry on where we were
            self.panes[name].copy_progress(old[name])

    def px(self, n):
        return int(n * self.unit)

    def finished(self):
        return all(pane.result for pane in self.panes.values())

    def advance(self):
        """Ask the brain for its next Step. Only thinking time is counted."""
        if self.finished():
            self.running = False
            return
        if self.generator is None:
            self.generator = race(self.maze) if self.tab == "RACE" else BRAINS[self.tab][self.brain](self.maze)
        started = time.perf_counter()
        try:
            news, result = next(self.generator), None
        except StopIteration as stop:
            news, result = None, stop.value
        self.thinking += (time.perf_counter() - started) * 1000
        if self.tab == "RACE":
            self.race_news(news, result)
        elif result is None:
            self.panes["only"].take(news)
            self.count += news.kind not in ("move", "backtrack")
            self.kinds[news.kind] = self.kinds.get(news.kind, 0) + 1
            self.message = news.note
        else:
            self.finish(result)

    def race_news(self, news, result):
        if news:
            self.tick, steps, self.standings = news
            for name, step in steps.items():
                self.panes[name].take(step)
            for name, runner in self.standings.items():
                self.panes[name].result = runner
            self.message = f"Tick {self.tick}"
        if self.finished():
            winner = min(self.standings, key=lambda n: self.standings[n]["tick"])
            self.message = f"{winner} is out first, at tick {self.standings[winner]['tick']}!"
            self.record([measure(brain, search, self.maze) for brain, search in RUNNERS.values()])

    def finish(self, result):
        pane = self.panes["only"]
        pane.result, self.count = result, result["checked"]
        pane.shown = 0 if self.tab == "RUN" else len(result["path"])
        self.message = result.get("note") or f"Escaped in {len(result['path']) - 1} moves."
        self.scores[self.brain] = (result["checked"], path_cost(self.maze, result["path"]))
        if self.tab == "RUN":                  # quick enough to measure again without drawing
            self.record([measure(self.brain, BRAINS["RUN"][self.brain], self.maze)])
        else:
            self.record([make_row(self.brain, self.maze, result, self.kinds, self.thinking)])

    def record(self, rows):
        try:
            save(rows)
        except PermissionError:
            self.message += "  (Score not saved: close runs.csv in Excel.)"

    # ---- buttons

    def choose_tab(self, tab):
        self.tab, self.speed = tab, START_SPEED[tab]
        self.brain = FIRST_BRAIN[tab]
        self.reset()

    def choose_brain(self, brain):
        self.brain = brain
        self.speed = 3 if brain == "CSP" else START_SPEED[self.tab]      # the CSP needs few tries
        self.reset()

    def choose_size(self, size):
        self.size, self.scores = size, {}
        self.reset()

    def generate(self):
        self.seed, self.scores = random.randrange(1_000_000), {}
        self.reset()

    def start(self):
        if self.finished():
            self.reset()
        self.running = True

    def pause(self):
        self.running = False

    def start_or_pause(self):
        self.pause() if self.running else self.start()

    def step(self):
        self.running = False
        self.advance()

    def click(self, position):
        for box, action in self.buttons:
            if box.collidepoint(position):
                if action == "slider":
                    self.dragging = True
                    self.drag(position)
                else:
                    action()
                return

    def drag(self, position):
        share = min(max((position[0] - self.slider.x) / self.slider.width, 0), 1)
        self.speed = SLOWEST * (FASTEST / SLOWEST) ** share

    def key(self, key):
        actions = {pygame.K_g: self.generate, pygame.K_s: self.step, pygame.K_r: self.reset,
                   pygame.K_SPACE: self.start_or_pause}
        if pygame.K_1 <= key <= pygame.K_6:
            self.choose_tab(TABS[key - pygame.K_1])
        elif key in actions:
            actions[key]()

    # ---- drawing helpers: all sizes are in layout units, and px() turns them into pixels

    def font(self, size):
        if size not in self.fonts:
            self.fonts[size] = pygame.font.SysFont("bahnschrift,segoeui,arial", max(8, self.px(size)))
        return self.fonts[size]

    def text(self, words, x, y, size=15, colour=CREAM, align="left"):
        """Write one line centred on height y. Gives back the box it fills."""
        font = self.font(size)
        picture = font.render(str(words).replace(" -", " \u2013"), True, colour)
        box = picture.get_rect(top=y - font.size("x")[1] // 2)       # keeps every word on the same line
        setattr(box, {"left": "left", "right": "right", "centre": "centerx"}[align], x)
        self.screen.blit(picture, box)
        return box

    def paragraph(self, words, x, y, width, size, colour):
        """Write wrapped lines from y downwards. Gives back where the next thing can go."""
        line, tall = "", self.px(size * 1.4)
        for word in words.split() + [None]:
            if word is None or self.font(size).size(f"{line} {word}")[0] > width:
                self.text(line, x, y + tall // 2, size, colour)
                line, y = "", y + tall
            line = f"{line} {word}".strip()
        return y

    def button(self, words, box, action, chosen=False, key=None):
        box = pygame.Rect(box)
        hover = box.collidepoint(pygame.mouse.get_pos())
        if chosen:
            colour, ink = (255, 206, 130) if hover else AMBER, INK
        else:
            colour, ink = LIT if hover else RAISED, CREAM
        self.screen.blit(rounded(box.size, colour, self.px(5)), box)
        if key:                                # the keyboard shortcut, quietly on the right
            self.text(words, box.x + self.px(14), box.centery, 16, ink)
            self.text(key, box.right - self.px(12), box.centery, 12, (110, 78, 36) if chosen else FAINT, "right")
        else:
            self.text(words, box.centerx, box.centery, 15, ink, "centre")
        self.buttons.append((box, action))

    def make_backdrop(self, width, height):
        """The ground the model stands on: dark slate, a little lighter behind the maze."""
        across = np.linspace(0, 1, 64)[:, None]
        down = np.linspace(0, 1, 64)[None, :]
        light = np.clip(1 - np.hypot(across - 0.32, down - 0.45), 0, 1)[..., None]
        sheet = np.array(SLATE) * 0.72 + np.array((24, 34, 32)) * light
        return pygame.transform.smoothscale(from_numbers(sheet), (width, height))

    def make_key_tiles(self):
        """Little samples of each kind of ground, cut out of a tiny painted maze."""
        size = self.px(26)
        sample = Maze(11, 11)
        for x, kind in ((2, FLOOR), (6, IVY), (9, RUBBLE)):
            for tile in ((x + a, y) for a in (-1, 0, 1) for y in (1, 2, 3)):
                sample.set((min(tile[0], 10), tile[1]), kind)
        model = Model(sample, size)
        return [model.picture.subsurface((model.pad + x * size, model.pad + 2 * size, size, size)).copy()
                for x in (2, 6, 9)]

    # ---- drawing the window

    def draw(self):
        self.buttons = []
        self.screen.blit(self.ground, (0, 0))
        for pane in self.panes.values():
            if pane.title:
                self.draw_race_title(pane)
            pane.draw(self.screen, self.tab, self.brain, self.font(14))

        x, w = self.panel.x, self.panel.width
        u, y = self.px, self.panel.y
        self.draw_tabs(x, y + u(14), w)
        y += u(58)

        name = FULL_NAME.get(self.brain, self.brain)
        size = next(s for s in range(42, 10, -1) if self.font(s).size(name)[0] <= w or s == 11)
        self.text(name, x, y + u(22), size)
        y = self.paragraph(ABOUT[self.brain], x, y + u(52), w, 16, SOFT) + u(12)
        choices = list(BRAINS.get(self.tab, []))
        if len(choices) > 1:
            left, y = x, max(y, self.panel.y + u(168))     # so the buttons do not jump between brains
            for brain in choices:
                wide = self.font(15).size(brain)[0] + u(26)
                self.button(brain, (left, y, wide, u(34)), lambda b=brain: self.choose_brain(b), brain == self.brain)
                left += wide + u(6)
            y += u(54)

        gap = u(6)
        wide = (w - 3 * gap) / 4.6
        left = x
        controls = [("Pause" if self.running else "Start", self.start_or_pause, "Space", 1.6),
                    ("Step", self.step, "S", 0.9), ("Reset", self.reset, "R", 0.95),
                    ("New maze", self.generate, "G", 1.15)]
        for words, action, key, share in controls:
            self.button(words, (left, y, wide * share, u(44)), action, key == "Space", key)
            left += wide * share + gap
        y += u(68)

        y = self.draw_speed(x, y, w) + u(22)
        y = self.draw_sizes(x, y, w) + u(28)
        y = self.draw_stats(x, y, w) + u(16)
        self.paragraph(self.message or "Press Start, or Step to go one move at a time.", x, y, w, 17, CREAM)
        y += u(56)
        if self.tab == "RACE":
            self.draw_standings(x, y, w)
        elif self.tab == "BUILD":
            self.draw_rules(x, y)
        elif self.tab in ("RUN", "CHASE"):
            self.draw_scores(x, y, w)
        self.draw_key(x, self.panel.bottom - u(13))

    def draw_tabs(self, x, y, w):
        wide = w / len(TABS)
        for i, tab in enumerate(TABS):
            box = pygame.Rect(x + i * wide, y - self.px(17), wide, self.px(38))
            chosen = tab == self.tab
            hover = box.collidepoint(pygame.mouse.get_pos())
            word = self.text(tab.capitalize(), box.x, y, 18, CREAM if chosen or hover else FAINT)
            if chosen:
                pygame.draw.rect(self.screen, AMBER, (word.x, box.bottom - self.px(5), word.width, self.px(3)))
            self.buttons.append((box, lambda t=tab: self.choose_tab(t)))

    def draw_speed(self, x, y, w):
        u = self.px
        self.text("Speed", x, y, 15, SOFT)
        self.slider = pygame.Rect(x + u(64), y - u(2), w - u(170), u(4))
        knob = self.slider.x + self.slider.width * math.log(self.speed / SLOWEST) / math.log(FASTEST / SLOWEST)
        pygame.draw.rect(self.screen, LIT, self.slider, border_radius=u(2))
        pygame.draw.rect(self.screen, AMBER, (*self.slider.topleft, knob - self.slider.x, u(4)), border_radius=u(2))
        self.screen.blit(rounded((u(18), u(18)), CREAM, u(9)), (knob - u(9), self.slider.centery - u(9)))
        self.text(f"{self.speed:.0f} steps/s", x + w, y, 15, SOFT, "right")
        self.buttons.append((self.slider.inflate(u(20), u(28)), "slider"))
        return y + u(8)

    def draw_sizes(self, x, y, w):
        u = self.px
        for i, level in enumerate(("Easy", "Medium", "Hard")):
            left = x + [0, 0.285, 0.57][i] * w
            self.text(level, left, y + u(8), 14, SOFT)
            for size in (s for s in SIZES if s[2] == level):
                across, down = odd_size(size[0]), odd_size(size[1])
                words = str(across) if across == down else f"{across}×{down}"
                wide = u(46 if across == down else 62)
                self.button(words, (left, y + u(22), wide, u(30)), lambda s=size: self.choose_size(s),
                            size == self.size)
                left += wide + u(5)
        return y + u(52)

    def draw_stats(self, x, y, w):
        u = self.px
        if self.tab == "RACE":
            stats = [(f"{self.tick:,}", "ticks"), (len(self.standings), "of 4 out")]
        else:
            pane = self.panes["only"]
            walking = pane.step and pane.step.kind == "move"
            path = pane.result["path"] if pane.result else pane.step.path if walking else []
            work = self.count if pane.result or not pane.step or pane.step.checked is None else pane.step.checked
            stats = [(f"{work:,}", WORK_LABEL.get(self.brain, "tiles checked")),
                     (f"{self.thinking:,.1f}", "ms thinking")]
            if self.tab != "BUILD":            # nobody walks while the maze is being built
                stats[1:1] = [(max(len(path) - 1, 0), "moves"), (path_cost(self.maze, path), "cost")]
        for i, (value, label) in enumerate(stats):
            self.text(value, x + i * w * 0.27, y + u(14), 32, AMBER if i == 0 else CREAM)
            self.text(label, x + i * w * 0.27, y + u(42), 14, SOFT)
        self.text(f"Maze {self.seed}", self.panel.right, self.panel.bottom - u(13), 14, FAINT, "right")
        return y + u(52)

    def draw_bar(self, x, y, w, name, share, colour, value, extra):
        """One row of a small bar chart: name, bar, value."""
        u = self.px
        self.text(name, x, y, 15, CREAM if value else FAINT)
        track = pygame.Rect(x + u(104), y - u(5), w - u(264), u(10))
        pygame.draw.rect(self.screen, RAISED, track, border_radius=u(2))
        if share:
            pygame.draw.rect(self.screen, colour, (*track.topleft, max(u(3), track.width * share), track.height),
                             border_radius=u(2))
        self.text(value or "not run yet", x + w - u(76 if value else 0), y, 15, CREAM if value else FAINT, "right")
        self.text(extra, x + w, y, 15, SOFT, "right")

    def draw_scores(self, x, y, w):
        """Every brain tried on this maze so far, side by side."""
        brains = list(BRAINS[self.tab])
        self.text(f"On this maze, by {WORK_LABEL.get(self.brain, 'tiles checked')}", x, y, 15, SOFT)
        most = max([self.scores[b][0] for b in brains if b in self.scores], default=1)
        for brain in brains:
            y += self.px(25)
            work, cost = self.scores.get(brain, (0, 0))
            self.draw_bar(x, y, w, brain, work / most, BRAIN_COLOUR.get(brain, AMBER),
                          f"{work:,}" if work else "", f"cost {cost}" if work else "")

    def draw_standings(self, x, y, w):
        order = sorted(RUNNERS, key=lambda n: self.standings.get(n, {"tick": 1e9})["tick"])
        last = max(self.tick, 1)
        for name in order:
            out = self.standings.get(name)
            ticks = out["tick"] if out else self.tick
            self.draw_bar(x, y, w, f"{name}, {RUNNERS[name][0]}", ticks / last, BRAIN_COLOUR[RUNNERS[name][0]],
                          f"out at {ticks}" if out else "running" if self.tick else "ready",
                          f"cost {out['cost']}" if out else "")
            y += self.px(27)

    def draw_rules(self, x, y):
        if not self.finished():
            return
        u = self.px
        for rule, holds in check_rules(self.maze).items():
            tick = [(x, y), (x + u(5), y + u(5)), (x + u(13), y - u(6))]
            cross = [(x, y - u(5)), (x + u(10), y + u(5)), (x + u(5), y), (x + u(10), y - u(5)), (x, y + u(5))]
            pygame.draw.lines(self.screen, MINT if holds else RED, False, tick if holds else cross, u(3))
            self.text(rule, x + u(24), y, 15)
            y += u(26)

    def draw_key(self, x, y):
        """Who is who, and what one step costs on each kind of ground."""
        u = self.px
        big = u(26)
        door = rounded((u(18), u(18)), MINT, u(3))
        rows = [[(sprite("thomas", big, draw_thomas), "Thomas"),
                 (sprite(("griever", 0), big + u(6), lambda image, n: draw_griever(image, n, 0)), "Griever"),
                 (door, "Exit")],
                [(tile, f"costs {cost}") for tile, cost in zip(self.key_tiles, (FLOOR, IVY, RUBBLE))]]
        for row, height in zip(rows, (y - u(36), y)):
            for i, (picture, words) in enumerate(row):
                left = x + i * u(104)
                self.screen.blit(picture, picture.get_rect(center=(left + big // 2, height)))
                self.text(words, left + big + u(8), height, 14, SOFT)

    def draw_race_title(self, pane):
        (name, brain), y = pane.title, pane.top - self.px(20)
        box = self.text(name, pane.left, y, 18)
        box = self.text(brain, box.right + self.px(8), y, 18, pane.colour)
        out = self.standings.get(name)
        if out:
            place = sorted(r["tick"] for r in self.standings.values()).index(out["tick"])
            self.text(["1st out", "2nd", "3rd", "4th"][place], pane.left + pane.size * self.maze.width, y, 16,
                      MINT if place == 0 else SOFT, "right")

    # ---- the main loop

    def update(self, seconds):
        for pane in self.panes.values():       # let the gold route grow along the maze
            if pane.result:
                pane.shown = min(pane.shown + 1, len(pane.result["path"]))
        if self.running:
            self.owed += seconds * self.speed
            deadline = time.perf_counter() + 0.02          # never freeze the window
            while self.owed >= 1 and self.running and time.perf_counter() < deadline:
                self.owed -= 1
                self.advance()
            self.owed = min(self.owed, 1)

    def run(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if event.type == pygame.KEYDOWN:
                    self.key(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.click(event.pos)
                elif event.type == pygame.MOUSEBUTTONUP:
                    self.dragging = False
                elif event.type == pygame.MOUSEMOTION and self.dragging:
                    self.drag(event.pos)
                elif event.type == pygame.VIDEORESIZE:
                    self.screen = pygame.display.get_surface()
                    self.fit_window()
                    self.make_panes()
            self.update(self.clock.tick(60) / 1000)
            self.draw()
            pygame.display.flip()


if __name__ == "__main__":
    number = sys.argv[1] if len(sys.argv) > 1 else None
    if number and not number.isdecimal():
        sys.exit("The maze number must be a whole number, like this: python main.py 42")
    App(int(number) if number else None).run()
