"""Builds Maze_Runner_AI_Proposal.pdf. Every figure is drawn by the real app.

Needs reportlab and the Calibri and Arial fonts that come with Windows.

Run:  python -m pip install reportlab
      python experiments.py
      python docs/make_proposal.py
"""
import csv
import os
import sys
import tempfile
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"        # draw pictures without opening a window
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pygame
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Flowable, Frame, Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)

import main
from maze import finish, generate
from recorder import BRAINS
from search import path_cost

FONTS = Path("C:/Windows/Fonts")
for name, file in {"Body": "calibri.ttf", "Body-Bold": "calibrib.ttf", "Body-Italic": "calibrii.ttf",
                   "Head": "arialbd.ttf"}.items():
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-Bold")

INK, MUTED, GREEN, GOLD = HexColor("#22272b"), HexColor("#5f6a72"), HexColor("#3f7a2a"), HexColor("#e8a33d")
TINT, LINE, NIGHT = HexColor("#f1f4ef"), HexColor("#d5dbd2"), HexColor("#121619")
WIDE = A4[0] - 44 * mm

BODY = ParagraphStyle("body", fontName="Body", fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=6)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=9.5, leading=12, spaceAfter=0)
CELL_HEAD = ParagraphStyle("cellhead", parent=CELL, fontName="Body-Bold", textColor=white)
CAPTION = ParagraphStyle("caption", parent=BODY, fontSize=9, leading=11.5, textColor=MUTED, spaceBefore=3, spaceAfter=10)
H1 = ParagraphStyle("h1", fontName="Head", fontSize=16, leading=20, textColor=GREEN, spaceBefore=12, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName="Head", fontSize=11.5, leading=15, textColor=INK, spaceBefore=8, spaceAfter=3)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=3)

FOLDER = Path(tempfile.mkdtemp())


# -------------------------------------------------------------------- figures

def picture(tab, brain, size, seed, steps=None, pixels=900):
    """Run a brain for some steps (None = to the end) and save what the app would draw."""
    maze = generate(*size, seed)
    box = pygame.Rect(0, 0, pixels, pixels * maze.height // maze.width)
    pane = main.Pane(maze, box, main.BRAIN_COLOUR.get(brain, main.AMBER))
    generator = BRAINS[tab][brain](maze)
    taken = 0
    while steps is None or taken < steps:
        try:
            pane.take(next(generator))
            taken += 1
        except StopIteration as stop:
            pane.result, pane.shown = stop.value, 10 ** 6
            break
    surface = pygame.Surface(box.size)
    pane.draw(surface, tab, brain, pygame.font.SysFont("bahnschrift", max(14, int(pane.size * 0.6))))
    surface = surface.subsurface(pane.outline.clip(box))          # only the maze, no empty edge
    file = FOLDER / f"{tab}{brain.replace('*', 'star')}{seed}{steps}{pixels}.jpg"
    pygame.image.save(surface, str(file))
    return str(file)


def window_shot():
    app = main.App(7)
    app.record = lambda rows: None             # a picture should not add a score
    app.screen = pygame.display.set_mode((main.WIDTH * 3 // 2, main.HEIGHT * 3 // 2))
    app.fit_window()
    for brain in ("BFS", "DFS", "UCS"):        # so the score bars have something to compare
        app.choose_brain(brain)
        while not app.finished():
            app.advance()
    app.choose_brain("A*")
    for _ in range(60):
        app.advance()
    app.draw()
    file = FOLDER / "window.jpg"
    pygame.image.save(app.screen, str(file))
    return str(file)


def row_of(pictures, captions, width=WIDE, gap=8):
    """Pictures side by side, each with its own caption."""
    each = (width - gap * (len(pictures) - 1)) / len(pictures)
    cells = []
    for file in pictures:
        w, h = pygame.image.load(file).get_size()
        cells.append(Image(file, each, each * h / w))
    table = Table([cells, [Paragraph(c, CAPTION) for c in captions]], colWidths=[each + gap] * len(pictures), hAlign="LEFT", spaceAfter=8)
    table.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), gap),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return table


class Pipeline(Flowable):
    """The architecture diagram from the deck."""

    def wrap(self, *_):
        return WIDE, 92

    def box(self, x, y, w, h, title, text):
        c = self.canv
        c.setFillColor(TINT)
        c.setStrokeColor(LINE)
        c.roundRect(x, y, w, h, 5, fill=1, stroke=1)
        c.setFillColor(INK)
        c.setFont("Body-Bold", 10)
        c.drawString(x + 7, y + h - 14, title)
        c.setFillColor(MUTED)
        c.setFont("Body", 8.5)
        for i, line in enumerate(text.split("\n")):
            c.drawString(x + 7, y + h - 26 - i * 10.5, line)

    def arrow(self, x1, y1, x2, y2):
        c = self.canv
        c.setStrokeColor(GOLD)
        c.setFillColor(GOLD)
        c.setLineWidth(1.6)
        c.line(x1, y1, x2 - 4, y2)
        p = c.beginPath()
        p.moveTo(x2, y2)
        p.lineTo(x2 - 6, y2 + 3.2)
        p.lineTo(x2 - 6, y2 - 3.2)
        p.close()
        c.drawPath(p, fill=1, stroke=0)
        c.setLineWidth(1)

    def draw(self):
        w = (WIDE - 3 * 22) / 4
        x = [i * (w + 22) for i in range(4)]
        self.box(x[0], 20, w, 52, "WICKED Builder", "Backtracking carver\nand CSP rules")
        self.box(x[1], 20, w, 52, "Maze World", "Grid, terrain costs,\nGriever nests")
        self.box(x[2], 20, w, 52, "Runner Brain", "Any of the twelve,\nsame interface")
        self.box(x[3], 50, w, 42, "Pygame Screen", "Draws every step")
        self.box(x[3], 0, w, 42, "Recorder", "CSV scores and charts")
        self.arrow(x[0] + w + 2, 46, x[1] - 2, 46)
        self.arrow(x[1] + w + 2, 46, x[2] - 2, 46)
        self.arrow(x[2] + w + 2, 50, x[3] - 2, 71)
        self.arrow(x[2] + w + 2, 42, x[3] - 2, 21)


class NameBox(Flowable):
    """A box that can be typed into in any PDF reader."""

    def __init__(self, name, width, hint):
        super().__init__()
        self.name, self.width, self.hint, self.height = name, width, hint, 16

    def wrap(self, *_):
        return self.width, self.height

    def draw(self):
        self.canv.acroForm.textfield(name=self.name, tooltip=self.hint, relative=True, x=0, y=0, width=self.width,
                                     height=self.height, fontSize=9, borderWidth=0.5, borderColor=LINE,
                                     fillColor=white, textColor=INK, forceBorder=True)


# ----------------------------------------------------------------- small parts

def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(*items):
    return [Paragraph(item, BULLET, bulletText="•") for item in items]


def table(rows, widths, head=True):
    total = sum(widths)
    cells = [[c if isinstance(c, Flowable) else p(str(c), CELL_HEAD if head and i == 0 else CELL) for c in row]
             for i, row in enumerate(rows)]
    result = Table(cells, colWidths=[WIDE * w / total for w in widths], repeatRows=1 if head else 0)
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN if head else TINT),
        ("ROWBACKGROUNDS", (0, 1 if head else 0), (-1, -1), [white, TINT]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return result


def read(filename):
    with open(ROOT / "results" / filename, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def cover(c, doc):
    width, height = A4
    c.drawImage(doc.cover, 0, 0, width, height, preserveAspectRatio=False)
    c.setFillColor(NIGHT)
    c.setFillAlpha(0.9)
    c.rect(0, height - 330, width, 250, fill=1, stroke=0)
    c.rect(0, 46, width, 66, fill=1, stroke=0)
    c.setFillAlpha(1)
    left = 22 * mm
    for text, y, font, size, colour in [
            ("PROJECT PROPOSAL", height - 122, "Head", 11, GOLD),
            ("MAZE RUNNER AI", height - 172, "Head", 42, white),
            ("Can Thomas think his way out of the Maze?", height - 206, "Body", 19, white),
            ("A Python simulator where twelve AI techniques run through freshly built", height - 244, "Body", 13, LINE),
            ("mazes, and we measure which one escapes best.", height - 262, "Body", 13, LINE),
            ("AI Lab Semester Project, CS-344L", height - 302, "Body-Bold", 12, GOLD),
            ("BSCS V, Section A, Fall 2026", 88, "Body-Bold", 13, white),
            ("Air University Islamabad", 68, "Body", 13, LINE)]:
        c.setFont(font, size)
        c.setFillColor(colour)
        c.drawString(left, y, text)


def footer(c, doc):
    c.setFont("Body", 9)
    c.setFillColor(MUTED)
    c.drawString(22 * mm, 12 * mm, "Maze Runner AI: Project Proposal")
    c.drawRightString(A4[0] - 22 * mm, 12 * mm, str(doc.page))


# ---------------------------------------------------------------- the document

def build():
    pygame.init()
    search = read("search_summary.csv")
    pruning = read("pruning.csv")
    trials = {(r["difficulty"], r["brain"], r["thinking"]): r for r in read("trials.csv")}
    by_name = {row["brain"]: row for row in search}
    count = len(read("search_runs.csv")) // 4
    story = [NextPageTemplate("page"), PageBreak()]

    story += [
        p("1. Summary", H1),
        p("In <i>The Maze Runner</i>, Thomas wakes in a clearing called the Glade, in the middle of a stone maze "
          "whose walls move every night. He has no memory and he has to find the Exit. In our project his brain is an "
          "AI algorithm. We build twelve different brains from the course, drop them into the same freshly "
          "generated mazes, and measure how each one thinks and how well it escapes."),
        p("The result is a Python desktop app with six tabs. It builds a new maze at the click of a button, animates "
          "every decision, can be paused and stepped one move at a time, and scores every brain under the same "
          "conditions. A working version already runs all twelve techniques, and the figures in this proposal are "
          "drawn by it."),

        p("2. Problem and objectives", H1),
        p("Search, probability and planning algorithms are usually taught one at a time on small examples. That makes "
          "it hard to see how they differ or when one is the better choice. One shared maze solves this: the problem "
          "stays the same and only the thinking changes."),
        *bullets(
            "<b>Build a fair maze every run</b>, from 10 × 10 to 50 × 50, with slow ground, Grievers and a guaranteed "
            "way out.",
            "<b>Implement twelve AI techniques from scratch</b>, with no ready-made pathfinding or AI library.",
            "<b>Show the thinking.</b> Animate every tile checked, every dead end and every step back.",
            "<b>Compare fairly.</b> Same maze, same start, same Exit, averaged over 100 or more mazes."),

        p("3. The maze world", H1),
        p("The maze is a grid. Each open tile has a cost, which is what separates a short route from a cheap one."),
        table([["Tile", "Meaning", "Cost of a step"],
               ["Stone wall", "Blocks the way", "Not allowed"], ["Open path", "Normal ground", "1"],
               ["Ivy", "Thick vines slow Thomas down", "3"], ["Rubble", "Broken stone, hard to cross", "5"],
               ["The Glade", "Safe clearing in the centre, where Thomas starts", "1"],
               ["The Exit", "The only way out, always on the outer wall", "1"],
               ["Griever", "The hunter, used in the NIGHT, DOORS and CHASE trials", "Ends the run"]], [2, 6, 2.4]),
        Spacer(1, 4),
        p("Walls and corridors alternate, so the sides of the grid must be odd. An even size is rounded up: 10 "
          "becomes 11 and 50 becomes 51.", CAPTION),
    ]

    # ---- trials
    maze_size, seed = (31, 31, "Medium"), 34
    maze = generate(*maze_size, seed)
    results = {name: finish(brain(maze)) for name, brain in BRAINS["RUN"].items()}
    story += [
        p("4. Five trials, twelve techniques", H1),
        table([["Trial", "Question", "Techniques"],
               ["1. Run the Maze", "How do I find the Exit?", "BFS, DFS, UCS, A*"],
               ["2. WICKED Builds", "How do we make a fair maze?", "Backtracking, CSP"],
               ["3. Night in the Maze", "What if I cannot be sure?", "Certainty Factors, Markov Chain, Hidden Markov Model"],
               ["4. Doors Closing", "What if my moves can go wrong?", "Markov Decision Process"],
               ["5. Griever Chase", "What if something hunts me?", "Minimax, Alpha Beta Pruning"],
               ["Bonus: Runner Race", "Who gets out first?", "BFS, DFS, UCS and A* side by side"]], [2.4, 3, 4.4]),
        Spacer(1, 6),
        KeepTogether([
            p("Trial 1: Run the Maze", H2),
            p("All four brains keep a list of tiles to look at next. They differ only in which tile they take first. "
              "BFS takes the oldest, DFS the newest, UCS the cheapest so far, and A* the cheapest so far plus the grid "
              "distance left. That distance never overestimates, so A* keeps the cheapest route that UCS guarantees."),
            row_of([picture("RUN", name, maze_size, seed) for name in BRAINS["RUN"]],
                   [f"<b>{name}</b><br/>{r['checked']} tiles, {len(r['path']) - 1} moves, cost {path_cost(maze, r['path'])}"
                    for name, r in results.items()]),
            p("The same maze for all four. BFS finds the route with fewer moves, but it wades through ivy and rubble. UCS and "
              "A* walk further and pay less, and A* searches far fewer tiles to find it.")]),
        KeepTogether([
            p("Trial 2: WICKED Builds", H2),
            p("<b>Backtracking</b> carves the corridors. It knocks down random walls until it is boxed in, then walks "
              "back along its trail until a new direction opens. A few extra walls are then removed so there is more "
              "than one way out. A <b>constraint satisfaction problem</b> then places the Exit and the Griever nests. "
              "Its variables are the Exit and each nest. Its constraints are that the route length fits the "
              "difficulty, no nest is in or beside the Glade, nests keep apart, and no nest cuts off part of the maze. "
              "If no placement works, the maze is rebuilt."),
            row_of([picture("BUILD", "Backtracking", maze_size, seed, 90), picture("BUILD", "Backtracking", maze_size, seed, 260),
                    picture("BUILD", "Backtracking", maze_size, seed)],
                   ["Carve forward. The gold trail is the way back.", "Boxed in? Back up and try another way.",
                    "Finished, with the Exit and nests placed by the CSP."])]),
        KeepTogether([
            p("Trial 3: Night in the Maze", H2),
            *bullets(
                "<b>Certainty Factors.</b> Runners leave notes about corridors that may have shut. Two notes with CF "
                "0.6 and 0.5 merge into 0.6 + 0.5 × (1 − 0.6) = 0.8. Thomas takes the route he believes in and plans "
                "again if a note was wrong.",
                "<b>Markov Chain.</b> The Griever's next tile depends only on where it is now. Multiplying by the "
                "transition matrix forecasts where it will be, and Thomas avoids those tiles.",
                "<b>Hidden Markov Model.</b> Thomas knows the layout but not where he is. He feels the four walls "
                "around him, and each feel is wrong 10% of the time. The filter combines every feel with every step."),
            row_of([picture("NIGHT", "Certainty Factors", (21, 21, "Medium"), 7, 12),
                    picture("NIGHT", "Markov Chain", (21, 21, "Medium"), 7, 10),
                    picture("NIGHT", "Hidden Markov Model", (21, 21, "Medium"), 7, 1),
                    picture("NIGHT", "Hidden Markov Model", (21, 21, "Medium"), 7, 15)],
                   ["Merged beliefs: green is probably open, red probably shut.", "Where the Griever may be after 10 moves.",
                    "HMM, turn 1: Thomas could be almost anywhere.", "HMM, turn 15: 88% sure, and right."])]),
        KeepTogether([
            p("Trials 4 and 5: Doors Closing and the Griever Chase", H2),
            p("<b>Markov Decision Process.</b> The stone is wet. A move goes as aimed 80% of the time and slips left or "
              "right 10% each. The Exit is worth +100, a Griever nest −100, and each step costs 1, 3 or 5. Value "
              "iteration scores every tile and gives each one its best arrow. In mazes wider than 21 the nest penalty "
              "grows, because there the walk alone can cost more than 100."),
            p("<b>Minimax and Alpha Beta.</b> Thomas picks the move that is best for him, assuming the Griever always "
              "gives the worst possible answer. Alpha Beta returns the same move but stops checking a line of play as "
              "soon as it cannot change the result."),
            row_of([picture("DOORS", "MDP", (21, 21, "Medium"), 7), picture("CHASE", "Alpha Beta", (21, 21, "Medium"), 36)],
                   ["The MDP policy and Thomas's walk. Wherever he lands, he knows his next move.",
                    "A finished chase: Thomas takes 27 moves, not the 17 move shortcut, and escapes the Griever."], width=WIDE * 0.88)]),
    ]

    # ---- design
    story += [
        KeepTogether([
            p("5. System design", H1), Pipeline(), Spacer(1, 8),
            p("Two choices keep the code small. The grid stores the cost of each tile directly, with 0 for a wall. And "
              "every brain is a Python generator that hands over one step at a time. The screen draws each step, Pause "
              "simply stops asking, the Race asks four brains in turn, and the experiments run the same brains with no "
              "drawing at all.")]),
        KeepTogether([
            Image(window_shot(), WIDE, WIDE * main.HEIGHT / main.WIDTH),
            p("The app window: a tab for each trial, every brain and maze size one click away, live stats, and bars comparing the brains on this maze.", CAPTION)]),
        table([["Tool", "Used for"], ["Python 3", "All code"], ["Pygame", "The window and animation"],
               ["NumPy", "Matrix maths for the Markov Chain and HMM"], ["Matplotlib", "Result charts"],
               ["CSV files", "Experiment history"], ["pytest", "Automatic checks for all twelve techniques"],
               ["GitHub", "One shared repository"]], [2, 6]),
    ]

    # ---- evaluation
    last = pruning[-1]
    saving = 1 - float(by_name["A*"]["checked"]) / float(by_name["UCS"]["checked"])
    extra = float(by_name["BFS"]["cost"]) / float(by_name["UCS"]["cost"]) - 1
    longer = float(by_name["DFS"]["moves"]) / float(by_name["BFS"]["moves"])
    story += [
        KeepTogether([
            p("6. Evaluation and first results", H1),
            p("For each search run we record tiles checked, moves, cost, time, memory, dead ends, steps back and whether "
              f"Thomas got out. Every brain gets the same seeded mazes. These are the averages over {count} random "
              "31 × 31 mazes of Medium difficulty."),
            table([["Brain", "Tiles", "Moves", "Cost", "Time", "Memory", "Solved"]] +
                  [[f"<b>{r['brain']}</b>", f"{float(r['checked']):.0f}", f"{float(r['moves']):.1f}", f"{float(r['cost']):.1f}",
                    f"{float(r['time_ms']):.2f} ms", f"{float(r['memory_kb']):.0f} KB", f"{float(r['solved']):.0%}"] for r in search],
                  [1.2, 1, 1, 1, 1.2, 1.2, 1]),
            Spacer(1, 6),
            Image(str(ROOT / "results" / "search.png"), WIDE, WIDE * 0.335, kind="proportional")]),
        *bullets(
            f"<b>A*</b> finds the same cheapest cost as UCS while checking {saving:.0%} fewer tiles.",
            f"<b>BFS</b> uses the fewest moves but pays {extra:.0%} more, because it ignores ivy and rubble.",
            f"<b>DFS</b> always gets out, but its routes are about {longer:.0f} times longer."),
        KeepTogether([
            row_of([str(ROOT / "results" / "pruning.png"), str(ROOT / "results" / "trials.png")],
                   [f"Looking {last['depth']} moves ahead, Alpha Beta checks {float(last['saved_percent']):.0f}% fewer positions "
                    f"and picks the same move in {last['same_move'].replace('/', ' of ')} tests.",
                    "Escapes out of 100 mazes of 21 × 21 with each technique, with a common-sense rule, and with neither. On Medium "
                    f"mazes the HMM escapes {float(trials['Medium', 'HMM', 'technique']['escaped_percent']):.0f} and its "
                    f"simple rule {float(trials['Medium', 'HMM', 'simple rule']['escaped_percent']):.0f}."])]),
        p("Our idea presentation showed numbers from an earlier prototype: A* 168 tiles and UCS 359, and 95% fewer "
          "positions for Alpha Beta. The search figures here are close to those. The pruning figure is lower, and the "
          "measured one above is the one we will report. Times depend on the computer used."),
    ]

    # ---- plan
    keepers = [("Keeper of the Walls", "Maze builder, backtracking, CSP rules, difficulty levels"),
               ("Keeper of the Runners", "BFS, DFS, UCS, A*, Runner Race, metrics, 100-maze experiments"),
               ("Keeper of the Night", "Certainty Factors, Markov Chain, HMM, MDP"),
               ("Keeper of the Chase", "Minimax, Alpha Beta, Pygame window, putting it together")]
    story += [
        KeepTogether([
            p("7. Team and schedule", H1),
            p("Our group of four splits the work the way the Gladers do, with a Keeper for each job. Everyone commits to "
              "one repository and everyone can explain the whole project in the viva. Names and roll numbers can be "
              "typed straight into the boxes below."),
            table([["Role", "Work", "Name", "Roll number"]] +
                  [[f"<b>{role}</b>", work, NameBox(f"name{i}", 108, f"Name: {role}"), NameBox(f"roll{i}", 72, f"Roll number: {role}")]
                   for i, (role, work) in enumerate(keepers, start=1)], [2.3, 3.6, 2.6, 1.8])]),
        Spacer(1, 10),
        KeepTogether([
            table([["Dates", "Level", "Work"],
                   ["30 Nov to 6 Dec", "1. Core", "Maze builder and CSP, BFS, DFS, UCS, A*, animation and metrics"],
                   ["7 to 13 Dec", "2. Night", "Certainty Factors, Markov Chain, HMM, MDP with value iteration"],
                   ["14 to 18 Dec", "3. Chase", "Minimax and Alpha Beta, Runner Race, 100-maze experiments"],
                   ["19 to 21 Dec", "Report and demo", "IEEE report in LaTeX, README and clean repository, viva practice"]],
                  [1.8, 1.6, 6]),
            Spacer(1, 4),
            p("Each level works on its own before the next one starts. Due date: 21 December 2026.", CAPTION)]),

        KeepTogether([
            p("8. Risks", H1),
            table([["Risk", "What we do about it"],
                   ["The window takes too much time", "Every brain runs and is tested without the window"],
                   ["Large mazes are slow", "Work is spread over frames, one step at a time"],
                   ["A maze cannot meet the rules", "The CSP reports it and the maze is rebuilt"],
                   ["One lucky maze misleads us", "We report averages over 100 or more seeded mazes"]], [1, 1.6])]),
        KeepTogether([
            p("9. Ethics", H1),
            *bullets(
                "<b>Fair AI.</b> In the NIGHT trial a brain only gets what its senses give it, never the hidden truth.",
                "<b>Honest results.</b> Every brain runs on the same seeded mazes, and we report averages, including "
                "the runs where Thomas is caught.",
                "<b>Privacy and credit.</b> Only maze seeds and scores are saved. The theme is a credited fan tribute, "
                "and the use of AI tools is declared.",
                "<b>Built for Pakistani classrooms.</b> The app runs offline on ordinary lab PCs with free tools, with "
                "no GPU and no fast internet.",
                "<b>Beyond the maze.</b> The same ideas guide delivery robots and rescue drones. Our report will discuss "
                "what can go wrong when AI plans routes in the real world, and why people must stay in control.")]),
        KeepTogether([
            p("10. Deliverables", H1),
            *bullets("The Maze Runner AI app with all five trials and the Runner Race",
                     "Charts and tables from 100 or more mazes", "A GitHub repository with a README and tests",
                     "An IEEE format report in LaTeX", "A live demo and viva")]),
        KeepTogether([
            p("References", H1),
            *[p(f"[{i}] {text}", ParagraphStyle("ref", parent=BODY, fontSize=9.5, leading=12.5, leftIndent=18,
                                                firstLineIndent=-18, spaceAfter=3)) for i, text in enumerate([
                "S. Russell and P. Norvig, <i>Artificial Intelligence: A Modern Approach</i>, 4th ed. Pearson, 2020.",
                "P. E. Hart, N. J. Nilsson and B. Raphael, “A formal basis for the heuristic determination of minimum cost "
                "paths,” <i>IEEE Trans. Systems Science and Cybernetics</i>, vol. 4, no. 2, pp. 100–107, 1968.",
                "E. H. Shortliffe and B. G. Buchanan, “A model of inexact reasoning in medicine,” <i>Mathematical "
                "Biosciences</i>, vol. 23, pp. 351–379, 1975.",
                "L. R. Rabiner, “A tutorial on hidden Markov models and selected applications in speech recognition,” "
                "<i>Proceedings of the IEEE</i>, vol. 77, no. 2, pp. 257–286, 1989.",
                "J. Dashner, <i>The Maze Runner</i>. Delacorte Press, 2009."], start=1)]]),
    ]

    doc = BaseDocTemplate(str(ROOT / "Maze_Runner_AI_Proposal.pdf"), pagesize=A4, title="Maze Runner AI: Project Proposal",
                          author="BSCS V, Section A, Air University Islamabad", subject="AI Lab CS-344L semester project")
    doc.cover = picture("RUN", "A*", (35, 49, "Hard"), 3, pixels=1225)
    frame = Frame(22 * mm, 20 * mm, WIDE, A4[1] - 38 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("cover", [frame], onPage=cover), PageTemplate("page", [frame], onPage=footer)])
    doc.build(story)
    print("Saved Maze_Runner_AI_Proposal.pdf")


if __name__ == "__main__":
    build()
