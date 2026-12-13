# Maze Runner AI

Can Thomas think his way out of the Maze? A Python simulator where twelve AI
techniques run through freshly built mazes, animated step by step and scored fairly.

AI Lab CS-344L, BSCS V, Section A, Fall 2026, Air University Islamabad.

## Run it

You need Python 3.10, 3.11, 3.12 or 3.13. Pygame cannot be installed the easy way on 3.14 yet.

```
python -m pip install -r requirements.txt
python main.py
```

`python main.py 42` opens maze number 42, which is the same every time.

| Key | Action |
|---|---|
| 1 to 6 | Switch tab |
| G | Build a new maze |
| Space | Start or pause |
| S | One step at a time (useful in the viva) |
| R | Reset the same maze |
| Esc | Quit |

## The twelve techniques

| Tab | Techniques | File |
|---|---|---|
| RUN | BFS, DFS, UCS, A* | `search.py` |
| BUILD | Backtracking, CSP | `maze.py` |
| NIGHT | Certainty Factors, Markov Chain, Hidden Markov Model | `night.py` |
| DOORS | Markov Decision Process | `doors.py` |
| CHASE | Minimax, Alpha Beta Pruning | `chase.py` |
| RACE | BFS, DFS, UCS and A* side by side | `search.py` |

Every technique is written from scratch. Libraries are only used for drawing
(Pygame), matrix maths (NumPy), charts (Matplotlib) and testing (pytest).

## How the code works

Read the files in this order: `maze.py`, `search.py`, `night.py`, `doors.py`,
`chase.py`, `recorder.py`, `main.py`. `art.py` only holds the drawing of the maze, so
you can leave it for last.

Two ideas explain most of it:

1. **The grid stores the cost.** `0` is a wall, `1` floor, `3` ivy, `5` rubble.
2. **Every brain is a generator.** It `yield`s a `Step` each time it does
   something and `return`s its result at the end. The window draws each `Step`,
   the race lets four brains check one new tile each per tick, and the experiments run the same
   function with no drawing.

## Experiments and tests

```
python experiments.py
python -m pytest
```

The experiments take about two minutes and save tables and charts in `results/`.
For a quick look, `python experiments.py 20` uses 20 mazes and saves in
`results/quick/`, so the full results stay as they are.
Runs you finish in the window are added to `results/runs.csv`.

`docs/make_proposal.py` rebuilds the proposal PDF, with every figure drawn by the
app. It needs `pip install reportlab` and the fonts that come with Windows.

## The report

`report/main.tex` is the IEEE report and `report/main.pdf` is the compiled copy.
Fill in the four names and the AI-use sentence at the top of `main.tex`, then
compile it. The easy way is to zip the `report` folder and upload it to Overleaf.
After running the experiments again, `python docs/make_report_figures.py` refreshes
the report's pictures. The numbers in its text and tables are typed by hand.

Averages over 100 random 31 × 31 mazes, same mazes for every brain:

| Brain | Tiles checked | Moves | Cost | Solved |
|---|---|---|---|---|
| BFS | 382 | 34.3 | 51.6 | 100% |
| DFS | 267 | 142.6 | 211.5 | 100% |
| UCS | 362 | 36.0 | 47.5 | 100% |
| A* | 170 | 36.0 | 47.5 | 100% |

- A* finds the same cheapest cost as UCS with less than half the searching.
- Looking 10 moves ahead, Alpha Beta checks 84% fewer positions than Minimax and
  chose the same move in 100 of 100 tests.

Escapes out of 100 mazes of 21 × 21. "Simple" is a common-sense rule, such as walking
around the nests. "Neither" takes no precaution at all:

| Technique | Medium | Simple | Neither | Hard | Simple | Neither |
|---|---|---|---|---|---|---|
| Markov Chain | 97 | 98 | 89 | 95 | 94 | 82 |
| HMM | 100 | 14 | 21 | 100 | 11 | 16 |
| MDP | 100 | 100 | 85 | 99 | 95 | 64 |
| Alpha Beta | 84 | 83 | 72 | 83 | 81 | 65 |

The HMM is essential. The other three clearly beat taking no precaution, but a good
simple rule comes close to them.

## Good to know

- Walls and corridors alternate, so maze sides must be odd: 10 becomes 11 and 50
  becomes 51.
- In the CHASE, Thomas and the Griever are equally fast, so some chases end in a
  stand-off. Over 100 mazes Thomas escaped 84 times, was caught twice, and 14
  ended in a stand-off.
- In the HMM trial Thomas knows the layout of the maze but not where he is. The
  window shows his true position to us, never to the brain.
- The MDP uses the −100 nest reward from the proposal up to size 21. In larger
  mazes the walk alone can cost more than 100, so the penalty grows with size.

## Credit

The theme is a fan tribute to *The Maze Runner* by James Dashner and its films.
An AI assistant (Claude) was used to write the code, run the experiments and draft
the documents in this project.
