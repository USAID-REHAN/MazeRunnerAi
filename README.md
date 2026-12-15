# Maze Runner AI

A function-based Python simulator that compares twelve AI techniques in one generated maze. The Pygame interface animates each decision and supports pausing, stepping, and racing the four search algorithms.

**Course:** AI Lab CS-344L · BSCS V, Section A · Fall 2026  
**Institution:** Air University, Islamabad

## Setup

```powershell
python -m pip install -e ".[test,docs]"
python main.py
```

Python 3.10–3.13 is supported. Run a repeatable maze with `python main.py 42`.

## Project structure

```text
MazeRunnerAi/
├── main.py                      # Application entry point
├── src/maze_runner/
│   ├── __init__.py              # Python package
│   ├── algorithms/
│   │   ├── __init__.py          # Algorithm package
│   │   ├── maze.py               # Maze model, backtracking, CSP
│   │   ├── search.py             # BFS, DFS, UCS, A*, race
│   │   ├── uncertainty.py        # Certainty factors, Markov chain, HMM
│   │   ├── planning.py           # MDP and value iteration
│   │   └── adversarial.py        # Minimax and alpha-beta
│   ├── ui/art.py                 # Maze rendering and animation
│   ├── recorder.py               # Measurements and CSV output
│   └── experiments.py            # Reproducible experiment runs
├── tests/                        # Automated project checks
├── report/                       # Final report and IEEE source assets
└── results/                      # Experiment data and charts
```

Algorithm implementations are function and generator based. `__init__.py` files mark importable Python packages; the application entry point stays in the root `main.py`.

## The twelve techniques

| Area | Techniques | Module |
|---|---|---|
| Maze generation | Backtracking, constraint satisfaction (CSP) | `algorithms/maze.py` |
| Search | BFS, DFS, uniform cost search (UCS), A* | `algorithms/search.py` |
| Uncertainty | Certainty factors, Markov chain, hidden Markov model (HMM) | `algorithms/uncertainty.py` |
| Risk planning | Markov decision process (MDP), value iteration | `algorithms/planning.py` |
| Adversarial search | Minimax, alpha-beta pruning | `algorithms/adversarial.py` |

## Run experiments

```powershell
python -m maze_runner.experiments
python -m maze_runner.experiments 20
```

The default run evaluates 100 seeded mazes and takes a few minutes. A 20-maze run writes to `results/quick/` and leaves the full results intact. Window runs are recorded in `results/runs.csv`.

## Run checks

```powershell
python -m pytest
```

## Experiment results

Search averages over 100 shared, seeded 31 × 31 Medium mazes:

| Algorithm | Tiles checked | Moves | Route cost | Solved |
|---|---:|---:|---:|---:|
| BFS | 381.6 | 34.3 | 51.6 | 100% |
| DFS | 267.2 | 142.6 | 211.5 | 100% |
| UCS | 361.9 | 36.0 | 47.5 | 100% |
| A* | 170.2 | 36.0 | 47.5 | 100% |

A* matched UCS's route cost while checking 53% fewer tiles on Medium mazes. Alpha-beta chose the same move as minimax in all 500 tested positions and checked 84% fewer positions at depth 10.

Escapes out of 100 mazes per setting (21 × 21):

| Technique | Medium | Simple rule | Neither | Hard | Simple rule | Neither |
|---|---:|---:|---:|---:|---:|---:|
| Markov chain | 97 | 98 | 89 | 95 | 94 | 82 |
| HMM | 100 | 14 | 21 | 100 | 11 | 16 |
| MDP | 100 | 100 | 85 | 99 | 95 | 64 |
| Alpha-beta | 84 | 83 | 72 | 83 | 81 | 65 |

The HMM's memory of past observations was essential in this trial. For the other techniques, a sensible simple rule came so close that 100 mazes cannot separate them (McNemar's test, `p_value` in `results/trials.csv`).

The other files in `results/` describe the mazes themselves (`dataset.csv`), the searches as mazes grow (`sizes.csv`), and what a careless MDP reward does (`reward.csv`).

## Modeling notes

- Maze sides are odd so walls and corridors can alternate. Requested sizes 10–50 are rounded up to 11–51.
- A maze's seed, size, and difficulty reproduce the same layout.
- The HMM sees the maze layout and noisy wall touches, but not Thomas's true location.
- The MDP models slips: 80% in the intended direction and 10% to either side. Its nest penalty scales up in larger mazes.
- In the chase, Thomas and the Griever move at the same speed, so some games end in a stand-off.
- The simulator records maze settings and scores, not personal data.

## Project documents

The final Word report is `report/Maze_Runner_AI_IEEE_Report.docx`. The IEEE source and assets are `report/main.tex`, `report/main.pdf`, and `report/figures/`.

The proposal PDF (`Maze_Runner_AI_Proposal.pdf`) and presentation (`Maze_Runner_AI.pptx`) are local files and are excluded from Git.

The project theme is a fan tribute to *The Maze Runner* by James Dashner and its film adaptations and is not affiliated with the rights holders. Claude was used to help write the program code, run experiments, and draft project documents.

## Controls

| Key | Action |
|---|---|
| 1–6 | Switch tabs |
| G | Generate a maze |
| Space | Start or pause |
| S | Step once |
| R | Reset the current maze |
| Esc | Quit |
