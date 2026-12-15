"""The Recorder: measures every brain the same way and saves the scores.

Only maze seeds and scores are saved. No personal data.
"""
import csv
import time
import tracemalloc
from pathlib import Path

from .algorithms.adversarial import alpha_beta_chase, minimax_chase
from .algorithms.maze import backtracking, csp
from .algorithms.planning import mdp
from .algorithms.search import astar, bfs, dfs, path_cost, ucs
from .algorithms.uncertainty import certainty_factors, hidden_markov_model, markov_chain

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"

# tab -> brain name -> function. Every function takes a maze and yields Steps.
BRAINS = {
    "RUN":   {"BFS": bfs, "DFS": dfs, "UCS": ucs, "A*": astar},
    "BUILD": {"Backtracking": backtracking, "CSP": csp},
    "NIGHT": {"Certainty Factors": certainty_factors, "Markov Chain": markov_chain,
              "Hidden Markov Model": hidden_markov_model},
    "DOORS": {"MDP": mdp},
    "CHASE": {"Minimax": minimax_chase, "Alpha Beta": alpha_beta_chase},
}

COLUMNS = ["brain", "seed", "width", "height", "difficulty", "solved", "checked",
           "moves", "cost", "dead_ends", "backtracks", "time_ms", "memory_kb"]


def make_row(name, maze, result, counts, time_ms, memory_kb=""):
    return {"brain": name, "seed": maze.seed, "width": maze.width, "height": maze.height,
            "difficulty": maze.difficulty, "solved": result["solved"], "checked": result["checked"],
            "moves": max(len(result["path"]) - 1, 0), "cost": path_cost(maze, result["path"]),
            "dead_ends": counts.get("dead end", 0), "backtracks": counts.get("backtrack", 0),
            "time_ms": round(time_ms, 3), "memory_kb": memory_kb}


def run_and_count(brain, maze):
    """Run a brain with no drawing. Returns its result and how often each kind of Step came up."""
    counts = {}
    generator = brain(maze)
    while True:
        try:
            kind = next(generator).kind
            counts[kind] = counts.get(kind, 0) + 1
        except StopIteration as stop:
            return stop.value, counts


def measure(name, brain, maze):
    """Time and memory are measured in separate runs: tracing memory slows the code."""
    times = []
    for _ in range(3):                         # keep the best of three: less noise
        start = time.perf_counter()
        result, counts = run_and_count(brain, maze)
        times.append((time.perf_counter() - start) * 1000)
    tracemalloc.start()
    run_and_count(brain, maze)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return make_row(name, maze, result, counts, min(times), round(peak / 1024, 1))


def save(rows, filename="runs.csv", fresh=False):
    """Add rows to a CSV file in results/. fresh=True starts the file again."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / filename
    new = fresh or not path.exists()
    with open(path, "w" if new else "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)
    return path
