"""Puts every figure the report needs into report/figures/, drawn by the real app.

Run:  python experiments.py
      python docs/make_report_figures.py
"""
import shutil

import pygame

from make_proposal import ROOT, picture, window_shot

FIGURES = ROOT / "report" / "figures"
MEDIUM = (21, 21, "Medium")


def collect():
    pygame.init()
    FIGURES.mkdir(parents=True, exist_ok=True)
    made = {f"run_{name}": picture("RUN", brain, (31, 31, "Medium"), 34)
            for name, brain in {"bfs": "BFS", "dfs": "DFS", "ucs": "UCS", "astar": "A*"}.items()}
    made["markov"] = picture("NIGHT", "Markov Chain", MEDIUM, 7, 10)
    made["hmm"] = picture("NIGHT", "Hidden Markov Model", MEDIUM, 7, 15)
    made["mdp"] = picture("DOORS", "MDP", MEDIUM, 7)
    made["chase"] = picture("CHASE", "Alpha Beta", MEDIUM, 36)
    made["carve"] = picture("BUILD", "Backtracking", (31, 31, "Medium"), 34, 260)
    made["window"] = window_shot()
    for name, file in made.items():
        shutil.copy(file, FIGURES / f"{name}.jpg")
    for chart in ("search", "pruning", "trials"):
        shutil.copy(ROOT / "results" / f"{chart}.png", FIGURES / f"{chart}.png")
    print(f"Saved {len(made) + 3} figures in {FIGURES}")


if __name__ == "__main__":
    collect()
