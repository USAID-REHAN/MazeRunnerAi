"""Fair experiments: every brain gets the same seeded mazes.

Run:  python -m maze_runner.experiments          (100 mazes, a few minutes)
      python -m maze_runner.experiments 20       (a quick look, saved apart in results/quick/)
Tables and charts are saved in results/.
"""
import random
import sys
from math import comb
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")                          # draw to files, no window needed
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from maze_runner import recorder
from maze_runner.algorithms.adversarial import Chase, alpha_beta, alpha_beta_chase, minimax, play
from maze_runner.algorithms.maze import (DIFFICULTY, DIRECTIONS, IVY, RUBBLE, Maze, Step, build, csp, distances,
                                         finish, generate, move)
from maze_runner.algorithms.planning import NEST_REWARD, follow, mdp, value_iteration
from maze_runner.algorithms.search import astar, path_cost, ucs
from maze_runner.algorithms.uncertainty import MAX_TURNS as LAST_TURN
from maze_runner.algorithms.uncertainty import certainty_factors, hidden_markov_model, markov_chain
from maze_runner.recorder import BRAINS, measure, save

BLUE, RED, GOLD, INK, GREY = "#2a7fb8", "#d63f34", "#e0a030", "#22272b", "#8b949b"
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})


def average(rows, name, column):
    return mean(row[column] for row in rows if row["brain"] == name)


def dataset_experiment(count):
    """What do the generated mazes look like? Averages for each size and difficulty."""
    summary = []
    for size in (21, 31):
        for level in DIFFICULTY:
            rows = []
            for seed in range(count):
                maze = Maze(size, size, level, seed)
                builds = sum(step.note.startswith("A few extra walls") for step in build(maze))
                tiles = maze.open_tiles()
                exits = [len(maze.neighbours(tile)) for tile in tiles]
                rows.append({"open_tiles": len(tiles),
                             "dead_ends": exits.count(1), "junctions": sum(n >= 3 for n in exits),
                             "ivy_percent": 100 * mean(maze.cost(t) == IVY for t in tiles),
                             "rubble_percent": 100 * mean(maze.cost(t) == RUBBLE for t in tiles),
                             "route_moves": distances(maze, maze.start)[maze.exit],
                             "csp_tries": finish(csp(maze))["checked"], "builds": builds})
            summary.append({"size": size, "difficulty": level,
                            **{column: round(mean(row[column] for row in rows), 1) for column in rows[0]},
                            "most_builds": max(row["builds"] for row in rows)})
    save(summary, "dataset.csv", fresh=True)
    return summary


def search_experiment(count):
    """BFS, DFS, UCS and A* on the same random 31 x 31 mazes."""
    rows = []
    for seed in range(count):
        maze = generate(31, 31, "Medium", seed)
        for name, brain in BRAINS["RUN"].items():
            rows.append(measure(name, brain, maze))
    save(rows, "search_runs.csv", fresh=True)

    columns = ["checked", "moves", "cost", "time_ms", "memory_kb", "dead_ends", "backtracks", "solved"]
    summary = [{"brain": name, **{c: round(average(rows, name, c), 2) for c in columns}}
               for name in BRAINS["RUN"]]
    save(summary, "search_summary.csv", fresh=True)

    figure, panels = plt.subplots(1, 3, figsize=(9, 3))
    for panel, (column, title) in zip(panels, [("checked", "Tiles checked"), ("moves", "Moves in the route"),
                                               ("cost", "Cost of the route")]):
        bars = panel.bar([r["brain"] for r in summary], [r[column] for r in summary], color=BLUE, width=0.6)
        panel.bar_label(bars, fmt="%.0f", padding=2)
        panel.margins(y=0.15)
        panel.set_title(title, fontsize=11)
        panel.set_yticks([])
        panel.spines["left"].set_visible(False)
        panel.tick_params(length=0)
    figure.suptitle(f"Average over {count} random 31 × 31 mazes (lower is better)", fontsize=10, color=GREY, y=0.02)
    figure.tight_layout()
    figure.savefig(recorder.RESULTS / "search.png", dpi=300, bbox_inches="tight")
    return summary


def pruning_experiment(count):
    """How many positions do Minimax and Alpha Beta check, and do they agree?"""
    rng = random.Random(0)
    scenes = []
    for seed in range(count):
        maze = generate(21, 21, "Medium", seed)
        scenes.append((maze, *rng.sample([t for t in maze.open_tiles() if t != maze.exit], 2)))
    summary = []
    for depth in (2, 4, 6, 8, 10):
        full, pruned, same = [], [], 0
        for maze, thomas, griever in scenes:
            a, b = Chase(maze), Chase(maze)
            same += minimax(a, thomas, griever, depth, True) == alpha_beta(b, thomas, griever, depth, True)
            full.append(a.checked)
            pruned.append(b.checked)
        summary.append({"depth": depth, "minimax": round(mean(full), 1), "alpha_beta": round(mean(pruned), 1),
                        "saved_percent": round(100 * (1 - sum(pruned) / sum(full)), 1),
                        "same_move": f"{same}/{count}"})
    save(summary, "pruning.csv", fresh=True)

    depths = [r["depth"] for r in summary]
    figure, panel = plt.subplots(figsize=(4.6, 2.9))
    for column, label, colour in (("minimax", "Minimax", RED), ("alpha_beta", "Alpha Beta", BLUE)):
        values = [r[column] for r in summary]
        panel.plot(depths, values, color=colour, linewidth=2, marker="o", markersize=7)
        panel.annotate(f"{label}\n{values[-1]:,.0f}", (depths[-1], values[-1]), xytext=(10, 0),
                       textcoords="offset points", va="center")
    panel.set_yscale("log")
    panel.set_xticks(depths)
    panel.set_xlim(1.6, 12.6)
    panel.set_ylim(top=20_000)                 # room for the label under the title
    panel.set_xlabel("Moves looked ahead")
    panel.set_title("Positions checked per decision (log scale)", fontsize=11, loc="left")
    panel.grid(axis="y", color="#e4e7e9", linewidth=0.8)
    panel.minorticks_off()
    figure.tight_layout()
    figure.savefig(recorder.RESULTS / "pruning.png", dpi=300)
    return summary


def difficulty_experiment(count):
    """Does A* keep its lead over UCS when the mazes get harder?"""
    summary = []
    for level in DIFFICULTY:
        ucs_tiles, astar_tiles, moves = [], [], []
        for seed in range(count):
            maze = generate(31, 31, level, seed)
            plain, guided = finish(ucs(maze)), finish(astar(maze))
            ucs_tiles.append(plain["checked"])
            astar_tiles.append(guided["checked"])
            moves.append(len(guided["path"]) - 1)
        summary.append({"difficulty": level, "ucs_tiles": round(mean(ucs_tiles), 1),
                        "astar_tiles": round(mean(astar_tiles), 1), "moves": round(mean(moves), 1),
                        "saved_percent": round(100 * (1 - sum(astar_tiles) / sum(ucs_tiles)), 1)})
    save(summary, "difficulty.csv", fresh=True)
    return summary


def size_experiment(count):
    """How does the work grow with the size of the maze?"""
    brains = BRAINS["RUN"]
    summary = []
    for size in (11, 21, 31, 41, 51):
        mazes = [generate(size, size, "Medium", seed) for seed in range(count)]
        tiles = {name: mean(finish(brain(maze))["checked"] for maze in mazes) for name, brain in brains.items()}
        summary.append({"size": size, "open_tiles": round(mean(len(maze.open_tiles()) for maze in mazes), 1),
                        **{name: round(value, 1) for name, value in tiles.items()},
                        "saved_percent": round(100 * (1 - tiles["A*"] / tiles["UCS"]), 1)})
    save(summary, "sizes.csv", fresh=True)

    sizes = [row["size"] for row in summary]
    figure, panel = plt.subplots(figsize=(4.6, 2.9))
    for name, colour, style, drop in (("BFS", GREY, "--", 4), ("UCS", RED, "-", -5), ("DFS", GOLD, "-", 0),
                                      ("A*", BLUE, "-", 0)):
        values = [row[name] for row in summary]
        panel.plot(sizes, values, color=colour, linestyle=style, linewidth=2, marker="o", markersize=5)
        panel.annotate(f"{name} {values[-1]:,.0f}", (sizes[-1], values[-1]), xytext=(8, drop),
                       textcoords="offset points", va="center")
    panel.set_xticks(sizes)
    panel.set_xlim(9, 61)
    panel.set_ylim(bottom=0)
    panel.set_xlabel("Width of the maze in tiles")
    panel.set_title("Tiles checked", fontsize=11, loc="left")
    panel.grid(axis="y", color="#e4e7e9", linewidth=0.8)
    figure.tight_layout()
    figure.savefig(recorder.RESULTS / "sizes.png", dpi=300)
    return summary


def reward_experiment(count):
    """What goes wrong when the MDP is given a careless reward?"""
    summary = []
    for size, reward, penalty, discount in ((21, "final", None, 1), (31, "final", None, 1),
                                            (31, "flat -100", NEST_REWARD, 1),
                                            (31, "flat -100, discount 0.99", NEST_REWARD, 0.99)):
        tiles, into_nest, nest_mazes, into_wall, stuck = 0, 0, 0, 0, 0
        for seed in range(count):
            maze = generate(size, size, "Hard", seed)
            _, policy, _ = finish(value_iteration(maze, penalty, discount))
            nests = sum(move(tile, way) in maze.nests for tile, way in policy.items())
            walls = [tile for tile, way in policy.items() if not maze.is_open(move(tile, way))]
            tiles, into_nest, nest_mazes = tiles + len(policy), into_nest + nests, nest_mazes + (nests > 0)
            into_wall += len(walls)
            # Beside a nest, leaning on a wall is clever: Thomas cannot slip into the nest.
            # Anywhere else it means he has decided to stand still.
            stuck += sum(not set(maze.neighbours(tile)) & set(maze.nests) for tile in walls)
        summary.append({"size": size, "reward": reward, "mazes": count, "arrows": tiles,
                        "into_a_nest": into_nest, "mazes_with_nest_arrows": nest_mazes,
                        "into_a_wall": into_wall, "standing_still": stuck})
    save(summary, "reward.csv", fresh=True)
    return summary


def localisation_experiment(count):
    """How often does the HMM know where Thomas is, turn by turn?"""
    errors = {turn: [] for turn in (1, 5, 10, 20, 30)}     # moves between the best guess and the truth
    for seed in range(count):
        maze = generate(21, 21, "Medium", seed)
        for turn, step in enumerate(hidden_markov_model(maze), start=1):
            if turn in errors and step.heat:       # heat is the belief the screen draws
                guess = max(step.heat, key=step.heat.get)
                errors[turn].append(distances(maze, guess)[step.thomas])
    summary = [{"turn": turn, "still_running": len(far),
                "exact_percent": round(100 * mean(e == 0 for e in far), 1),
                "within_2_percent": round(100 * mean(e <= 2 for e in far), 1),
                "median_error": median(far)} for turn, far in errors.items()]
    save(summary, "localisation.csv", fresh=True)
    return summary


# Two rivals for each technique. "Ignore" does nothing about the problem. "Simple"
# is the common-sense rule a person might use: it shows what the technique really adds.

def ignore_notes(maze):
    return certainty_factors(maze, careful=False)


def simple_notes(maze):
    """Keep away from every doubtful corridor, whatever its notes say."""
    return certainty_factors(maze, use_notes=False)


def ignore_forecast(maze):
    return markov_chain(maze, fear=lambda tile: 0)


def simple_forecast(maze):
    """Keep more than 6 moves away from where the Griever was seen."""
    away = distances(maze, maze.nests[0])
    return markov_chain(maze, fear=lambda tile: 20 if away[tile] <= 6 else 0)


def simple_touch(maze):
    """Same map and same touch, but no memory of earlier turns."""
    return hidden_markov_model(maze, remember=False)


def ignore_touch(maze):
    """Lost in the dark from the same tile as the HMM run, but only wandering at random."""
    rng = random.Random(maze.seed)
    away = distances(maze, maze.exit)
    walked = [rng.choice([tile for tile in maze.open_tiles() if away[tile] >= 8])]
    for _ in range(LAST_TURN):
        if walked[-1] == maze.exit:
            break
        walked.append(rng.choice(maze.neighbours(walked[-1])))
        yield Step(kind="move", thomas=walked[-1])
    solved = walked[-1] == maze.exit
    return {"solved": solved, "path": walked, "note": "Escaped" if solved else "Still lost at sunrise."}


def ignore_risk(maze, blocked=()):
    """Take the shortest way to the exit, as if there were no slips and no nests."""
    left = distances(maze, maze.exit, blocked)
    arrows = {tile: min(DIRECTIONS, key=lambda d: left.get(move(tile, d), 9999)) for tile in left}
    return follow(maze, arrows)


def simple_risk(maze):
    """Take the shortest way around the nests, but still forget about the slips."""
    return ignore_risk(maze, blocked=maze.nests)


def ignore_griever(maze):
    """Thomas takes the shortest way. The Griever still hunts with Alpha Beta."""
    def think(chase, thomas, griever, depth, thomas_turn):
        if thomas_turn:
            return 0, min(maze.neighbours(thomas), key=lambda tile: chase.to_exit[tile])
        return alpha_beta(chase, thomas, griever, depth, False)
    return play(maze, think)


def simple_griever(maze):
    """Look one move ahead: the shortest way, but never onto or next to the Griever."""
    def think(chase, thomas, griever, depth, thomas_turn):
        if not thomas_turn:
            return alpha_beta(chase, thomas, griever, depth, False)
        options = maze.neighbours(thomas)
        safe = [tile for tile in options if tile not in [griever, *maze.neighbours(griever)]]
        return 0, min(safe or options, key=lambda tile: chase.to_exit[tile])
    return play(maze, think)


def average_cost(mazes, results, chosen):
    return round(mean(path_cost(mazes[i], results[i]["path"]) for i in chosen), 1) if chosen else ""


def chance_of_luck(wins, losses):
    """Exact McNemar test: could a fair coin split the mazes this unevenly?

    Only mazes where one version escaped and the other did not tell us anything.
    """
    total = wins + losses
    return min(1, 2 * sum(comb(total, k) for k in range(min(wins, losses) + 1)) / 2 ** total)


def trials_experiment(count):
    """How often does Thomas escape with each technique, with a simple rule, and with neither?"""
    contenders = [("Certainty Factors", certainty_factors, simple_notes, ignore_notes),
                  ("Markov Chain", markov_chain, simple_forecast, ignore_forecast),
                  ("HMM", hidden_markov_model, simple_touch, ignore_touch),
                  ("MDP", mdp, simple_risk, ignore_risk),
                  ("Alpha Beta", alpha_beta_chase, simple_griever, ignore_griever)]
    summary = []
    for level in ("Medium", "Hard"):
        mazes = [generate(21, 21, level, seed) for seed in range(count)]
        for name, *brains in contenders:
            runs = {label: [finish(brain(maze)) for maze in mazes]
                    for label, brain in zip(("technique", "simple rule", "neither"), brains)}
            for label, results in runs.items():
                # A run that ends in a nest is short and cheap, so only compare costs
                # over the mazes where this version and the technique both escaped.
                both = [i for i in range(count) if results[i]["solved"] and runs["technique"][i]["solved"]]
                wins = sum(r["solved"] for r in runs["technique"]) - len(both)     # only the technique escaped
                losses = sum(r["solved"] for r in results) - len(both)             # only this version escaped
                escaped = sum(r["solved"] for r in results)
                lost = sum(r["note"].startswith(("Stand-off", "Still lost")) for r in results)
                summary.append({"difficulty": level, "brain": name, "thinking": label,
                                "escaped_percent": round(100 * escaped / count, 1),
                                "caught": count - escaped - lost, "unfinished": lost,
                                "both_escaped": len(both),
                                "cost": average_cost(mazes, results, both),
                                "technique_cost": average_cost(mazes, runs["technique"], both),
                                "only_technique": wins, "only_this": losses,
                                "p_value": "" if label == "technique" else f"{chance_of_luck(wins, losses):.2g}"})
    save(summary, "trials.csv", fresh=True)

    names = ["Markov Chain", "HMM", "MDP", "Alpha Beta"]     # Certainty Factors always escapes
    figure, panels = plt.subplots(1, 2, figsize=(4.6, 3.3), sharey=True)
    for panel, level in zip(panels, ("Medium", "Hard")):
        for label, text, colour, shift in (("technique", "Technique", BLUE, -0.27),
                                           ("simple rule", "Simple rule", GOLD, 0), ("neither", "Neither", GREY, 0.27)):
            values = [r["escaped_percent"] for name in names for r in summary
                      if (r["difficulty"], r["brain"], r["thinking"]) == (level, name, label)]
            bars = panel.barh([i + shift for i in range(len(names))], values, color=colour, height=0.25, label=text)
            panel.bar_label(bars, fmt="%.0f", padding=3, fontsize=8)
        panel.set_title(level, fontsize=10, loc="left")
        panel.set_yticks(range(len(names)), names)
        panel.set_xlim(0, 120)
        panel.set_xticks([])
        panel.spines["bottom"].set_visible(False)
        panel.tick_params(length=0)
    panels[0].invert_yaxis()
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(recorder.RESULTS / "trials.png", dpi=300)
    return summary


def show(title, rows):
    print(f"\n{title}")
    print("  ".join(f"{c:>22}" if i == 0 else f"{c:>15}" for i, c in enumerate(rows[0])))
    for row in rows:
        print("  ".join(f"{v!s:>22}" if i == 0 else f"{v!s:>15}" for i, v in enumerate(row.values())))


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    if count < 20:
        sys.exit("Use at least 20 mazes. With fewer, some averages have nothing to work with.")
    if count < 100:                            # never replace the full results with a quick look
        recorder.RESULTS /= "quick"
    show("DATASET", dataset_experiment(count))
    show("SEARCH: 31 x 31, Medium", search_experiment(count))
    show("SIZES: Medium", size_experiment(count))
    show("PRUNING: 21 x 21, Medium", pruning_experiment(count))
    show("DIFFICULTY: 31 x 31", difficulty_experiment(count))
    show("REWARD: Hard", reward_experiment(count))
    show("HMM: 21 x 21, Medium", localisation_experiment(count))
    show("TRIALS: 21 x 21", trials_experiment(count))
    print(f"\nTables and charts are in {recorder.RESULTS}")

