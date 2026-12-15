# Maze Runner AI: Implementation Plan

**Course:** AI Lab CS-344L, BSCS V, Section A, Fall 2026, Air University Islamabad
**Source:** `Maze_Runner_AI.pptx` (the approved idea deck)
**Language:** Python 3.10 to 3.13
**Due:** 21 December 2026

## 1. What we are building

A Pygame app that builds a new maze every run and lets us swap the "brain" that
controls Thomas. Twelve AI techniques from the course are grouped into five
trials, plus a bonus race. Every run is animated and scored.

| Tab | Trial | Techniques |
|---|---|---|
| RUN | Run the Maze | BFS, DFS, UCS, A* |
| BUILD | WICKED Builds | Backtracking, CSP |
| NIGHT | Night in the Maze | Certainty Factors, Markov Chain, Hidden Markov Model |
| DOORS | Doors Closing | Markov Decision Process |
| CHASE | Griever Chase | Minimax, Alpha Beta Pruning |
| RACE | Runner Race (bonus) | BFS, DFS, UCS and A* side by side |

"Dijkstra's" on the cover poster is the same algorithm as UCS, so it is not
counted as a thirteenth technique.

## 2. Two ideas that keep it simple

**The grid stores the cost.** A maze is a list of rows of numbers:
`0` wall, `1` floor, `3` ivy, `5` rubble. "Is it open?" is `grid[y][x] > 0`, and
the cost of a step is the number itself.

**Every brain is a generator.** A brain is a function that takes a maze,
`yield`s a `Step` each time it does something, and `return`s a result.

```python
def bfs(maze):
    ...
    yield Step(tile=tile, kind="check")     # one thing happened
    ...
    return {"solved": True, "path": path, "checked": 432}
```

That single choice gives us most of the app for free:

- animation: call `next()` a few times per frame
- Pause and Step: stop calling `next()`, or call it once
- Runner Race: let four brains check one new tile each per tick (walking back is free)
- experiments: run the generator to the end with no drawing

## 3. Files

| File | What it holds | Keeper |
|---|---|---|
| `src/maze_runner/algorithms/maze.py` | Maze grid, backtracking builder, terrain, CSP, rule checks | Walls |
| `src/maze_runner/algorithms/search.py` | BFS, DFS, UCS, A*, race | Runners |
| `src/maze_runner/recorder.py` | Measures time and memory, writes CSV | Runners |
| `src/maze_runner/experiments.py` | 100-maze experiments and charts | Runners |
| `src/maze_runner/algorithms/uncertainty.py` | Certainty Factors, Markov Chain, HMM | Night |
| `src/maze_runner/algorithms/planning.py` | MDP with value iteration | Night |
| `src/maze_runner/algorithms/adversarial.py` | Minimax, Alpha Beta | Chase |
| `src/maze_runner/ui/art.py` | Paints the stone maze, its light and the characters | Chase |
| `main.py` | Pygame window: tabs, buttons, stats | Chase |
| `report/main.tex` | The IEEE report | Everyone |
| `tests/test_project.py` | Automatic checks for all twelve techniques | Everyone |

Libraries: Pygame (screen), NumPy (probability maths), Matplotlib (charts),
pytest (tests). No pathfinding or AI library is used. `heapq` and `deque` are
ordinary data structures from standard Python.

## 4. Rules for each part

### 4.1 Maze (`src/maze_runner/algorithms/maze.py`)

- Sizes run from 10 × 10 to 50 × 50. Walls and corridors alternate, so the grid
  needs odd sides. An even size is rounded up (10 becomes 11, 50 becomes 51).
- The Glade is a clearing in the centre. Thomas starts in the middle of it.
- **Backtracking** carves the corridors with an explicit stack, then removes a
  few extra walls so there is more than one way out.
- Ivy and rubble are added in patches, never inside the Glade.
- **CSP** chooses the Exit and the Griever nests:
  - variables: the exit and each nest
  - domains: outer-wall tiles for the exit, open tiles for the nests
  - constraints: route length fits the difficulty, no nest in or beside the
    Glade, nests keep apart, and a nest never cuts off part of the maze
  - if no assignment works, the maze is rebuilt
- `check_rules(maze)` then checks the four rules from the deck on the finished maze.
- The same seed always gives the same maze.

### 4.2 Search (`src/maze_runner/algorithms/search.py`)

| Brain | Frontier | Promise |
|---|---|---|
| BFS | queue | fewest moves |
| DFS | stack | finds a way, rarely a good one |
| UCS | priority queue on cost so far | cheapest route |
| A* | priority queue on cost so far + grid distance left | cheapest route, fewer tiles |

The A* heuristic is Manhattan distance. The cheapest tile costs 1, so it never
overestimates and A* stays optimal.

### 4.3 Night (`src/maze_runner/algorithms/uncertainty.py`)

- **Certainty Factors:** Runners leave notes about doubtful corridors. Notes are
  merged with the CF rules (0.6 and 0.5 give 0.8). Thomas plans through corridors
  he believes are open and re-plans if he meets a wall.
- **Markov Chain:** the Griever's next tile depends only on its current tile.
  Multiplying by the transition matrix gives a forecast heat map, and Thomas
  picks a route that avoids the hot tiles.
- **HMM:** Thomas wakes somewhere unknown. He knows the layout but not his
  position. Each turn the filter predicts (Markov step) and updates (noisy touch
  of the four walls around him).

### 4.4 Doors (`src/maze_runner/algorithms/planning.py`)

States are tiles and actions are the four directions. 80% goes as aimed, 10%
slips left, 10% slips right. Rewards: +100 exit, −100 nest (stronger in mazes over 21 wide), −1 / −3 / −5 per step
by terrain. Value iteration repeats until the values stop changing, then each
tile gets its best arrow. There is no discount factor: with one, a long walk to
the exit can look worse than standing still for ever.

### 4.5 Chase (`src/maze_runner/algorithms/adversarial.py`)

Thomas is MAX and the Griever is MIN. They take turns and look a fixed number of
moves ahead. Alpha Beta must return the same move as Minimax while checking
fewer positions.

### 4.6 Scoring (`src/maze_runner/recorder.py`, `src/maze_runner/experiments.py`)

Recorded for each search run: tiles, moves, cost, time, memory, dead ends,
backtracks, solved. Time and memory are measured without drawing, in separate
runs, because measuring memory slows the code down.

The experiments also describe the mazes themselves, repeat the searches at five
maze sizes, count what a careless MDP reward does, and work out whether each
trial's lead over its rivals could be luck (McNemar's test).

## 5. Build order

Each level works on its own before the next one starts.

| Level | Deck dates | Work | Done when |
|---|---|---|---|
| 1 Core | 30 Nov to 6 Dec | `src/maze_runner/algorithms/maze.py`, `src/maze_runner/algorithms/search.py`, `src/maze_runner/recorder.py`, RUN and BUILD tabs | Mazes pass all rules, A* cost equals UCS cost |
| 2 Night | 7 to 13 Dec | `src/maze_runner/algorithms/uncertainty.py`, `src/maze_runner/algorithms/planning.py`, NIGHT and DOORS tabs | Beliefs add up to 1, policy avoids nests |
| 3 Chase | 14 to 18 Dec | `src/maze_runner/algorithms/adversarial.py`, CHASE and RACE tabs, `src/maze_runner/experiments.py` | Alpha Beta agrees with Minimax, charts saved |
| Escape | 19 to 21 Dec | IEEE report, README, viva practice | Submitted |

## 6. Tests that matter

1. Every generated maze passes every rule, for all sizes and difficulties.
2. The same seed gives the same maze.
3. A* and UCS cost the same on many mazes. BFS never uses more moves than the others.
4. CF merging gives 0.8 for 0.6 and 0.5, and order does not matter.
5. Markov and HMM beliefs always add up to 1.
6. The MDP policy never aims straight into a nest on the test mazes. (Over 100 Hard
   mazes of 21 × 21, 9 of 20,681 arrows do. The report explains why.)
7. Alpha Beta picks the same move as Minimax with no more positions checked.
8. In the race, the tick a Runner gets out equals the tiles that brain checked.
9. Breaking a technique makes a test fail: for example, an HMM that peeks at
   Thomas's true tile, or an MDP that forgets the slips.

## 7. Fair play

- In NIGHT a brain never reads the hidden truth. It only gets notes, touch and
  the last sighting. The hidden state is used only to move the world along.
- Every brain is tested on the same seeds, and we report averages over 100 mazes.
- Each technique in NIGHT, DOORS and CHASE is compared with a common-sense rule, not
  only with doing nothing. Otherwise the technique would look better than it is.
- Only seeds and scores are saved. No personal data.

## 8. Risks

| Risk | What we do |
|---|---|
| Screen work takes over | Every brain runs and is tested without the screen |
| Big mazes are slow | Work is spread over frames, one `Step` at a time |
| A maze cannot satisfy the rules | CSP fails and the builder starts again |
| One lucky maze misleads us | Averages over 100 seeded mazes |
