"""Trial 5: GRIEVER CHASE. Outsmart a hunter.

Techniques in this file: MINIMAX and ALPHA BETA PRUNING.

Thomas is MAX: he wants a high score. The Griever is MIN: it wants a low score.
They take turns, one tile each, and both look DEPTH moves ahead.
"""
from .maze import Step, distances

WIN = 1000
DEPTH = 6              # moves looked ahead, Thomas and Griever together
MAX_TURNS = 200


class Chase:
    """The rules of the chase: distances, legal moves and the score."""

    def __init__(self, maze):
        self.maze = maze
        self.to_exit = distances(maze, maze.exit)
        self.known = {}                        # tile -> distances from that tile
        self.checked = 0                       # positions looked at

    def gap(self, thomas, griever):
        """How many moves the Griever needs to reach Thomas."""
        if griever not in self.known:
            self.known[griever] = distances(self.maze, griever)
        return self.known[griever][thomas]

    def score(self, thomas, griever, depth):
        """How good is this position for Thomas?"""
        if thomas == griever:
            return -WIN - depth                # being caught sooner is worse
        if thomas == self.maze.exit:
            return WIN + depth                 # escaping sooner is better
        return min(self.gap(thomas, griever), 8) - 2 * self.to_exit[thomas]

    def is_over(self, thomas, griever):
        return thomas == griever or thomas == self.maze.exit


def minimax(chase, thomas, griever, depth, thomas_turn):
    """Look at every line of play. Returns (score, best move)."""
    chase.checked += 1
    if depth == 0 or chase.is_over(thomas, griever):
        return chase.score(thomas, griever, depth), None
    best_move = None
    if thomas_turn:
        best = -float("inf")
        for tile in chase.maze.neighbours(thomas):
            score, _ = minimax(chase, tile, griever, depth - 1, False)
            if score > best:
                best, best_move = score, tile
    else:
        best = float("inf")
        for tile in chase.maze.neighbours(griever):
            score, _ = minimax(chase, thomas, tile, depth - 1, True)
            if score < best:
                best, best_move = score, tile
    return best, best_move


def alpha_beta(chase, thomas, griever, depth, thomas_turn, alpha=-float("inf"), beta=float("inf")):
    """Same answer as minimax, but skip lines that cannot change it.

    alpha = the best Thomas is sure of, beta = the best the Griever is sure of.
    """
    chase.checked += 1
    if depth == 0 or chase.is_over(thomas, griever):
        return chase.score(thomas, griever, depth), None
    best_move = None
    if thomas_turn:
        best = -float("inf")
        for tile in chase.maze.neighbours(thomas):
            score, _ = alpha_beta(chase, tile, griever, depth - 1, False, alpha, beta)
            if score > best:
                best, best_move = score, tile
            alpha = max(alpha, best)
            if alpha >= beta:
                break                          # the Griever would never allow this
    else:
        best = float("inf")
        for tile in chase.maze.neighbours(griever):
            score, _ = alpha_beta(chase, thomas, tile, depth - 1, True, alpha, beta)
            if score < best:
                best, best_move = score, tile
            beta = min(beta, best)
            if alpha >= beta:
                break                          # Thomas would never allow this
    return best, best_move


def play(maze, think, depth=DEPTH):
    """Run the whole chase. Both sides use the same way of thinking."""
    chase = Chase(maze)
    thomas, griever = maze.start, maze.nests[0]
    walked = [thomas]
    for _ in range(MAX_TURNS):
        score, thomas = think(chase, thomas, griever, depth, True)
        walked.append(thomas)
        yield Step(kind="move", thomas=thomas, griever=griever, path=list(walked), checked=chase.checked,
                   note=f"Thomas: best score {score}. {chase.checked:,} positions checked")
        if not chase.is_over(thomas, griever):
            score, griever = think(chase, thomas, griever, depth, False)
            yield Step(kind="move", thomas=thomas, griever=griever, path=list(walked), checked=chase.checked,
                       note=f"Griever: best score {score}. {chase.checked:,} positions checked")
        if chase.is_over(thomas, griever):
            break
    solved = thomas == maze.exit and thomas != griever
    note = "Escaped!" if solved else "Caught by the Griever." if thomas == griever else "Stand-off until sunrise."
    return {"solved": solved, "path": walked, "checked": chase.checked, "note": note}


def minimax_chase(maze):
    return (yield from play(maze, minimax))


def alpha_beta_chase(maze):
    return (yield from play(maze, alpha_beta))
