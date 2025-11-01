"""A small grid-world environment for tabular reinforcement learning."""
import random

MAP = [
    "###########",
    "#S..#.....#",
    "#.#.#.###.#",
    "#.#...#...#",
    "#.#####.#.#",
    "#.......#.#",
    "###.#####.#",
    "#...#.....#",
    "#.#.###.#.#",
    "#.#.....#G#",
    "###########",
]

ACTIONS = ["up", "down", "left", "right"]
DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


class GridWorld:
    def __init__(self, grid=MAP):
        self.grid = [list(row) for row in grid]
        self.start = self._find("S")
        self.goal = self._find("G")
        self.state = self.start

    def _find(self, ch):
        for r, row in enumerate(self.grid):
            for c, cell in enumerate(row):
                if cell == ch:
                    return (r, c)
        raise ValueError(f"no {ch} in map")

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        dr, dc = DELTAS[action]
        r, c = self.state
        nr, nc = r + dr, c + dc
        if self.grid[nr][nc] == "#":
            nr, nc = r, c  # bump into a wall, stay put
        self.state = (nr, nc)
        if self.state == self.goal:
            return self.state, 10.0, True
        return self.state, -0.1, False  # small step penalty encourages short paths

    def render(self, path=None):
        path = set(path or [])
        lines = []
        for r, row in enumerate(self.grid):
            line = ""
            for c, cell in enumerate(row):
                if (r, c) == self.state:
                    line += "@"
                elif (r, c) in path and cell == ".":
                    line += "*"
                else:
                    line += cell
            lines.append(line)
        return "\n".join(lines)
