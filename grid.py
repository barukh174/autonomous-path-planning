from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# (row, col)
Coord = Tuple[int, int]

SQRT2 = 1.41421356237


@dataclass(frozen=True)
class Config:
    allow_diagonal: bool = False
    avoid_corner_cutting: bool = True  # only relevant when allow_diagonal=True


def in_bounds(grid: np.ndarray, p: Coord) -> bool:
    r, c = p
    return 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]


def is_free(grid: np.ndarray, p: Coord) -> bool:
    r, c = p
    return grid[r, c] == 0


def get_neighbors(
    grid: np.ndarray, p: Coord, cfg: Config
) -> List[Tuple[Coord, float]]:
    r, c = p

    candidates: List[Tuple[Coord, float]] = [
        ((r - 1, c), 1.0),
        ((r + 1, c), 1.0),
        ((r, c - 1), 1.0),
        ((r, c + 1), 1.0),
    ]

    if cfg.allow_diagonal:
        candidates += [
            ((r - 1, c - 1), SQRT2),
            ((r - 1, c + 1), SQRT2),
            ((r + 1, c - 1), SQRT2),
            ((r + 1, c + 1), SQRT2),
        ]

    valid: List[Tuple[Coord, float]] = []
    for nxt, cost in candidates:
        if not in_bounds(grid, nxt) or not is_free(grid, nxt):
            continue

        # Prevent cutting through diagonal corners
        if cfg.allow_diagonal and cfg.avoid_corner_cutting:
            nr, nc = nxt
            if abs(nr - r) == 1 and abs(nc - c) == 1:
                if not (is_free(grid, (r, nc)) and is_free(grid, (nr, c))):
                    continue

        valid.append((nxt, cost))

    return valid
