from __future__ import annotations

import heapq
from typing import Dict, List, Tuple

import numpy as np

from grid import SQRT2, Config, Coord, get_neighbors, in_bounds, is_free


def _reconstruct_path(
    came_from: Dict[Coord, Coord], start: Coord, goal: Coord
) -> List[Coord]:
    cur = goal
    path = [cur]
    while cur != start:
        cur = came_from[cur]
        path.append(cur)
    path.reverse()
    return path


def _heuristic(a: Coord, b: Coord, cfg: Config) -> float:
    """
    Admissible, consistent heuristic matched to the movement model.

    - 4-directional : Manhattan distance  (dx + dy)
    - 8-directional : Octile distance     (max + (sqrt2 - 1) * min)

    Both are exact on an obstacle-free grid, so they guide A* more tightly
    than straight-line (Euclidean) distance while still guaranteeing an
    optimal path.
    """
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if cfg.allow_diagonal:
        return max(dr, dc) + (SQRT2 - 1.0) * min(dr, dc)
    return float(dr + dc)


def heuristic_name(cfg: Config) -> str:
    return "Octile" if cfg.allow_diagonal else "Manhattan"


def astar(
    grid: np.ndarray,
    start: Coord,
    goal: Coord,
    cfg: Config,
) -> Tuple[List[Coord], List[Coord]]:
    """
    A* search.

    Ties in f are broken in favour of the node closest to the goal (lowest h).
    On grids many nodes share the same f; without this, A* fans out across
    all of them, much like Dijkstra. Preferring low h makes it push straight
    towards the goal instead. Any tie-breaking rule keeps A* optimal, because
    the heuristic is consistent.

    Returns
    -------
    path     : list of Coords from start to goal (empty if no path found)
    explored : list of Coords in the order they were expanded
    """
    if not in_bounds(grid, start) or not in_bounds(grid, goal):
        raise ValueError("Start or goal is out of grid bounds.")
    if not is_free(grid, start) or not is_free(grid, goal):
        return [], []

    # heap entries: (f, h, insertion counter, coord)
    #   f       : g + h, the main priority
    #   h       : tie-breaker, prefer nodes closer to the goal
    #   counter : final tie-breaker (FIFO), keeps ordering deterministic
    heap: List[Tuple[float, float, int, Coord]] = []
    counter = 0

    came_from: Dict[Coord, Coord] = {}
    g: Dict[Coord, float] = {start: 0.0}
    closed: set = set()
    explored: List[Coord] = []

    h_start = _heuristic(start, goal, cfg)
    heapq.heappush(heap, (h_start, h_start, counter, start))

    while heap:
        _, _, _, current = heapq.heappop(heap)

        if current in closed:
            continue
        closed.add(current)
        explored.append(current)

        if current == goal:
            return _reconstruct_path(came_from, start, goal), explored

        for nxt, step_cost in get_neighbors(grid, current, cfg):
            tentative_g = g[current] + step_cost
            if tentative_g < g.get(nxt, float("inf")):
                came_from[nxt] = current
                g[nxt] = tentative_g
                counter += 1
                h = _heuristic(nxt, goal, cfg)
                heapq.heappush(heap, (tentative_g + h, h, counter, nxt))

    return [], explored


def dijkstra(
    grid: np.ndarray,
    start: Coord,
    goal: Coord,
    cfg: Config,
) -> Tuple[List[Coord], List[Coord]]:
    """
    Dijkstra's algorithm (A* without a heuristic — uniform cost search).

    Returns
    -------
    path     : list of Coords from start to goal (empty if no path found)
    explored : list of Coords in the order they were expanded
    """
    if not in_bounds(grid, start) or not in_bounds(grid, goal):
        raise ValueError("Start or goal is out of grid bounds.")
    if not is_free(grid, start) or not is_free(grid, goal):
        return [], []

    heap: List[Tuple[float, int, Coord]] = []
    counter = 0

    came_from: Dict[Coord, Coord] = {}
    dist: Dict[Coord, float] = {start: 0.0}
    visited: set = set()
    explored: List[Coord] = []

    heapq.heappush(heap, (0.0, counter, start))

    while heap:
        d, _, current = heapq.heappop(heap)

        if current in visited:
            continue
        visited.add(current)
        explored.append(current)

        if current == goal:
            return _reconstruct_path(came_from, start, goal), explored

        for nxt, step_cost in get_neighbors(grid, current, cfg):
            nd = d + step_cost
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                came_from[nxt] = current
                counter += 1
                heapq.heappush(heap, (nd, counter, nxt))

    return [], explored
