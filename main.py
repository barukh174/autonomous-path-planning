from __future__ import annotations

import argparse
import statistics
import sys
import time
from typing import List, Optional, Sequence

import numpy as np

from grid import Config, Coord, in_bounds, is_free
from algorithms import astar, dijkstra, heuristic_name
from visualize import plot


# ── Default occupancy grid ────────────────────────────────────────────────────
# 0 = free cell   |   1 = obstacle
# 15 × 15 grid with corridors, dead-ends, and open spaces
# to make the behavioural difference between A* and Dijkstra clearly visible.
_GRID = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
    [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0],
    [0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0],
    [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0],
    [0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
]


def load_grid(path: str) -> np.ndarray:
    """
    Load an occupancy grid from a text file.

    One row per line; cells are 0 (free) or 1 (obstacle), separated by
    spaces and/or commas. Blank lines and lines starting with '#' are ignored.
    """
    rows: List[List[int]] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.replace(",", " ").split()
            if any(t not in ("0", "1") for t in tokens):
                raise ValueError(f"{path}:{lineno}: cells must be 0 or 1")
            rows.append([int(t) for t in tokens])

    if not rows:
        raise ValueError(f"{path}: grid file is empty")
    width = len(rows[0])
    for i, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(
                f"{path}: row {i + 1} has {len(row)} cells, expected {width}"
            )
    return np.array(rows, dtype=np.int8)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare A* and Dijkstra path planning on an occupancy grid.",
    )
    parser.add_argument(
        "--grid", metavar="FILE",
        help="text file with the occupancy grid (default: built-in 15×15 map)",
    )
    parser.add_argument(
        "--start", nargs=2, type=int, metavar=("ROW", "COL"),
        help="start cell (default: 0 0)",
    )
    parser.add_argument(
        "--goal", nargs=2, type=int, metavar=("ROW", "COL"),
        help="goal cell (default: bottom-right corner of the grid)",
    )
    parser.add_argument(
        "--diagonal", action="store_true",
        help="allow 8-directional movement (diagonal steps cost √2)",
    )
    parser.add_argument(
        "--allow-corner-cutting", action="store_true",
        help="with --diagonal, allow diagonal steps past obstacle corners",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="print the results only; do not open the plot window",
    )
    args = parser.parse_args(argv)

    if args.allow_corner_cutting and not args.diagonal:
        parser.error("--allow-corner-cutting only applies together with --diagonal")

    try:
        args.grid_array = (
            load_grid(args.grid) if args.grid else np.array(_GRID, dtype=np.int8)
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    rows, cols = args.grid_array.shape
    args.start = tuple(args.start) if args.start else (0, 0)
    args.goal = tuple(args.goal) if args.goal else (rows - 1, cols - 1)

    for name, cell in (("start", args.start), ("goal", args.goal)):
        if not in_bounds(args.grid_array, cell):
            parser.error(
                f"{name} {cell} is outside the {rows}×{cols} grid "
                f"(valid rows 0–{rows - 1}, cols 0–{cols - 1})"
            )
        if not is_free(args.grid_array, cell):
            parser.error(f"{name} {cell} is on an obstacle")

    return args


def _ensure_utf8_output() -> None:
    """
    The report uses box-drawing characters. When output is redirected on
    Windows, stdout/stderr fall back to a legacy code page (e.g. cp1252) that
    cannot encode them, which crashes the program — so switch to UTF-8.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None and (stream.encoding or "").lower() != "utf-8":
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def _run_timed(planner, grid, start, goal, cfg):
    """
    Run a planner and measure its typical runtime in milliseconds.

    A single run on a small grid takes well under a millisecond, which is too
    short to time reliably, so the planner is re-run (up to 50 times, ~0.25 s
    budget) and the median is reported.
    """
    t0 = time.perf_counter()
    result = planner(grid, start, goal, cfg)
    first = time.perf_counter() - t0

    repeats = max(5, min(50, int(0.25 / max(first, 1e-6))))
    samples = [first]
    for _ in range(repeats - 1):
        t0 = time.perf_counter()
        planner(grid, start, goal, cfg)
        samples.append(time.perf_counter() - t0)
    return result, statistics.median(samples) * 1000.0


def main(argv: Optional[Sequence[str]] = None) -> None:
    _ensure_utf8_output()
    args = parse_args(argv)

    grid = args.grid_array
    start: Coord = args.start
    goal: Coord = args.goal

    cfg = Config(
        allow_diagonal=args.diagonal,
        avoid_corner_cutting=not args.allow_corner_cutting,
    )

    # ── Run both planners ─────────────────────────────────────────────────────
    (path_a, explored_a), ms_a = _run_timed(astar, grid, start, goal, cfg)
    (path_d, explored_d), ms_d = _run_timed(dijkstra, grid, start, goal, cfg)

    # ── Console report ────────────────────────────────────────────────────────
    sep = "─" * 50
    print(f"\n{sep}")
    print("  Autonomous Path Planning — Results")
    print(sep)
    print(f"  Grid size : {grid.shape[0]} × {grid.shape[1]}")
    print(f"  Start     : {start}   Goal : {goal}")
    print(f"  Mode      : {'diagonal' if cfg.allow_diagonal else '4-directional'}")
    print(f"  Heuristic : {heuristic_name(cfg)} (A*)")
    print(sep)

    def _fmt(path, explored):
        steps = len(path) - 1 if path else "—"
        nodes = len(explored)
        return steps, nodes

    a_steps, a_nodes = _fmt(path_a, explored_a)
    d_steps, d_nodes = _fmt(path_d, explored_d)

    print(f"  {'Algorithm':<10} {'Path steps':>10}  {'Nodes explored':>14}  {'Time (ms)':>9}")
    print(f"  {'─'*10} {'─'*10}  {'─'*14}  {'─'*9}")
    print(f"  {'A*':<10} {str(a_steps):>10}  {a_nodes:>14}  {ms_a:>9.3f}")
    print(f"  {'Dijkstra':<10} {str(d_steps):>10}  {d_nodes:>14}  {ms_d:>9.3f}")

    if path_a and path_d and explored_a and explored_d:
        savings = (1 - len(explored_a) / len(explored_d)) * 100
        node_ratio = len(explored_d) / len(explored_a)
        print(sep)
        print(f"  A* explored {savings:.1f}% fewer nodes than Dijkstra"
              f" ({node_ratio:.1f}× fewer)")
        print(f"  and ran {ms_d / ms_a:.1f}× faster (median time, this machine).")

    print(f"{sep}\n")

    # ── Visualise ─────────────────────────────────────────────────────────────
    if not args.no_plot:
        plot(
            grid, start, goal, path_a, path_d, explored_a, explored_d,
            heuristic_label=heuristic_name(cfg),
        )


if __name__ == "__main__":
    main()
