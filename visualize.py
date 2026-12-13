from __future__ import annotations

from typing import List

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

from grid import Coord


# ── colour palette ────────────────────────────────────────────────────────────
_ASTAR_EXPLORED  = "#7EC8E3"   # light blue  – A* search footprint
_ASTAR_PATH      = "#0057A8"   # dark blue   – A* final path
_DIJKSTRA_EXPLORED = "#F4A460" # sandy brown – Dijkstra search footprint
_DIJKSTRA_PATH   = "#8B0000"   # dark red    – Dijkstra final path
_START_COLOR     = "#00C853"   # green
_GOAL_COLOR      = "#FF1744"   # red


def _draw_panel(
    ax: plt.Axes,
    grid: np.ndarray,
    start: Coord,
    goal: Coord,
    path: List[Coord],
    explored: List[Coord],
    title: str,
    explored_color: str,
    path_color: str,
) -> None:
    """Render one algorithm's result onto a single Axes."""

    # --- background grid (0=free white, 1=obstacle dark) --------------------
    cmap = ListedColormap(["#F5F5F5", "#2B2B2B"])
    ax.imshow(grid, cmap=cmap, origin="upper", vmin=0, vmax=1, zorder=0)

    # thin grid lines
    rows, cols = grid.shape
    for x in range(cols + 1):
        ax.axvline(x - 0.5, color="#CCCCCC", linewidth=0.4, zorder=1)
    for y in range(rows + 1):
        ax.axhline(y - 0.5, color="#CCCCCC", linewidth=0.4, zorder=1)

    # --- explored nodes -------------------------------------------------------
    if explored:
        ex_cols = [p[1] for p in explored]
        ex_rows = [p[0] for p in explored]
        ax.scatter(
            ex_cols, ex_rows,
            c=explored_color, s=55, marker="s", alpha=0.55,
            zorder=2, label=f"Explored  ({len(explored)} nodes)",
        )

    # --- final path -----------------------------------------------------------
    if path:
        p_cols = [p[1] for p in path]
        p_rows = [p[0] for p in path]
        ax.plot(
            p_cols, p_rows,
            color=path_color, linewidth=2.8, zorder=3,
            label=f"Path  ({len(path) - 1} steps)",
        )
        ax.scatter(p_cols, p_rows, c=path_color, s=22, zorder=3)
    else:
        ax.text(
            0.5, 0.5, "NO PATH FOUND",
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=13, color="red", fontweight="bold",
        )

    # --- start & goal markers -------------------------------------------------
    ax.scatter(
        start[1], start[0],
        c=_START_COLOR, s=180, marker="*", zorder=5, label="Start",
        edgecolors="white", linewidths=0.8,
    )
    ax.scatter(
        goal[1], goal[0],
        c=_GOAL_COLOR, s=180, marker="*", zorder=5, label="Goal",
        edgecolors="white", linewidths=0.8,
    )

    # --- labels ---------------------------------------------------------------
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8, color="white")
    # Legend sits just below the grid (one row) so it never hides any cells.
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.015), ncol=4,
        fontsize=8, framealpha=0.85, borderaxespad=0.0,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, grid.shape[1] - 0.5)
    ax.set_ylim(grid.shape[0] - 0.5, -0.5)


def plot(
    grid: np.ndarray,
    start: Coord,
    goal: Coord,
    path_astar: List[Coord],
    path_dijkstra: List[Coord],
    explored_astar: List[Coord],
    explored_dijkstra: List[Coord],
    heuristic_label: str = "Manhattan",
) -> None:
    """
    Side-by-side comparison of A* and Dijkstra on the same occupancy grid.

    Left panel  : A*       – explored nodes (light blue) + final path (dark blue)
    Right panel : Dijkstra – explored nodes (sandy)      + final path (dark red)
    """
    fig, (ax_a, ax_d) = plt.subplots(
        1, 2, figsize=(15, 7),
        facecolor="#1A1A2E",
    )
    fig.suptitle(
        "Autonomous Path Planning — A* vs Dijkstra",
        fontsize=15, fontweight="bold",
        color="white", y=0.98,
    )

    for ax in (ax_a, ax_d):
        ax.set_facecolor("#1A1A2E")

    _draw_panel(
        ax_a, grid, start, goal,
        path_astar, explored_astar,
        title=f"A*  (heuristic: {heuristic_label})",
        explored_color=_ASTAR_EXPLORED,
        path_color=_ASTAR_PATH,
    )
    _draw_panel(
        ax_d, grid, start, goal,
        path_dijkstra, explored_dijkstra,
        title="Dijkstra  (uniform cost search)",
        explored_color=_DIJKSTRA_EXPLORED,
        path_color=_DIJKSTRA_PATH,
    )

    # --- bottom summary bar --------------------------------------------------
    if path_astar and path_dijkstra and explored_astar and explored_dijkstra:
        savings = (1 - len(explored_astar) / len(explored_dijkstra)) * 100
        summary = (
            f"Grid: {grid.shape[0]}×{grid.shape[1]}   |   "
            f"A* explored {len(explored_astar)} nodes  vs  "
            f"Dijkstra explored {len(explored_dijkstra)} nodes   |   "
            f"A* searched {len(explored_dijkstra) / len(explored_astar):.1f}× fewer nodes "
            f"({savings:.1f}% less)"
        )
        fig.text(
            0.5, 0.02, summary,
            ha="center", va="bottom",
            fontsize=9, color="#AAAAAA",
            style="italic",
        )

    # Reserve room for the suptitle (top) and the summary bar (bottom) so
    # tight_layout keeps both inside the figure instead of clipping them.
    plt.tight_layout(rect=(0, 0.05, 1, 0.93))
    plt.show()
