# Autonomous Vehicle Path Planning: A* vs Dijkstra

A small Python app that plans a route for an autonomous vehicle across a 2D occupancy grid
(a map of free cells and obstacles). It runs **A\*** and **Dijkstra** on the same map and
compares them side by side, in the console and in a plot.

Both algorithms always find the shortest route. A\* uses a heuristic, an estimate of the
remaining distance to the goal, to search far fewer cells. On the built-in 15×15 map, both
find the same 28-step route, but A\* searches **5.3× fewer cells** (29 vs 154) and runs about
**4.6× faster**.

## Team

- Baruch Ilyayev
- Elad Gabay
- Shay Shemer

**Lecturer:** Mr. Yuri Yurchenko

## Recordings

- 🎞️ [Autonomous Vehicle Project — Presentation Recording](https://www.youtube.com/watch?v=8Er-Un5ACq0)
- 🎞️ [Autonomous Vehicle Project — Program Execution Recording](https://www.youtube.com/watch?v=HkScXKr1aWM)

## Requirements

- Python 3 (tested with Python 3.14)
- `numpy` and `matplotlib`

```bash
pip install -r requirements.txt
```

## Running the app

```bash
python main.py
```

This runs both algorithms on the built-in 15×15 map, from the top-left corner to the
bottom-right corner, prints a results table, and opens a plot window.

Example output (times vary from computer to computer; cell counts don't):

```
──────────────────────────────────────────────────
  Autonomous Path Planning — Results
──────────────────────────────────────────────────
  Grid size : 15 × 15
  Start     : (0, 0)   Goal : (14, 14)
  Mode      : 4-directional
  Heuristic : Manhattan (A*)
──────────────────────────────────────────────────
  Algorithm  Path steps  Nodes explored  Time (ms)
  ────────── ──────────  ──────────────  ─────────
  A*                 28              29      0.070
  Dijkstra           28             154      0.321
──────────────────────────────────────────────────
  A* explored 81.2% fewer nodes than Dijkstra (5.3× fewer)
  and ran 4.6× faster (median time, this machine).
──────────────────────────────────────────────────
```

The plot shows the two results side by side. For each algorithm it marks the cells it
searched, the route it found, and the start and goal.

### Options

| Option | What it does |
|---|---|
| `--start ROW COL` | Start cell (default: `0 0`) |
| `--goal ROW COL` | Goal cell (default: the map's bottom-right corner) |
| `--diagonal` | Allow diagonal moves (each costs √2) |
| `--allow-corner-cutting` | With `--diagonal`, allow diagonal moves past the corner of an obstacle |
| `--grid FILE` | Load the map from a text file instead of using the built-in one |
| `--no-plot` | Print the results only; don't open the plot window |

Examples:

```bash
python main.py --diagonal
python main.py --start 4 4 --goal 13 12
python main.py --grid my_map.txt --no-plot
```

### Map file format

One row per line, `0` for a free cell and `1` for an obstacle, separated by spaces or
commas. Blank lines and lines starting with `#` are ignored.

```
# 3 × 4 example
0 0 0 0
0 1 1 0
0 0 0 0
```

## How it works

- **Dijkstra** expands cells in order of their distance from the start. It's guaranteed to
  find the shortest route, but it searches outward in every direction.
- **A\*** expands cells in order of *distance so far + estimated distance to the goal*. The
  estimate is the Manhattan distance with straight moves, or the octile distance with
  diagonal moves. It never overestimates, so A\* still finds the shortest route. When cells
  tie, A\* prefers the one closest to the goal, so it heads straight for the goal instead of
  fanning out.

## Project structure

| File | Contents |
|---|---|
| `main.py` | The built-in map, command-line options, and the results report |
| `algorithms.py` | The A\* and Dijkstra implementations |
| `grid.py` | Map helpers: bounds and obstacle checks, and the neighbouring cells of each cell |
| `visualize.py` | The side-by-side plot |
| `requirements.txt` | Python dependencies |
