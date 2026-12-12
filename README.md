# Voronoi Global Path Planner

Geometry-first Voronoi centerline extraction for Formula Student autonomous tracks, designed to handle noisy SLAM cone maps (missing cones, ghost cones, swapped colours, and missing colours).

## Pipeline Overview

Driven by `run_extract_loop.py`:

```text
1. load_cone_map          Raw JSON / ROS landmarks -> (N, 3) [x, y, color]
2. clean_cones            Drop NaNs/infs, merge tight duplicates (complete linkage), drop far isolated strays
3. densify_boundaries     Light, regulated gap filling along smooth geometric boundary chains
4. compute_voronoi        2D Voronoi diagram (scipy.spatial.Voronoi)
5. filter_corridor_ridges Geometry-first medial axis (bounded corridor radius + short wall-rib rejection;
                          cone colour is only a soft tiebreaker unless --strict-colors is set)
6. build_graph            Weighted NetworkX graph over kept Voronoi vertices (soft 1.15x penalty on non-BY edges)
7. extract_loop           Spur pruning, bubble collapsing, multi-seed + biconnected cycle extraction,
                          start-pose / orange-gate orientation, and loop-closure check (is_loop_closed)
```

## What's Done So Far

- **`load_cone_map.py`** — Loads flat, ROS-style nested, or columnar JSON cone maps (as well as ROS landmark messages) into a unified `[x, y, color]` array (`BLUE`, `YELLOW`, `UNKNOWN`, `ORANGE_BIG`, `ORANGE_SMALL`).
- **`clean_cones.py`** — Colour-aware complete-linkage duplicate merging (`dist_tol`, `cross_tol`) plus isolated-stray and small-cluster removal.
- **`densify_boundaries.py`** — Regulated boundary gap-filling along smooth local chains (supports both colour-blind geometric chains and per-colour opposite-aware linking).
- **`compute_voronoi.py`** — Input-validated `scipy.spatial.Voronoi` wrapper preserving cone index alignment.
- **`filter_blue_yellow_ridges.py`** — Provides both strict `filter_blue_yellow_ridges` and geometry-first `filter_corridor_ridges` (purely geometric corridor width/radius estimation + short wall-segment rib rejection, with cone colour used only as a soft hint).
- **`build_graph.py`** — Builds the weighted NetworkX centerline graph with `pos`, `length`, `weight`, and `same_color` edge attributes.
- **`extract_loop.py`** — Extracts the longest, smoothest closed centerline loop:
  - Geometric spur pruning (`_prune_short_spurs`) and open-endpoint stitching (`_stitch_open_endpoints`) across Voronoi breaks
  - Biconnected-safe bubble and ghost-triangle collapsing (`_collapse_bubbles`) that penalizes sharp outward V-spikes
  - Multi-seed heading-aware cycle search with a guaranteed biconnected shortest-path fallback (`_walk_simple_cycle`)
  - Start-pose / orange-gate alignment and loop closure verification (`is_loop_closed`)
- **`resolve_cone_colors.py`** — Standalone two-rail corridor colour resolver (kept available as a module with unit tests, decoupled from the main geometry-first pipeline).
- **`maps/`** — Sample track JSON files (`track (1).json`, `track (2).json`).

## Requirements

```bash
pip install numpy scipy networkx matplotlib pytest
```

## How to Run

### Extract and plot a track centerline

```bash
# Default: geometry-first medial axis + gentle colour tiebreaker
python3 run_extract_loop.py "maps/track (1).json" --show

# Pure geometry mode (ignores cone colours completely)
python3 run_extract_loop.py "maps/track (1).json" --no-color --show

# Save plot to an image file instead of opening a window
python3 run_extract_loop.py "maps/track (1).json" --out track1_loop.png

# Strict blue-yellow ridges only (no geometry-first corridor bridges)
python3 run_extract_loop.py "maps/track (1).json" --strict-colors --show

# Override start pose: X Y [HEADING_RAD]
python3 run_extract_loop.py "maps/track (1).json" --start-pose 0 0 1.57 --show
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--show` | `False` | Display the matplotlib plot interactively |
| `--out PATH` | `<map>_loop.png` | Output path for the saved plot |
| `--no-color` | `False` | Ignore cone colours completely (pure geometry) |
| `--strict-colors` | `False` | Use strict blue–yellow Voronoi ridges only |
| `--start-pose X Y [YAW]` | Orange gate | Start position (and optional heading in radians) |
| `--dist-tol FLOAT` | `0.65` | Duplicate cone merge tolerance (m) |
| `--outlier-radius FLOAT` | `6.0` | Isolated stray cone cutoff radius (m) |
| `--max-gap FLOAT` | `4.0` | Target maximum spacing along densified boundaries (m) |
| `--max-wrap-gap FLOAT` | `15.0` | Maximum boundary gap that densification will fill (m) |
| `--max-close-gap FLOAT` | Auto | Maximum end-to-start gap to consider the loop closed (m) |

## Running Tests

```bash
python3 -m pytest load_cone_map_test.py resolve_cone_colors_test.py compute_voronoi_test.py extract_loop_test.py -v
```

Current status: **51 passed**.

## Next Steps (Not Yet Implemented)

- Centerline spline smoothing and uniform arc-length resampling (to smooth single-vertex Voronoi corner jags)
- Curvature estimation and velocity profiling / racing-line optimization
- ROS 2 node wrapper subscribing to SLAM cone maps and publishing the closed centerline
