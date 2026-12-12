"""Clean, geometry-first Voronoi global planner pipeline:

    1. load_cone_map
    2. clean_cones
    3. densify_boundaries      (light, regulated gap filling)
    4. compute_voronoi
    5. filter_corridor_ridges  (geometry-first medial axis; colour = soft tiebreaker only)
    6. build_graph + extract_loop (longest, smoothest closed loop)

Usage:
    python3 path_planning_new/run_extract_loop.py path/to/map.json --show
    python3 path_planning_new/run_extract_loop.py path/to/map.json --no-color --show
    python3 path_planning_new/run_extract_loop.py path/to/map.json --out loop.png
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from build_graph import build_graph
from clean_cones import DIST_TOL, OUTLIER_RADIUS, clean_cones
from compute_voronoi import compute_voronoi
from densify_boundaries import MAX_GAP, MAX_WRAP_GAP, densify_boundaries
from extract_loop import extract_loop, is_loop_closed
from filter_blue_yellow_ridges import filter_blue_yellow_ridges, filter_corridor_ridges
from load_cone_map import BLUE, ORANGE_BIG, ORANGE_SMALL, UNKNOWN, YELLOW, load_cone_map

COLOR_NAMES = {
    BLUE: "blue",
    YELLOW: "yellow",
    UNKNOWN: "unknown",
    ORANGE_BIG: "orange_big",
    ORANGE_SMALL: "orange_small",
}
PLOT_COLOR = {
    BLUE: "tab:blue",
    YELLOW: "gold",
    UNKNOWN: "gray",
}
_ORANGE = (ORANGE_BIG, ORANGE_SMALL)


def run_pipeline(
    source,
    dist_tol=DIST_TOL,
    outlier_radius=OUTLIER_RADIUS,
    max_gap=MAX_GAP,
    max_wrap_gap=MAX_WRAP_GAP,
    start_pose=None,
    max_close_gap=None,
    strict_colors=False,
    use_color=True,
):
    """Run the 6-step geometry-first planner and return all intermediate outputs."""
    raw = load_cone_map(source)                                           # 1
    clean = clean_cones(raw, dist_tol, outlier_radius)                    # 2
    gate = clean[np.isin(clean[:, 2], _ORANGE), :2].copy()

    # 3. Light, regulated densification along smooth geometric boundary chains.
    dense = densify_boundaries(
        clean, max_gap, max_wrap_gap, use_color=False
    )
    vor = compute_voronoi(dense)                                          # 4

    # 5. Geometry-first medial axis (colour is only a soft tiebreaker unless --strict-colors).
    if strict_colors:
        mid_edges = filter_blue_yellow_ridges(vor, dense)
        same_color = None
    else:
        mid_edges, same_color = filter_corridor_ridges(vor, dense, use_color=use_color)

    # 6. Weighted graph (gentle 1.15x soft tiebreaker on non-blue-yellow) + longest/smoothest loop.
    graph = build_graph(
        mid_edges, vor.vertices, same_color=same_color, same_color_penalty=1.15
    )

    pose = start_pose
    if pose is None and len(gate):
        pose = gate.mean(axis=0)
    loop = extract_loop(graph, start_pose=pose)
    closed = is_loop_closed(loop, max_gap=max_close_gap)

    return SimpleNamespace(
        raw=raw,
        clean=clean,
        gate=gate,
        dense=dense,
        vor=vor,
        mid_edges=mid_edges,
        graph=graph,
        start_pose=pose,
        loop=loop,
        closed=closed,
    )


def unmatched(points_xy, reference_xy, tol):
    """Indices of ``points_xy`` with no point of ``reference_xy`` within ``tol``."""
    if len(reference_xy) == 0:
        return np.arange(len(points_xy))
    d, _ = cKDTree(reference_xy).query(points_xy)
    return np.flatnonzero(d > tol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map_file")
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--dist-tol", type=float, default=DIST_TOL)
    ap.add_argument("--outlier-radius", type=float, default=OUTLIER_RADIUS)
    ap.add_argument("--max-gap", type=float, default=MAX_GAP)
    ap.add_argument("--max-wrap-gap", type=float, default=MAX_WRAP_GAP)
    ap.add_argument("--max-close-gap", type=float, default=None)
    ap.add_argument(
        "--start-pose",
        type=float,
        nargs="+",
        default=None,
        metavar="VAL",
        help="Optional start pose: X Y [HEADING_RAD]",
    )
    ap.add_argument(
        "--strict-colors",
        action="store_true",
        help="Use strict blue-yellow ridges only (no geometry-first corridor bridges)",
    )
    ap.add_argument(
        "--no-color",
        action="store_true",
        help="Ignore cone colours completely (pure geometry)",
    )
    args = ap.parse_args()
    use_color = not args.no_color

    p = run_pipeline(
        args.map_file,
        dist_tol=args.dist_tol,
        outlier_radius=args.outlier_radius,
        max_gap=args.max_gap,
        max_wrap_gap=args.max_wrap_gap,
        start_pose=args.start_pose,
        max_close_gap=args.max_close_gap,
        strict_colors=args.strict_colors,
        use_color=use_color,
    )
    raw, clean, gate, dense, vor = p.raw, p.clean, p.gate, p.dense, p.vor
    mid_edges, graph, loop, closed = p.mid_edges, p.graph, p.loop, p.closed

    counts = ", ".join(
        f"{int(np.count_nonzero(raw[:, 2] == c))} {n}" for c, n in COLOR_NAMES.items()
    )
    print(f"1. load_cone_map          : {len(raw)} cones ({counts})")
    print(f"2. clean_cones            : {len(clean)} cones ({len(raw) - len(clean)} removed)")
    print(f"3. densify_boundaries     : {len(dense)} cones ({len(dense) - len(clean)} added)")
    print(f"4. compute_voronoi        : {len(vor.vertices)} vertices, {len(vor.ridge_points)} ridges")
    print(f"5. filter_corridor_ridges : {len(mid_edges)} corridor ridges")
    print(f"6. build_graph            : {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    if len(loop) >= 2:
        seg_lens = np.linalg.norm(np.diff(loop, axis=0), axis=1)
        end_gap = float(np.linalg.norm(loop[-1] - loop[0]))
        total_len = float(seg_lens.sum()) + (end_gap if closed else 0.0)
        print(f"7. extract_loop           : {len(loop)} pts, {total_len:.1f} m, closed={closed} (gap {end_gap:.2f} m)")
    else:
        print(f"7. extract_loop           : {len(loop)} pts, closed={closed}")

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 10))
    for u, v in mid_edges:
        pts = vor.vertices[[u, v]]
        ax.plot(pts[:, 0], pts[:, 1], "-", color="lightgray", lw=0.9, zorder=1)

    if len(loop) >= 2:
        path_pts = np.vstack([loop, loop[:1]]) if closed else loop
        ax.plot(
            path_pts[:, 0], path_pts[:, 1], "-", color="tab:green", lw=2.6, zorder=3,
            label=f"extracted path ({'closed' if closed else 'OPEN'})",
        )
        if not closed:
            ax.plot(
                [loop[-1, 0], loop[0, 0]], [loop[-1, 1], loop[0, 1]],
                "--", color="red", lw=1.4, zorder=3, label="open gap",
            )
        ax.scatter([loop[0, 0]], [loop[0, 1]], c="lime", edgecolors="k", s=110, zorder=6, label="start")

    added = unmatched(dense[:, :2], clean[:, :2], 1e-9)
    is_added = np.zeros(len(dense), dtype=bool)
    is_added[added] = True
    for cid, col in PLOT_COLOR.items():
        m = (dense[:, 2] == cid) & ~is_added
        if m.any():
            ax.scatter(dense[m, 0], dense[m, 1], c=col, edgecolors="k", s=24, zorder=4, label=COLOR_NAMES[cid])
    if is_added.any():
        ax.scatter(dense[is_added, 0], dense[is_added, 1], c="lightgray", edgecolors="k", s=26, marker="D", zorder=4, label="densify")
    if len(gate):
        ax.scatter(gate[:, 0], gate[:, 1], marker="*", c="k", s=170, zorder=5, label="gate (orange)")

    pad = 5.0
    ax.set_xlim(dense[:, 0].min() - pad, dense[:, 0].max() + pad)
    ax.set_ylim(dense[:, 1].min() - pad, dense[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{Path(args.map_file).name}: extracted path ({len(loop)} pts, {'CLOSED' if closed else 'OPEN'})")

    out = args.out or str(Path(args.map_file).with_suffix("")) + "_loop.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
