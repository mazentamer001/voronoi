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
from densify_boundaries import (
    MAX_GAP,
    MAX_WRAP_GAP,
    densify_boundaries,
    estimate_color_coherence,
    estimate_track_width,
    prune_off_rail_ghosts,
)
from extract_loop import extract_loop, is_loop_closed
from filter_blue_yellow_ridges import (
    filter_blue_yellow_ridges,
    filter_corridor_ridges,
    filter_strict_corridor_ridges,
)
from load_cone_map import BLUE, ORANGE_BIG, ORANGE_SMALL, UNKNOWN, YELLOW, load_cone_map
from smooth_centerline import (
    attach_track_widths,
    compute_track_boundaries,
    corridor_topology_valid,
    smooth_and_resample_centerline,
)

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
    smooth=True,
    ds_prep=0.5,
    s_reg=10.0,
    ds_opt=0.4,
):
    """Run the 6-step geometry-first planner and return all intermediate outputs."""
    raw = load_cone_map(source)                                           # 1
    clean = clean_cones(raw, dist_tol, outlier_radius)                    # 2
    gate = clean[np.isin(clean[:, 2], _ORANGE), :2].copy()

    # Auto-detect whether blue/yellow cone labels are locally coherent (true on clean/FSAI,
    # missing_cones, ghost_cones, and noise_in_position; false on heavily swapped/unknown maps).
    coherent_colors = False
    strongly_coherent = False
    if use_color and not strict_colors:
        l_frac, s_frac = estimate_color_coherence(clean)
        coherent_colors = (l_frac >= 0.90) and (s_frac >= 0.85)
        strongly_coherent = (l_frac >= 0.92) and (s_frac >= 0.85)
        if coherent_colors:
            clean = prune_off_rail_ghosts(clean)

    # 3. Long-gap Hermite boundary densification (+ opposite-wall mirroring on coherent maps).
    dense = densify_boundaries(
        clean, max_gap, max_wrap_gap, use_color=(use_color and (coherent_colors or strict_colors)),
        predict_opposite=coherent_colors,
    )
    vor = compute_voronoi(dense)                                          # 4

    pose = start_pose
    if pose is None and len(gate):
        pose = gate.mean(axis=0)

    w_track = estimate_track_width(dense)
    eff_max_edge = max(13.5, 3.0 * w_track)
    eff_bridge_gap = max(26.0, 6.0 * w_track)

    # 5 & 6. Ridge filtering + graph + loop extraction with Gate-5b fallback:
    #   - If --strict-colors: strict blue-yellow ridges only.
    #   - If colours are strongly coherent (standard FSAI Trackdrive / clean / ghost / missing maps):
    #     try strict Blue-Yellow + wall-crossing rejection first (eliminates outside same-colour
    #     ghost bubbles), and automatically fall back to geometry-first corridor ridges if the loop
    #     fails to close cleanly or has a large jump.
    #   - Otherwise (swapped/missing colours or --no-color): geometry-first corridor ridges.
    if strict_colors:
        mid_edges = filter_blue_yellow_ridges(vor, dense)
        same_color = None
        graph = build_graph(mid_edges, vor.vertices)
        loop = extract_loop(
            graph, start_pose=pose, max_edge_len=eff_max_edge, max_bridge_gap=eff_bridge_gap
        )
        closed = is_loop_closed(loop, max_gap=max_close_gap)
    else:
        accepted = False
        strict_backup = None
        if strongly_coherent:
            strict_edges = filter_strict_corridor_ridges(vor, dense)
            strict_graph = build_graph(strict_edges, vor.vertices)
            strict_loop = extract_loop(
                strict_graph, start_pose=pose, max_edge_len=eff_max_edge, max_bridge_gap=eff_bridge_gap
            )
            strict_closed = is_loop_closed(strict_loop, max_gap=max_close_gap)
            if strict_closed and len(strict_loop) >= max(8, int(0.35 * len(dense))):
                s_steps = np.linalg.norm(
                    np.diff(np.vstack([strict_loop, strict_loop[:1]]), axis=0), axis=1
                )
                s_max_step = float(s_steps.max())
                strict_backup = (strict_edges, strict_graph, strict_loop, strict_closed, s_max_step)
                if s_max_step <= max(14.0, 3.2 * w_track):
                    mid_edges, graph, loop, closed = (
                        strict_edges, strict_graph, strict_loop, strict_closed
                    )
                    accepted = True
        if not accepted:
            mid_edges, same_color = filter_corridor_ridges(vor, dense, use_color=use_color)
            pen = 2.0 if coherent_colors else 1.15
            graph = build_graph(
                mid_edges, vor.vertices, same_color=same_color, same_color_penalty=pen
            )
            loop = extract_loop(
                graph, start_pose=pose, max_edge_len=eff_max_edge, max_bridge_gap=eff_bridge_gap
            )
            closed = is_loop_closed(loop, max_gap=max_close_gap)
            # Never replace a closed strict Blue-Yellow loop unless the fallback loop is also
            # closed, preserves track coverage (does not cut off a hairpin), and genuinely removes
            # the large jump (<= 12 m max step and lower total jump length).
            if strict_backup is not None:
                sb_edges, sb_graph, sb_loop, sb_closed, sb_max_step = strict_backup
                sb_steps = np.linalg.norm(
                    np.diff(np.vstack([sb_loop, sb_loop[:1]]), axis=0), axis=1
                )
                sb_jump_sum = float(sb_steps[sb_steps > 10.0].sum())
                if len(loop) >= 2:
                    fb_steps = np.linalg.norm(
                        np.diff(np.vstack([loop, loop[:1]]), axis=0), axis=1
                    )
                    fb_max_step = float(fb_steps.max())
                    fb_jump_sum = float(fb_steps[fb_steps > 10.0].sum())
                else:
                    fb_max_step = 1e9
                    fb_jump_sum = 1e9
                fallback_clearly_better = (
                    closed
                    and len(loop) >= int(0.96 * len(sb_loop))
                    and fb_max_step <= 12.0
                    and fb_jump_sum < 0.6 * sb_jump_sum
                )
                if not fallback_clearly_better:
                    mid_edges, graph, loop, closed = sb_edges, sb_graph, sb_loop, sb_closed

    # Step 5 (widths) + Gate 5b + Step 6 (periodic B-spline smoothing) + Gate 6b
    raw_track = attach_track_widths(loop, dense, closed=closed)
    topology_valid, topology_issues = corridor_topology_valid(raw_track, closed=closed)
    if smooth and len(raw_track) >= 4:
        smooth_track, smooth_info = smooth_and_resample_centerline(
            raw_track, closed=closed, ds_prep=ds_prep, s_reg=s_reg, ds_opt=ds_opt
        )
    else:
        smooth_track = raw_track.copy()
        smooth_info = {
            "valid": False,
            "normals_crossing": False,
            "s_reg_used": float(s_reg),
            "max_curvature": 0.0,
            "min_width": float(min(raw_track[:, 2].min(), raw_track[:, 3].min())) if len(raw_track) else 0.0,
            "length_m": 0.0,
            "issues": ["smoothing disabled" if not smooth else "too few points"],
        }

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
        raw_track=raw_track,
        topology_valid=topology_valid,
        topology_issues=topology_issues,
        smooth_track=smooth_track,
        smooth_valid=smooth_info["valid"],
        smooth_info=smooth_info,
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
    ap.add_argument(
        "--no-smooth",
        action="store_true",
        help="Skip periodic cubic B-spline smoothing (Step 6)",
    )
    ap.add_argument(
        "--s-reg",
        type=float,
        default=10.0,
        help="Base B-spline smoothing factor s_reg (default: 10.0)",
    )
    ap.add_argument(
        "--bounds",
        action="store_true",
        help="Plot reconstructed left/right track boundaries from smoothed track widths",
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
        smooth=not args.no_smooth,
        s_reg=args.s_reg,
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
        print(f"7. extract_loop           : {len(loop)} pts, {total_len:.1f} m, closed={closed} (gap {end_gap:.2f} m), gate5b={p.topology_valid}")
    else:
        print(f"7. extract_loop           : {len(loop)} pts, closed={closed}")
    si = p.smooth_info
    print(
        f"8. smooth_centerline      : {len(p.smooth_track)} pts, {si['length_m']:.1f} m, "
        f"gate6b={p.smooth_valid}, cross={si['normals_crossing']}, s_reg={si['s_reg_used']:.0f}, "
        f"max|k|={si['max_curvature']:.2f}, min_w={si['min_width']:.2f} m"
    )

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 10))
    plot_pipeline_result(
        ax, args.map_file, p, show_smooth=not args.no_smooth, show_bounds=args.bounds
    )

    out = args.out or str(Path(args.map_file).with_suffix("")) + "_loop.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")
    if args.show:
        plt.show()


def plot_pipeline_result(
    ax,
    map_file,
    p,
    show_ridges=True,
    show_smooth=True,
    show_bounds=False,
    title=None,
):
    """Plot a single ``run_pipeline`` result onto a Matplotlib ``Axes``."""
    from matplotlib.collections import LineCollection

    clean, gate, dense, vor = p.clean, p.gate, p.dense, p.vor
    mid_edges, loop, closed = p.mid_edges, p.loop, p.closed
    smooth_track = getattr(p, "smooth_track", None)
    has_smooth = show_smooth and smooth_track is not None and len(smooth_track) >= 2

    if show_ridges and len(mid_edges):
        segs = vor.vertices[mid_edges]
        ax.add_collection(
            LineCollection(segs, colors="lightgray", linewidths=0.9, zorder=1)
        )

    if len(loop) >= 2:
        path_pts = np.vstack([loop, loop[:1]]) if closed else loop
        if has_smooth:
            ax.plot(
                path_pts[:, 0], path_pts[:, 1], "-", color="tab:green", lw=1.1, alpha=0.35, zorder=2,
                label="raw Voronoi",
            )
            sm_pts = np.vstack([smooth_track[:, :2], smooth_track[:1, :2]]) if closed else smooth_track[:, :2]
            ax.plot(
                sm_pts[:, 0], sm_pts[:, 1], "-", color="tab:green", lw=2.6, zorder=3,
                label=f"B-spline smooth ({'closed' if closed else 'OPEN'})",
            )
            if show_bounds:
                bl, br = compute_track_boundaries(smooth_track, closed=closed)
                if closed:
                    bl = np.vstack([bl, bl[:1]])
                    br = np.vstack([br, br[:1]])
                ax.plot(bl[:, 0], bl[:, 1], "--", color="tab:blue", lw=1.0, alpha=0.75, zorder=2, label="left bound")
                ax.plot(br[:, 0], br[:, 1], "--", color="darkorange", lw=1.0, alpha=0.75, zorder=2, label="right bound")
            ax.scatter([sm_pts[0, 0]], [sm_pts[0, 1]], c="lime", edgecolors="k", s=110, zorder=6, label="start")
        else:
            ax.plot(
                path_pts[:, 0], path_pts[:, 1], "-", color="tab:green", lw=2.6, zorder=3,
                label=f"extracted path ({'closed' if closed else 'OPEN'})",
            )
            ax.scatter([loop[0, 0]], [loop[0, 1]], c="lime", edgecolors="k", s=110, zorder=6, label="start")
        if not closed:
            ax.plot(
                [loop[-1, 0], loop[0, 0]], [loop[-1, 1], loop[0, 1]],
                "--", color="red", lw=1.4, zorder=3, label="open gap",
            )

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

    if len(dense):
        pad = 5.0
        ax.set_xlim(dense[:, 0].min() - pad, dense[:, 0].max() + pad)
        ax.set_ylim(dense[:, 1].min() - pad, dense[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(
        title
        if title is not None
        else f"{Path(map_file).name}: extracted path ({len(loop)} pts, {'CLOSED' if closed else 'OPEN'})"
    )


if __name__ == "__main__":
    main()
