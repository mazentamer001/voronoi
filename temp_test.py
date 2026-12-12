"""Run the planner front end on a real map file and plot every stage.

    load_cone_map -> clean_cones -> resolve_cone_colors -> densify_boundaries -> compute_voronoi

Usage:
    python3 run_voronoi_on_map.py path/to/map.json
    python3 run_voronoi_on_map.py path/to/map.json --show              # open a window too
    python3 run_voronoi_on_map.py path/to/map.json --out out.png       # custom output name
    python3 run_voronoi_on_map.py path/to/map.json --max-gap 4 --dist-tol 0.2
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from load_cone_map import load_cone_map, BLUE, YELLOW, UNKNOWN, ORANGE_BIG, ORANGE_SMALL
from clean_cones import clean_cones, DIST_TOL, OUTLIER_RADIUS
from resolve_cone_colors import resolve_cone_colors
from densify_boundaries import densify_boundaries, MAX_GAP, MAX_WRAP_GAP
from compute_voronoi import compute_voronoi

COLOR_NAMES = {BLUE: "blue", YELLOW: "yellow", UNKNOWN: "unknown",
               ORANGE_BIG: "orange_big", ORANGE_SMALL: "orange_small"}
PLOT_COLOR = {BLUE: "tab:blue", YELLOW: "gold"}


def run_pipeline(source, dist_tol=DIST_TOL, outlier_radius=OUTLIER_RADIUS,
                 max_gap=MAX_GAP, max_wrap_gap=MAX_WRAP_GAP):
    """Run every implemented step and return all intermediate results."""
    raw = load_cone_map(source)                                   # 1
    clean = clean_cones(raw, dist_tol, outlier_radius)            # 2
    res = resolve_cone_colors(clean)                              # (new) between 2 and 3
    dense = densify_boundaries(res.cones, max_gap, max_wrap_gap)  # 3
    vor = compute_voronoi(dense)                                  # 4
    return SimpleNamespace(raw=raw, clean=clean, res=res, dense=dense, vor=vor)


def blue_yellow_finite(vor, cones):
    """Ridges that separate a blue from a yellow cone and have two finite ends (step 5 preview)."""
    colors = cones[vor.ridge_points, 2]
    by = (colors.min(axis=1) == BLUE) & (colors.max(axis=1) == YELLOW)
    finite = np.array([-1 not in rv for rv in vor.ridge_vertices])
    return by & finite


def unmatched(points_xy, reference_xy, tol):
    """Indices of `points_xy` that have no point of `reference_xy` within `tol`."""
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
    args = ap.parse_args()

    p = run_pipeline(args.map_file, args.dist_tol, args.outlier_radius,
                     args.max_gap, args.max_wrap_gap)
    raw, clean, res, dense, vor = p.raw, p.clean, p.res, p.dense, p.vor

    # ------------------------------------------------------------- summary
    counts = ", ".join(f"{int(np.count_nonzero(raw[:, 2] == c))} {n}" for c, n in COLOR_NAMES.items())
    print(f"1. load_cone_map          : {len(raw)} cones ({counts})")
    removed = unmatched(raw[:, :2], clean[:, :2], args.dist_tol)
    print(f"2. clean_cones            : {len(clean)} cones  ({len(raw) - len(clean)} merged/removed, "
          f"{len(removed)} of them outliers)")
    for x, y, _ in raw[removed][:5]:
        print(f"     outlier removed at ({x:.1f}, {y:.1f})")
    print(f"   resolve_cone_colors    : {len(res.cones)} cones  "
          f"({res.n_relabeled} relabeled, {res.n_flipped} flipped, {res.n_dropped} dropped; "
          f"radius {res.radius:.2f} m; gate cones: {len(res.gate)})")
    print(f"3. densify_boundaries     : {len(dense)} cones  ({len(dense) - len(res.cones)} added)")
    keep = blue_yellow_finite(vor, dense)
    print(f"4. compute_voronoi        : {len(vor.vertices)} vertices, {len(vor.ridge_points)} ridges")
    print(f"   finite blue-yellow ridges (future midline): {int(keep.sum())}")

    # ------------------------------------------------------------- plot
    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 10))
    for i, rv in enumerate(vor.ridge_vertices):
        if -1 in rv:
            continue
        pts = vor.vertices[rv]
        if keep[i]:
            ax.plot(pts[:, 0], pts[:, 1], "g-", lw=1.8, zorder=2)
        else:
            ax.plot(pts[:, 0], pts[:, 1], "-", color="lightgray", lw=0.5, zorder=1)

    added = unmatched(dense[:, :2], res.cones[:, :2], 1e-9)
    is_added = np.zeros(len(dense), dtype=bool)
    is_added[added] = True
    for cid in (BLUE, YELLOW):
        m = (dense[:, 2] == cid) & ~is_added
        ax.scatter(dense[m, 0], dense[m, 1], c=PLOT_COLOR[cid], edgecolors="k", s=28,
                   zorder=3, label=COLOR_NAMES[cid])
        m = (dense[:, 2] == cid) & is_added
        if m.any():
            ax.scatter(dense[m, 0], dense[m, 1], c=PLOT_COLOR[cid], edgecolors="k", s=34,
                       marker="D", zorder=3, label=f"{COLOR_NAMES[cid]} (added by densify)")

    # resolve_cone_colors output keeps the order of `clean`, minus the dropped cones
    dropped = unmatched(clean[:, :2], res.cones[:, :2], 1e-9)
    kept = np.setdiff1d(np.arange(len(clean)), dropped)
    changed = clean[kept, 2] != res.cones[:, 2]
    if changed.any():
        ax.scatter(res.cones[changed, 0], res.cones[changed, 1], s=120, facecolors="none",
                   edgecolors="red", linewidths=1.6, zorder=4, label="relabeled / flipped")
    if len(dropped):
        ax.scatter(clean[dropped, 0], clean[dropped, 1], marker="x", c="red", s=60,
                   zorder=4, label="dropped by resolve")
    pad = 5.0
    xlim = (dense[:, 0].min() - pad, dense[:, 0].max() + pad)
    ylim = (dense[:, 1].min() - pad, dense[:, 1].max() + pad)
    in_view = removed[(raw[removed, 0] > xlim[0]) & (raw[removed, 0] < xlim[1])
                      & (raw[removed, 1] > ylim[0]) & (raw[removed, 1] < ylim[1])]
    if len(in_view):  # outliers far from the track fall outside the window and are only printed
        ax.scatter(raw[in_view, 0], raw[in_view, 1], marker="x", c="gray", s=50,
                   zorder=4, label="removed by clean (outlier)")
    if len(res.gate):
        ax.scatter(res.gate[:, 0], res.gate[:, 1], marker="*", c="k", s=170, zorder=5,
                   label="gate (orange)")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{Path(args.map_file).name}: full pipeline, green = blue-yellow ridges")

    out = args.out or str(Path(args.map_file).with_suffix("")) + "_pipeline.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()