"""Step 5 of the Voronoi global planner: keep only finite blue-yellow Voronoi ridges."""

from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi, cKDTree

from load_cone_map import BLUE, YELLOW


def filter_blue_yellow_ridges(
    vor: Voronoi,
    cones_dense: np.ndarray,
    max_cone_dist: float | None = None,
    max_ridge_length: float | None = None,
) -> np.ndarray:
    """Keep Voronoi ridges that separate a blue cone from a yellow cone with finite endpoints.

    Parameters
    ----------
    vor : scipy.spatial.Voronoi
        Output of ``compute_voronoi(cones_dense)``.
    cones_dense : (N, 3) array
        Densified cones ``[x, y, color]`` in the exact order passed to ``compute_voronoi``.
    max_cone_dist : float or None, optional
        If given, also drop ridges whose separating blue/yellow cone pair is further
        apart than this distance (m).
    max_ridge_length : float or None, optional
        If given, also drop ridges whose Voronoi segment is longer than this (m).

    Returns
    -------
    mid_edges : (E, 2) int64 array
        Pairs of vertex indices into ``vor.vertices`` for the kept ridges.
    """
    cones = np.asarray(cones_dense, dtype=np.float64)
    if cones.ndim != 2 or cones.shape[1] != 3:
        raise ValueError(f"cones_dense must have shape (N, 3), got {cones.shape}")
    if len(vor.ridge_points) != len(vor.ridge_vertices):
        raise ValueError("vor.ridge_points and vor.ridge_vertices have mismatched lengths")
    if len(vor.ridge_points) == 0:
        return np.empty((0, 2), dtype=np.int64)
    if int(vor.ridge_points.max()) >= len(cones):
        raise ValueError("vor.ridge_points indexes outside cones_dense")

    colors = cones[vor.ridge_points, 2]
    blue_yellow = (colors.min(axis=1) == BLUE) & (colors.max(axis=1) == YELLOW)

    rv = np.asarray(vor.ridge_vertices, dtype=np.int64)
    finite = (rv[:, 0] >= 0) & (rv[:, 1] >= 0)
    keep = blue_yellow & finite

    if max_cone_dist is not None:
        if max_cone_dist <= 0:
            raise ValueError("max_cone_dist must be > 0")
        p0 = cones[vor.ridge_points[:, 0], :2]
        p1 = cones[vor.ridge_points[:, 1], :2]
        keep &= np.linalg.norm(p1 - p0, axis=1) <= max_cone_dist

    if max_ridge_length is not None:
        if max_ridge_length <= 0:
            raise ValueError("max_ridge_length must be > 0")
        kept_idx = np.flatnonzero(keep)
        if len(kept_idx):
            v0 = vor.vertices[rv[kept_idx, 0]]
            v1 = vor.vertices[rv[kept_idx, 1]]
            ok_len = np.linalg.norm(v1 - v0, axis=1) <= max_ridge_length
            keep[kept_idx[~ok_len]] = False

    return rv[keep].copy()


def filter_corridor_ridges(
    vor: Voronoi,
    cones_dense: np.ndarray,
    max_ridge_length: float = 13.5,
    max_same_color_length: float = 8.5,
    use_color: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Colour-tolerant (or purely geometric when ``use_color=False``) corridor ridge filter.

    When ``use_color=True`` (default), keeps all finite blue-yellow ridges (up to
    ``max_ridge_length``) PLUS finite non-(blue, yellow) ridges whose Voronoi vertices
    lie inside the track corridor (bounded medial radius) and separate cones at
    plausible corridor width. When ``use_color=False``, ignores cone colours completely
    and extracts the geometric medial axis by rejecting Voronoi rib ridges that cross
    short boundary chains.

    Returns
    -------
    mid_edges : (E, 2) int64 array
        Vertex index pairs into ``vor.vertices``.
    is_same_color : (E,) bool array
        False for blue-yellow ridges (or all ridges when ``use_color=False``),
        True for same-colour / unknown corridor bridges.
    """
    cones = np.asarray(cones_dense, dtype=np.float64)
    if cones.ndim != 2 or cones.shape[1] != 3:
        raise ValueError(f"cones_dense must have shape (N, 3), got {cones.shape}")
    if len(vor.ridge_points) != len(vor.ridge_vertices):
        raise ValueError("vor.ridge_points and vor.ridge_vertices have mismatched lengths")
    if len(vor.ridge_points) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=bool)
    if int(vor.ridge_points.max()) >= len(cones):
        raise ValueError("vor.ridge_points indexes outside cones_dense")

    rv = np.asarray(vor.ridge_vertices, dtype=np.int64)
    finite = (rv[:, 0] >= 0) & (rv[:, 1] >= 0)
    if not finite.any():
        return np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=bool)

    xy = cones[:, :2]
    colors = cones[vor.ridge_points, 2]
    blue_yellow = (colors.min(axis=1) == BLUE) & (colors.max(axis=1) == YELLOW)
    d_cone = np.linalg.norm(
        xy[vor.ridge_points[:, 0]] - xy[vor.ridge_points[:, 1]], axis=1
    )

    r_vert = cKDTree(xy).query(vor.vertices)[0]
    rlen = np.zeros(len(rv), dtype=np.float64)
    rlen[finite] = np.linalg.norm(
        vor.vertices[rv[finite, 1]] - vor.vertices[rv[finite, 0]], axis=1
    )

    corr_fin = finite & (d_cone >= 2.5) & (d_cone <= 6.5)
    if corr_fin.any():
        w_est = float(np.median(d_cone[corr_fin]))
        r_med = float(np.median(np.maximum(r_vert[rv[corr_fin, 0]], r_vert[rv[corr_fin, 1]])))
    else:
        w_est = float(np.median(d_cone[finite]))
        r_med = float(np.median(r_vert[rv[finite, 0]]))

    from densify_boundaries import _segments_intersect
    from resolve_cone_colors import _build_short_geom_chains, _estimate_spacing

    s0 = _estimate_spacing(xy)
    links = _build_short_geom_chains(xy, s0)
    # Only treat genuinely tight adjacent-cone links (< 0.78 * corridor width) as wall
    # segments so a narrow hairpin pinch or ghost cone can never sever the medial axis.
    max_wall_seg = min(0.78 * w_est, 1.32 * s0)
    wsegs = [
        (xy[a], xy[b])
        for a in range(len(xy))
        for b in links[a]
        if a < b and float(np.linalg.norm(xy[a] - xy[b])) <= max_wall_seg
    ]

    r_lim = max(5.8, 2.25 * r_med)
    in_corr = np.zeros(len(rv), dtype=bool)
    in_corr[finite] = (
        (r_vert[rv[finite, 0]] <= r_lim)
        & (r_vert[rv[finite, 1]] <= r_lim)
        & (np.minimum(r_vert[rv[finite, 0]], r_vert[rv[finite, 1]]) >= 0.35)
    )
    max_len = max(max_ridge_length, max_same_color_length + 1.5)
    cands = np.flatnonzero(
        finite
        & in_corr
        & (rlen <= max_len)
        & (d_cone >= 0.46 * w_est)
        & (d_cone <= 2.75 * w_est)
    )
    if wsegs and len(cands):
        sp0 = np.array([s[0] for s in wsegs])
        sp1 = np.array([s[1] for s in wsegs])
        smid = 0.5 * (sp0 + sp1)
        srad = 0.5 * np.linalg.norm(sp1 - sp0, axis=1)
        stree = cKDTree(smid)
        max_sr = float(srad.max())
        ok = np.ones(len(cands), dtype=bool)
        for ki, ri in enumerate(cands):
            pu, pv = vor.vertices[rv[ri, 0]], vor.vertices[rv[ri, 1]]
            rm = 0.5 * (pu + pv)
            for si in stree.query_ball_point(rm, 0.5 * rlen[ri] + max_sr + 0.05):
                if _segments_intersect(pu, pv, sp0[si], sp1[si]):
                    ok[ki] = False
                    break
        cands = cands[ok]

    sc_flags = (~blue_yellow[cands]).copy() if use_color else np.zeros(len(cands), dtype=bool)
    return rv[cands].copy(), sc_flags
