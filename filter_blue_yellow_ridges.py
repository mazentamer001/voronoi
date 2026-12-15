"""Step 5 of the Voronoi global planner: keep only finite blue-yellow Voronoi ridges."""

from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi, cKDTree

from load_cone_map import BLUE, ORANGE_BIG, ORANGE_SMALL, YELLOW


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

    from densify_boundaries import (
        _link_boundary,
        _segments_intersect,
        estimate_color_coherence,
        estimate_track_width,
    )
    from resolve_cone_colors import _build_short_geom_chains, _estimate_spacing

    w_rough = estimate_track_width(cones)
    corr_fin = finite & (d_cone >= max(1.8, 0.55 * w_rough)) & (d_cone <= max(6.5, 1.65 * w_rough))
    if corr_fin.any():
        w_est = float(np.median(d_cone[corr_fin]))
        r_med = float(np.median(np.maximum(r_vert[rv[corr_fin, 0]], r_vert[rv[corr_fin, 1]])))
    else:
        w_est = float(np.median(d_cone[finite]))
        r_med = float(np.median(r_vert[rv[finite, 0]]))

    s0 = _estimate_spacing(xy)
    col = cones[:, 2]
    coherent_colors = False
    if use_color:
        l_frac, s_frac = estimate_color_coherence(cones, spacing_est=s0)
        coherent_colors = (l_frac >= 0.90) and (s_frac >= 0.85)

    if coherent_colors:
        # Build wall chains per colour so a BLUE <-> YELLOW cross-track link can never be
        # mistaken for a track wall and sever the real corridor on missing/noisy cones.
        links: list[list[int]] = [[] for _ in range(len(xy))]
        for cid, opp_cid in ((BLUE, YELLOW), (YELLOW, BLUE)):
            idx = np.flatnonzero(col == cid)
            if len(idx) < 2:
                continue
            for a, b in _link_boundary(
                idx, xy, max_link=1.55 * s0, closed=True, max_turn_deg=75.0,
                opp_xy=xy[col == opp_cid], spacing_est=s0,
            ):
                links[a].append(b)
                links[b].append(a)
    else:
        links = _build_short_geom_chains(xy, s0)

    # 1. Tight adjacent-cone links (< 0.78 * corridor width) are always hard walls.
    # 2. Longer links (up to 1.25 * s0) are also treated as walls when BOTH endpoints
    #    lie in the interior of a smooth continuous wall chain (degree 2, turn <= 50 deg),
    #    preventing cross-wall Voronoi "ladder rungs" across tight parallel hairpins.
    max_wall_tight = min(0.78 * w_est, 1.32 * s0)
    max_wall_smooth = max(max_wall_tight, 1.25 * s0)
    cos_smooth_lim = float(np.cos(np.radians(50.0)))

    def _is_smooth_wall_end(node: int, other: int) -> bool:
        if len(links[node]) != 2:
            return False
        prev = links[node][0] if links[node][1] == other else links[node][1]
        v1 = xy[node] - xy[prev]
        v2 = xy[other] - xy[node]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            return False
        return float((v1 @ v2) / (n1 * n2)) >= cos_smooth_lim

    tight_wsegs = []
    smooth_wsegs = []
    for a in range(len(xy)):
        for b in links[a]:
            if a < b:
                d_ab = float(np.linalg.norm(xy[a] - xy[b]))
                if d_ab <= max_wall_tight:
                    tight_wsegs.append((xy[a], xy[b]))
                elif (
                    d_ab <= max_wall_smooth
                    and _is_smooth_wall_end(a, b)
                    and _is_smooth_wall_end(b, a)
                ):
                    smooth_wsegs.append((xy[a], xy[b]))

    r_lim = max(5.8, 2.25 * r_med)
    # Allow slightly pinched BLUE-YELLOW ridges (down to 0.28 * w_est) when colours are
    # coherent so an inside ghost cone or noisy cone does not snap the 2-core open.
    min_d = np.where(blue_yellow & coherent_colors, 0.28 * w_est, 0.46 * w_est)
    min_r = np.where(blue_yellow & coherent_colors, 0.22, 0.35)
    in_corr = np.zeros(len(rv), dtype=bool)
    in_corr[finite] = (
        (r_vert[rv[finite, 0]] <= r_lim)
        & (r_vert[rv[finite, 1]] <= r_lim)
        & (np.minimum(r_vert[rv[finite, 0]], r_vert[rv[finite, 1]]) >= min_r[finite])
    )
    max_len = max(max_ridge_length, max_same_color_length + 1.5, 3.0 * w_est)
    cands = np.flatnonzero(
        finite
        & in_corr
        & (rlen <= max_len)
        & (d_cone >= min_d)
        & (d_cone <= 2.75 * w_est)
    )

    def _ridges_hitting_segs(cand_idx: np.ndarray, segs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        hits = np.zeros(len(cand_idx), dtype=bool)
        if not segs or len(cand_idx) == 0:
            return hits
        sp0 = np.array([s[0] for s in segs])
        sp1 = np.array([s[1] for s in segs])
        smid = 0.5 * (sp0 + sp1)
        srad = 0.5 * np.linalg.norm(sp1 - sp0, axis=1)
        stree = cKDTree(smid)
        max_sr = float(srad.max())
        for ki, ri in enumerate(cand_idx):
            pu, pv = vor.vertices[rv[ri, 0]], vor.vertices[rv[ri, 1]]
            rm = 0.5 * (pu + pv)
            for si in stree.query_ball_point(rm, 0.5 * rlen[ri] + max_sr + 0.05):
                if _segments_intersect(pu, pv, sp0[si], sp1[si]):
                    hits[ki] = True
                    break
        return hits

    if tight_wsegs and len(cands):
        cands = cands[~_ridges_hitting_segs(cands, tight_wsegs)]

    if smooth_wsegs and len(cands):
        hits = _ridges_hitting_segs(cands, smooth_wsegs)
        if hits.any():
            keep = ~hits
            # Union-find over the kept ridge graph so we can restore a single shortest
            # bridge if removing smooth-wall ridges split two substantial track sections
            # (>= 12 vertices each), without ever restoring redundant parallel ladder rungs.
            parent: dict[int, int] = {}
            size: dict[int, int] = {}

            def _find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def _union(x: int, y: int) -> None:
                rx, ry = _find(x), _find(y)
                if rx == ry:
                    return
                if size[rx] < size[ry]:
                    rx, ry = ry, rx
                parent[ry] = rx
                size[rx] += size[ry]

            for ri in cands[keep]:
                u, v = int(rv[ri, 0]), int(rv[ri, 1])
                if u not in parent:
                    parent[u] = u
                    size[u] = 1
                if v not in parent:
                    parent[v] = v
                    size[v] = 1
                if u != v:
                    _union(u, v)

            hit_order = np.flatnonzero(hits)
            hit_order = hit_order[np.argsort(rlen[cands[hit_order]])]
            for ki in hit_order:
                ri = cands[ki]
                u, v = int(rv[ri, 0]), int(rv[ri, 1])
                if u in parent and v in parent:
                    ru, rv_root = _find(u), _find(v)
                    if ru != rv_root and size[ru] >= 12 and size[rv_root] >= 12:
                        keep[ki] = True
                        _union(ru, rv_root)
            cands = cands[keep]

    sc_flags = (~blue_yellow[cands]).copy() if use_color else np.zeros(len(cands), dtype=bool)
    return rv[cands].copy(), sc_flags


def filter_strict_corridor_ridges(
    vor: Voronoi,
    cones_dense: np.ndarray,
    max_ridge_length: float = 13.5,
) -> np.ndarray:
    """Strict Blue-Yellow (plus orange gate) corridor ridge filter with wall-crossing rejection.

    Intended for colour-coherent FSAI tracks (where blue/yellow labels are reliable, e.g.
    clean, ghost-cone, missing-cone, or noisy-position maps). Keeps only ridges separating
    BLUE and YELLOW (or an orange start/finish gate cone from BLUE/YELLOW) within bounded
    corridor radius, rejecting ridges that cross smooth same-colour boundary walls so outside
    ghost cones cannot pull the centerline outside the track.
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

    rv = np.asarray(vor.ridge_vertices, dtype=np.int64)
    finite = (rv[:, 0] >= 0) & (rv[:, 1] >= 0)
    if not finite.any():
        return np.empty((0, 2), dtype=np.int64)

    xy = cones[:, :2]
    col = cones[:, 2]
    is_or_cone = (col == ORANGE_BIG) | (col == ORANGE_SMALL)
    o_idx = np.flatnonzero(is_or_cone)
    eff_col = col.copy()
    assigned_gate = False
    if len(o_idx):
        b_xy = xy[col == BLUE]
        y_xy = xy[col == YELLOW]
        if len(b_xy) >= 2 and len(y_xy) >= 2:
            tb = cKDTree(b_xy)
            ty = cKDTree(y_xy)
            diffs = np.empty(len(o_idx), dtype=np.float64)
            for k, oi in enumerate(o_idx):
                _, ib = tb.query(xy[oi], k=2)
                _, iy = ty.query(xy[oi], k=2)
                db = float(np.linalg.norm(xy[oi] - b_xy[ib].mean(axis=0)))
                dy = float(np.linalg.norm(xy[oi] - y_xy[iy].mean(axis=0)))
                diffs[k] = db - dy
            thresh = float(np.median(diffs)) if len(o_idx) >= 2 else 0.0
            for k, oi in enumerate(o_idx):
                eff_col[oi] = BLUE if diffs[k] < thresh else YELLOW
            assigned_gate = True

    c0 = eff_col[vor.ridge_points[:, 0]]
    c1 = eff_col[vor.ridge_points[:, 1]]
    is_by = ((c0 == BLUE) & (c1 == YELLOW)) | ((c0 == YELLOW) & (c1 == BLUE))
    is_or0 = is_or_cone[vor.ridge_points[:, 0]]
    is_or1 = is_or_cone[vor.ridge_points[:, 1]]
    if assigned_gate:
        # Orange gate cones now carry their true BLUE/YELLOW wall side, so same-side
        # (ORANGE, same-wall) spurs shooting out of the track are excluded automatically.
        is_gate = is_by & (is_or0 | is_or1)
    else:
        is_gate = (
            (is_or0 & ((c1 == BLUE) | (c1 == YELLOW)))
            | (is_or1 & ((c0 == BLUE) | (c0 == YELLOW)))
            | (is_or0 & is_or1)
        )

    d_cone = np.linalg.norm(
        xy[vor.ridge_points[:, 0]] - xy[vor.ridge_points[:, 1]], axis=1
    )
    r_vert = cKDTree(xy).query(vor.vertices)[0]
    rlen = np.zeros(len(rv), dtype=np.float64)
    rlen[finite] = np.linalg.norm(
        vor.vertices[rv[finite, 1]] - vor.vertices[rv[finite, 0]], axis=1
    )

    from densify_boundaries import _link_boundary, _segments_intersect, estimate_track_width
    from resolve_cone_colors import _estimate_spacing

    w_rough = estimate_track_width(cones)
    corr_fin = finite & is_by & (d_cone >= max(1.8, 0.55 * w_rough)) & (d_cone <= max(6.8, 1.65 * w_rough))
    if corr_fin.any():
        w_est = float(np.median(d_cone[corr_fin]))
        r_med = float(np.median(np.maximum(r_vert[rv[corr_fin, 0]], r_vert[rv[corr_fin, 1]])))
    else:
        w_est = w_rough
        r_med = 0.60 * w_rough

    r_lim = max(5.8, 2.40 * r_med)
    eff_max_ridge = max(max_ridge_length, 3.0 * w_est)
    in_corr = np.zeros(len(rv), dtype=bool)
    in_corr[finite] = (
        (r_vert[rv[finite, 0]] <= r_lim)
        & (r_vert[rv[finite, 1]] <= r_lim)
    )
    cands = np.flatnonzero(
        finite
        & (is_by | is_gate)
        & in_corr
        & (rlen <= eff_max_ridge)
        & (d_cone >= 0.25 * w_est)
        & (d_cone <= 2.65 * w_est)
    )
    if len(cands) == 0:
        return np.empty((0, 2), dtype=np.int64)

    s0 = _estimate_spacing(xy)
    links: list[list[int]] = [[] for _ in range(len(xy))]
    for cid in (BLUE, YELLOW):
        idx = np.flatnonzero(eff_col == cid)
        if len(idx) < 2:
            continue
        # Do not pass opp_xy here: a stray wrong-colour ghost sitting next to a real wall
        # would shatter wsegs and let ridges leak straight through the wall.
        for a, b in _link_boundary(
            idx, xy, max_link=1.55 * s0, closed=True, max_turn_deg=70.0,
            opp_xy=None, spacing_est=s0,
        ):
            links[a].append(b)
            links[b].append(a)

    cos_lim = float(np.cos(np.radians(55.0)))

    def _smooth_end(node: int, other: int) -> bool:
        if len(links[node]) != 2:
            return False
        prev = links[node][0] if links[node][1] == other else links[node][1]
        v1 = xy[node] - xy[prev]
        v2 = xy[other] - xy[node]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            return False
        return float((v1 @ v2) / (n1 * n2)) >= cos_lim

    wsegs = [
        (xy[a], xy[b])
        for a in range(len(xy))
        for b in links[a]
        if a < b
        and float(np.linalg.norm(xy[a] - xy[b])) <= 1.35 * s0
        and _smooth_end(a, b)
        and _smooth_end(b, a)
    ]
    # Reject impossibly pinched ghost pairs (< 0.56 * w_est) and ridges crossing smooth walls,
    # while restoring any individual edge needed to keep two major track components connected.
    hits = (~is_gate[cands]) & (d_cone[cands] < 0.56 * w_est)
    if wsegs:
        sp0 = np.array([s[0] for s in wsegs])
        sp1 = np.array([s[1] for s in wsegs])
        smid = 0.5 * (sp0 + sp1)
        srad = 0.5 * np.linalg.norm(sp1 - sp0, axis=1)
        stree = cKDTree(smid)
        max_sr = float(srad.max())
        for ki, ri in enumerate(cands):
            if hits[ki]:
                continue
            pu, pv = vor.vertices[rv[ri, 0]], vor.vertices[rv[ri, 1]]
            rm = 0.5 * (pu + pv)
            for si in stree.query_ball_point(rm, 0.5 * rlen[ri] + max_sr + 0.05):
                if _segments_intersect(pu, pv, sp0[si], sp1[si]):
                    hits[ki] = True
                    break
    if hits.any():
        keep = ~hits
        parent: dict[int, int] = {}
        size: dict[int, int] = {}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(x: int, y: int) -> None:
            rx, ry = _find(x), _find(y)
            if rx == ry:
                return
            if size[rx] < size[ry]:
                rx, ry = ry, rx
            parent[ry] = rx
            size[rx] += size[ry]

        for ri in cands[keep]:
            u, v = int(rv[ri, 0]), int(rv[ri, 1])
            if u not in parent:
                parent[u] = u
                size[u] = 1
            if v not in parent:
                parent[v] = v
                size[v] = 1
            if u != v:
                _union(u, v)

        hit_order = np.flatnonzero(hits)
        hit_order = hit_order[np.argsort(rlen[cands[hit_order]])]
        for ki in hit_order:
            ri = cands[ki]
            u, v = int(rv[ri, 0]), int(rv[ri, 1])
            if u in parent and v in parent:
                ru, rv_root = _find(u), _find(v)
                if ru != rv_root and size[ru] >= 12 and size[rv_root] >= 12:
                    keep[ki] = True
                    _union(ru, rv_root)
        cands = cands[keep]

    return rv[cands].copy()
