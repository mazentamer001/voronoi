"""densify_boundaries: step 3. Add cones along sparse stretches of the track boundaries.

Runs AFTER resolve_cone_colors, so the input contains only blue and yellow cones,
in no particular order (resolve_cone_colors relabels cones in place, and SLAM output
has no boundary order to begin with). The boundary order is therefore recovered
from the geometry, not from the array order.
"""

import numpy as np
from scipy.spatial import cKDTree

from load_cone_map import BLUE, YELLOW

MAX_GAP = 4.0        # largest allowed spacing between neighbouring cones (m)
MAX_WRAP_GAP = 15.0   # largest gap that is still filled; bigger is not a sparse stretch

# Only these colors form track boundaries. Anything else passes through untouched.
BOUNDARY_COLORS = (BLUE, YELLOW)

MAX_TURN_DEG = 80.0  # a link may not turn more than this away from the boundary's direction
_MIN_CYCLE = 8       # a chain needs at least this many cones before it may be closed


def _segments_intersect(p1, p2, q1, q2):
    """True if closed 2D segments p1-p2 and q1-q2 properly intersect."""
    d1 = p2 - p1
    d2 = q2 - q1
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(denom) < 1e-12:
        return False
    qp = q1 - p1
    t = float(qp[0] * d2[1] - qp[1] * d2[0]) / denom
    u = float(qp[0] * d1[1] - qp[1] * d1[0]) / denom
    return (0.0 < t < 1.0) and (0.0 < u < 1.0)


def _filter_opposite_crossings(pts, a, b, dd, opp_xy, clear_tol, long_thresh=None, long_clear_tol=None):
    """Drop candidate edges that pass too close to an opposite cone or cross an opposite edge."""
    if opp_xy is None or len(opp_xy) == 0 or len(a) == 0:
        return a, b, dd
    dv = pts[b] - pts[a]
    mid = 0.5 * (pts[a] + pts[b])
    opp_tree = cKDTree(opp_xy)
    max_tol = max(clear_tol, long_clear_tol or clear_tol)
    cand_opp = opp_tree.query_ball_point(mid, 0.5 * dd + max_tol + 0.1)

    # Precompute short opposite-colour boundary segments for segment-crossing checks.
    opp_segs = None
    if long_thresh is not None and len(opp_xy) >= 2:
        opp_pairs = opp_tree.query_pairs(1.6 * long_thresh, output_type="ndarray")
        if len(opp_pairs):
            opp_segs = (opp_xy[opp_pairs[:, 0]], opp_xy[opp_pairs[:, 1]])
            opp_seg_mid = 0.5 * (opp_segs[0] + opp_segs[1])
            opp_seg_rad = 0.5 * np.linalg.norm(opp_segs[1] - opp_segs[0], axis=1)
            opp_seg_tree = cKDTree(opp_seg_mid)
            max_opp_rad = float(opp_seg_rad.max())

    keep = np.ones(len(dd), dtype=bool)
    for e, o_idx in enumerate(cand_opp):
        tol = (
            long_clear_tol
            if (long_thresh is not None and long_clear_tol is not None and dd[e] > long_thresh)
            else clear_tol
        )
        v = dv[e]
        len2 = float(v @ v)
        if len2 < 1e-12:
            continue
        p0 = pts[a[e]]
        p1 = pts[b[e]]
        if o_idx:
            op = opp_xy[o_idx]
            t = np.clip(((op - p0) @ v) / len2, 0.0, 1.0)
            if np.any(np.linalg.norm(op - (p0 + t[:, None] * v), axis=1) < tol):
                keep[e] = False
                continue
        if opp_segs is not None and dd[e] > long_thresh:
            s_idx = opp_seg_tree.query_ball_point(mid[e], 0.5 * dd[e] + max_opp_rad + 0.1)
            for si in s_idx:
                if _segments_intersect(p0, p1, opp_segs[0][si], opp_segs[1][si]):
                    keep[e] = False
                    break
    return a[keep], b[keep], dd[keep]


def _link_boundary(idx, xy, max_link, closed, max_turn_deg=MAX_TURN_DEG,
                   opp_xy=None, spacing_est=None):
    """Recover the consecutive pairs of one boundary colour, independent of array order.

    Greedy edge linking over EVERY pair of cones closer than ``max_link`` (not just the
    nearest few, so a long gap is still a candidate however many other cones are nearby),
    shortest first (with sub-spacing stubs down-prioritized when ``spacing_est`` is given).
    An edge is added only if
      * it does not pass within clearance of an opposite-colour cone (when ``opp_xy`` is set),
      * both ends still have fewer than two links,
      * it does not close a cycle (unless ``closed`` and the chain is long enough), and
      * it continues the boundary: at an end that already has a link, the new edge may not
        turn more than ``max_turn_deg`` away from the direction the boundary was heading.
        This stops a free end from being bridged sideways to a parallel arm of the track.

    Returns a list of (global_index_a, global_index_b).
    """
    n = len(idx)
    pts = xy[idx]
    cand = cKDTree(pts).query_pairs(max_link, output_type="ndarray")
    if len(cand) == 0:
        return []
    a, b = cand[:, 0], cand[:, 1]
    dd = np.linalg.norm(pts[a] - pts[b], axis=1)
    if opp_xy is not None and len(opp_xy) > 0:
        ref_s = spacing_est if spacing_est is not None else float(np.median(dd))
        clear_tol = min(1.05, 0.30 * max(ref_s, 1.0))
        long_thresh = max(1.25 * ref_s, 4.0)
        long_clear_tol = min(2.0, 0.55 * max(ref_s, 1.0))
        a, b, dd = _filter_opposite_crossings(
            pts, a, b, dd, opp_xy, clear_tol,
            long_thresh=long_thresh, long_clear_tol=long_clear_tol,
        )
        if len(dd) == 0:
            return []

    cos_limit = -np.cos(np.radians(max_turn_deg))  # interior angle must be >= 180 - max_turn

    links = [[] for _ in range(n)]
    parent = np.arange(n)
    size = np.ones(n, dtype=int)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def continues(i, j):
        for k in links[i]:
            v1, v2 = pts[k] - pts[i], pts[j] - pts[i]
            cos = v1 @ v2 / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-12)
            if cos > cos_limit:  # interior angle too small -> sharp turn
                return False
        return True

    pairs = []
    for e in np.argsort(dd, kind="stable"):
        i, j = int(a[e]), int(b[e])
        if len(links[i]) >= 2 or len(links[j]) >= 2:
            continue
        if not (continues(i, j) and continues(j, i)):
            continue
        ri, rj = find(i), find(j)
        if ri == rj:
            if not closed or size[ri] < _MIN_CYCLE:
                continue
        else:
            parent[rj] = ri
            size[ri] += size[rj]
        links[i].append(j)
        links[j].append(i)
        pairs.append((int(idx[i]), int(idx[j])))
    return pairs


def _densify_same_curve_pass(cones, max_gap, max_wrap_gap, closed, ordered, max_turn_deg, spacing_est):
    """Single linear-interpolation pass along each boundary curve separately."""
    existing_tree = cKDTree(cones[:, :2]) if len(cones) else None
    added_xy = []
    inserted = {}
    for color in BOUNDARY_COLORS:
        idx = np.flatnonzero(cones[:, 2] == color)
        if len(idx) < 2:
            continue

        if ordered:
            pairs = list(zip(idx[:-1], idx[1:]))
            if closed and len(idx) > 2:
                pairs.append((idx[-1], idx[0]))
        else:
            opp_color = YELLOW if color == BLUE else BLUE
            opp_xy = cones[cones[:, 2] == opp_color, :2]
            pairs = _link_boundary(
                idx, cones[:, :2], max_wrap_gap, closed, max_turn_deg,
                opp_xy=opp_xy, spacing_est=spacing_est,
            )

        for a, b in pairs:
            p, q = cones[a, :2], cones[b, :2]
            gap = float(np.hypot(*(q - p)))
            if gap <= max_gap or gap > max_wrap_gap:
                continue
            n_new = int(np.ceil(gap / max_gap)) - 1
            t = np.arange(1, n_new + 1) / (n_new + 1)
            pts = p + t[:, None] * (q - p)
            keep_pts = []
            for pt in pts:
                if existing_tree is not None and float(existing_tree.query(pt)[0]) < 0.15:
                    continue
                if added_xy and min(float(np.hypot(*(pt - prev))) for prev in added_xy) < 0.15:
                    continue
                keep_pts.append(pt)
                added_xy.append(pt)
            if keep_pts:
                arr = np.asarray(keep_pts, dtype=np.float64)
                inserted.setdefault(int(a), []).append(
                    np.column_stack([arr, np.full(len(arr), color)])
                )

    rows = []
    for i in range(len(cones)):
        rows.append(cones[i : i + 1])
        rows.extend(inserted.get(i, []))
    return np.vstack(rows)


def densify_boundaries(
    cones_clean,
    max_gap=MAX_GAP,
    max_wrap_gap=MAX_WRAP_GAP,
    closed=True,
    ordered=False,
    max_turn_deg=MAX_TURN_DEG,
    use_color=True,
    predict_opposite=True,
):
    """
    Add points along sparse stretches of each boundary (blue and yellow separately,
    or colour-blindly along smooth geometric boundary chains when ``use_color=False``).

    For every pair of neighbouring cones of the same color, with gap = distance between them:
        gap <= max_gap                 -> already dense enough, left alone
        max_gap < gap <= max_wrap_gap  -> filled with evenly spaced points
                                          (so every sub-gap is <= max_gap)
        gap > max_wrap_gap             -> too big to be a sparse stretch, left alone

    Args:
        cones_clean:  [N, 3] array of [x, y, color] (output of resolve_cone_colors).
        max_gap:      largest allowed spacing between neighbouring cones (meters).
        max_wrap_gap: largest gap that is still filled. None -> 3 * max_gap.
        closed:       the track is a closed circuit, so the boundary may close into a loop
                      (default True: the planner assumes a loop).
        ordered:      False (default) -> neighbours are found from the geometry, array order
                                         is ignored. Use this after resolve_cone_colors.
                      True            -> cones of each color are already in boundary order
                                         in the array (faster, but only valid then).
        max_turn_deg: (ordered=False only) largest turn a link may make away from the direction
                      the boundary was heading. Stops bridging sideways to a neighbouring arm.
                      Raise it only for very tight hairpins with sparse cones.

    Returns:
        cones_dense: [M, 3] array, M >= N. Original cones keep their order; new points
        are inserted next to the cone they follow and get the same color.
    """
    cones = np.asarray(cones_clean, dtype=np.float64)
    if cones.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if cones.ndim != 2 or cones.shape[1] != 3:
        raise ValueError(f"cones_clean must have shape [N, 3], got {cones.shape}")
    if max_gap <= 0:
        raise ValueError("max_gap must be > 0")
    if max_wrap_gap is None:
        max_wrap_gap = 3.0 * max_gap
    if max_wrap_gap < max_gap:
        raise ValueError("max_wrap_gap must be >= max_gap")

    spacing_est = None
    if not ordered and len(cones) >= 4:
        d_k = cKDTree(cones[:, :2]).query(cones[:, :2], k=min(6, len(cones)))[0][:, 1:]
        valid_d = d_k[(d_k >= 1.5) & (d_k <= 7.0)]
        if len(valid_d):
            spacing_est = float(np.median(valid_d))

    if not use_color and not ordered:
        from resolve_cone_colors import _build_short_geom_chains

        xy = cones[:, :2]
        s0 = spacing_est if spacing_est is not None else 3.5
        links = _build_short_geom_chains(xy, s0)
        inserted = {}
        for a in range(len(cones)):
            for b in links[a]:
                if a >= b:
                    continue
                p, q = xy[a], xy[b]
                gap = float(np.hypot(*(q - p)))
                if gap <= max_gap or gap > max_wrap_gap:
                    continue
                n_new = int(np.ceil(gap / max_gap)) - 1
                t = np.arange(1, n_new + 1) / (n_new + 1)
                pts = p + t[:, None] * (q - p)
                inserted.setdefault(int(a), []).append(
                    np.column_stack([pts, np.full(n_new, cones[a, 2])])
                )
        rows = []
        for i in range(len(cones)):
            rows.append(cones[i : i + 1])
            rows.extend(inserted.get(i, []))
        return np.vstack(rows)

    return _densify_same_curve_pass(
        cones, max_gap, max_wrap_gap, closed, ordered, max_turn_deg, spacing_est
    )