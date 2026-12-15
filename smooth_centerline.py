"""Step 5 (track widths + Gate 5b) and Step 6 (periodic B-spline smoothing + Gate 6b).

Matches the updated v2 Voronoi centerline architecture (stops before QP/GGV):
  - attach_track_widths            : [M, 2] loop + cones -> raw_track [M, 4] = [x, y, w_r, w_l]
  - corridor_topology_valid        : Gate 5b (closed simple loop, widths, seam)
  - interp_track                   : fine periodic linear resampling (ds_prep = 0.5 m)
  - check_normals_crossing         : TUM Sec. 4.3 normal-crossing check on left/right boundaries
  - smoothed_centerline_valid      : Gate 6b (finite, seam smooth, positive widths, no crossing normals)
  - smooth_and_resample_centerline : periodic cubic B-spline + signed width compensation + uniform ds_opt
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree

from densify_boundaries import _segments_intersect


def _deduplicate_loop(xy: np.ndarray, closed: bool = True, eps: float = 1e-4) -> np.ndarray:
    """Remove consecutive near-duplicate waypoints (and closing duplicate if ``closed``)."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) < 2:
        return pts.copy()
    keep = [0]
    for i in range(1, len(pts)):
        if float(np.linalg.norm(pts[i] - pts[keep[-1]])) > eps:
            keep.append(i)
    out = pts[keep]
    if closed and len(out) >= 2 and float(np.linalg.norm(out[-1] - out[0])) <= eps:
        out = out[:-1]
    return out


def _unit_tangents_and_left_normals(
    xy: np.ndarray, closed: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered unit tangents and unit left normals ``[-ty, tx]`` along a polyline."""
    n = len(xy)
    if n < 2:
        t = np.zeros_like(xy, dtype=np.float64)
        return t, t.copy()
    if closed:
        nxt = np.roll(xy, -1, axis=0)
        prv = np.roll(xy, 1, axis=0)
        d = nxt - prv
        # Fallback for any degenerate 180-deg fold
        bad = np.linalg.norm(d, axis=1) < 1e-9
        if np.any(bad):
            d[bad] = nxt[bad] - xy[bad]
    else:
        d = np.empty_like(xy, dtype=np.float64)
        d[0] = xy[1] - xy[0]
        d[-1] = xy[-1] - xy[-2]
        if n > 2:
            d[1:-1] = xy[2:] - xy[:-2]
    norms = np.linalg.norm(d, axis=1)
    norms = np.where(norms > 1e-12, norms, 1.0)
    t = d / norms[:, None]
    n_left = np.column_stack([-t[:, 1], t[:, 0]])
    return t, n_left


def compute_track_boundaries(
    track: np.ndarray, closed: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(left_boundary [N, 2], right_boundary [N, 2])`` from ``[x, y, w_r, w_l]``."""
    arr = np.asarray(track, dtype=np.float64)
    xy = arr[:, :2]
    w_r = arr[:, 2]
    w_l = arr[:, 3]
    _, n_left = _unit_tangents_and_left_normals(xy, closed=closed)
    b_left = xy + w_l[:, None] * n_left
    b_right = xy - w_r[:, None] * n_left
    return b_left, b_right


def attach_track_widths(
    loop_xy: np.ndarray,
    cones_dense: np.ndarray,
    closed: bool = True,
    min_width: float = 0.4,
    max_width: float = 10.0,
) -> np.ndarray:
    """Attach left and right half-widths ``[w_tr_right, w_tr_left]`` to an extracted centerline.

    Uses the Voronoi clearance radius ``r_clear`` as the scale-invariant baseline and refines
    left/right half-widths directionally using nearby cones within a tight along-track slab so
    off-center or Hermite-stitched points carry accurate asymmetric left/right clearances without
    blowing up on missing-cone stretches.

    Returns
    -------
    raw_track : (M, 4) float64 array
        Columns ``[x, y, w_tr_right, w_tr_left]`` (TUM ``tph`` convention, unclosed periodic).
    """
    pts = _deduplicate_loop(loop_xy, closed=closed)
    m = len(pts)
    if m == 0:
        return np.empty((0, 4), dtype=np.float64)

    cones = np.asarray(cones_dense, dtype=np.float64)
    if cones.ndim != 2 or cones.shape[1] < 2 or len(cones) == 0:
        half = np.full(m, 1.75, dtype=np.float64)
        return np.column_stack([pts, half, half])

    c_xy = cones[:, :2]
    tree = cKDTree(c_xy)
    r_clear = tree.query(pts)[0]
    valid_r = r_clear[(r_clear >= 0.6) & (r_clear <= max_width)]
    w_med = float(np.median(valid_r)) if len(valid_r) else 1.75
    w_cap = min(max_width, max(3.5, 1.55 * w_med))

    t, n_left = _unit_tangents_and_left_normals(pts, closed=closed)
    search_r = min(max_width + 1.5, max(4.5, 2.2 * w_med))
    lon_lim = max(2.2, 0.90 * w_med)
    neighbors = tree.query_ball_point(pts, search_r)

    w_right = np.empty(m, dtype=np.float64)
    w_left = np.empty(m, dtype=np.float64)
    for i in range(m):
        base = float(np.clip(r_clear[i], min_width, w_cap))
        if r_clear[i] > 1.75 * w_med:
            # Missing-cone gap where nearest cone is far away: fall back to median half-width.
            base = float(np.clip(w_med, min_width, w_cap))
        wl = np.inf
        wr = np.inf
        idx = neighbors[i]
        if idx:
            dv = c_xy[idx] - pts[i]
            lon = np.abs(dv @ t[i])
            lat = dv @ n_left[i]
            in_slab = lon <= lon_lim
            pos = lat[in_slab & (lat > 0.20)]
            neg = -lat[in_slab & (lat < -0.20)]
            if len(pos):
                wl = float(pos.min())
            if len(neg):
                wr = float(neg.min())
        w_left[i] = float(np.clip(wl if wl <= w_cap else base, min_width, w_cap))
        w_right[i] = float(np.clip(wr if wr <= w_cap else base, min_width, w_cap))

    return np.column_stack([pts[:, 0], pts[:, 1], w_right, w_left])


def _segments_touch_or_cross(
    a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray
) -> bool:
    """Return True if closed segments ``[a0, a1]`` and ``[b0, b1]`` intersect (including endpoints)."""
    if _segments_intersect(a0, a1, b0, b1):
        return True
    d = a1 - a0
    e = b1 - b0
    denom = float(d[0] * e[1] - d[1] * e[0])
    if abs(denom) <= 1e-12:
        return False
    qp = b0 - a0
    t = float(qp[0] * e[1] - qp[1] * e[0]) / denom
    u = float(qp[0] * d[1] - qp[1] * d[0]) / denom
    return (-1e-9 <= t <= 1.0 + 1e-9) and (-1e-9 <= u <= 1.0 + 1e-9)


def _has_self_intersection(xy: np.ndarray, closed: bool = True) -> bool:
    """Return True if any two non-adjacent segments of the polyline intersect."""
    n = len(xy)
    n_seg = n if closed else n - 1
    if n_seg < 4:
        return False
    p0 = xy[:n_seg]
    p1 = np.roll(xy, -1, axis=0)[:n_seg] if closed else xy[1:n]
    mid = 0.5 * (p0 + p1)
    rad = 0.5 * np.linalg.norm(p1 - p0, axis=1)
    max_rad = float(rad.max())
    tree = cKDTree(mid)
    for i in range(n_seg):
        for j in tree.query_ball_point(mid[i], rad[i] + max_rad + 0.05):
            if j <= i + 1:
                continue
            if closed and i == 0 and j == n_seg - 1:
                continue
            if _segments_touch_or_cross(p0[i], p1[i], p0[j], p1[j]):
                return True
    return False


def corridor_topology_valid(
    raw_track: np.ndarray,
    closed: bool = True,
    min_total_width: float = 1.6,
    max_total_width: float = 16.0,
) -> tuple[bool, list[str]]:
    """Gate 5b: verify closed simple loop (C_poly), positive widths, and sane seam."""
    issues: list[str] = []
    arr = np.asarray(raw_track, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4 or len(arr) < 4:
        return False, ["track must have shape (M>=4, 4)"]
    if not np.all(np.isfinite(arr)):
        return False, ["non-finite values in raw_track"]
    if not closed:
        issues.append("loop is open")

    xy = arr[:, :2]
    w_tot = arr[:, 2] + arr[:, 3]
    if np.any(arr[:, 2] <= 0.0) or np.any(arr[:, 3] <= 0.0):
        issues.append("non-positive track half-width")
    w_med = float(np.median(w_tot))
    if not (min_total_width <= w_med <= max_total_width):
        issues.append(f"median track width {w_med:.2f}m outside [{min_total_width}, {max_total_width}]")

    if closed:
        seam_gap = float(np.linalg.norm(xy[-1] - xy[0]))
        seam_lim = max(12.0, 3.0 * w_med)
        if seam_gap > seam_lim:
            issues.append(f"seam gap {seam_gap:.2f}m exceeds {seam_lim:.2f}m")

    if _has_self_intersection(xy, closed=closed):
        issues.append("self-intersecting centerline polygon (C_poly)")

    return len(issues) == 0, issues


def interp_track(
    raw_track: np.ndarray, ds_prep: float = 0.5, closed: bool = True
) -> np.ndarray:
    """Fine linear arc-length resampling of ``raw_track [M, 4]`` to spacing ``~ds_prep``."""
    arr = np.asarray(raw_track, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"raw_track must have shape (M, 4), got {arr.shape}")
    if len(arr) < 2:
        return arr.copy()
    if ds_prep <= 0:
        raise ValueError("ds_prep must be > 0")

    pts = np.vstack([arr, arr[:1]]) if closed else arr
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    # Remove any zero-length steps so np.interp x-coordinates are strictly increasing.
    valid = np.r_[True, seg > 1e-9]
    pts = pts[valid]
    if len(pts) < 2:
        return arr.copy()
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
    total_len = float(s[-1])
    if total_len < 1e-6:
        return arr.copy()

    n_out = max(16 if closed else 4, int(round(total_len / ds_prep)))
    s_new = (
        np.linspace(0.0, total_len, n_out, endpoint=False)
        if closed
        else np.linspace(0.0, total_len, n_out, endpoint=True)
    )
    out = np.empty((n_out, 4), dtype=np.float64)
    for col in range(4):
        out[:, col] = np.interp(s_new, s, pts[:, col])
    return out


def _crossing_normal_sides(
    track: np.ndarray, closed: bool = True, lookahead_m: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized TUM Sec. 4.3 normal-bar intersection detector.

    Returns boolean masks ``(right_cross, left_cross)`` indicating which waypoints have a
    normal-bar crossing on their right half (``w_r``) or left half (``w_l``).
    """
    arr = np.asarray(track, dtype=np.float64)
    n = len(arr)
    r_mask = np.zeros(n, dtype=bool)
    l_mask = np.zeros(n, dtype=bool)
    if n < 3:
        return r_mask, l_mask
    b_left, b_right = compute_track_boundaries(arr, closed=closed)
    xy = arr[:, :2]
    steps = np.linalg.norm(
        np.diff(np.vstack([xy, xy[:1]]) if closed else xy, axis=0), axis=1
    )
    ds = float(np.median(steps[steps > 1e-6])) if np.any(steps > 1e-6) else 0.4
    win = max(2, min(n // 3, int(round(lookahead_m / max(ds, 0.1)))))

    w_tot = np.maximum(arr[:, 2] + arr[:, 3], 1e-9)
    t_mid = arr[:, 2] / w_tot  # centerline position along segment b_right (0) -> b_left (1)
    d_bar = b_left - b_right
    for off in range(1, win + 1):
        if closed:
            p = b_right
            d = d_bar
            q = np.roll(b_right, -off, axis=0)
            e = np.roll(d_bar, -off, axis=0)
            tm_p = t_mid
            tm_q = np.roll(t_mid, -off)
        else:
            p = b_right[:-off]
            d = d_bar[:-off]
            q = b_right[off:]
            e = d_bar[off:]
            tm_p = t_mid[:-off]
            tm_q = t_mid[off:]
        denom = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
        valid = np.abs(denom) > 1e-12
        if not np.any(valid):
            continue
        qp = q - p
        safe_den = np.where(valid, denom, 1.0)
        t = (qp[:, 0] * e[:, 1] - qp[:, 1] * e[:, 0]) / safe_den
        u = (qp[:, 0] * d[:, 1] - qp[:, 1] * d[:, 0]) / safe_den
        hit = valid & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
        if np.any(hit):
            p_r = hit & (t < tm_p)
            p_l = hit & (t >= tm_p)
            q_r = hit & (u < tm_q)
            q_l = hit & (u >= tm_q)
            if closed:
                r_mask |= p_r | np.roll(q_r, off)
                l_mask |= p_l | np.roll(q_l, off)
            else:
                r_mask[:-off] |= p_r
                l_mask[:-off] |= p_l
                r_mask[off:] |= q_r
                l_mask[off:] |= q_l
    return r_mask, l_mask


def check_normals_crossing(
    track: np.ndarray, closed: bool = True, lookahead_m: float = 4.0
) -> bool:
    """Return True if track boundary normals cross (TUM Sec. 4.3 Fig. 18 curvilinear validity).

    Checks whether any normal bar ``[b_right[i], b_left[i]]`` intersects a nearby normal bar
    ``[b_right[j], b_left[j]]`` within ``lookahead_m`` along the centerline (catches both
    adjacent normal flips ``kappa * w_inner >= 1`` and tight hairpin inner-normal pileups).
    """
    rm, lm = _crossing_normal_sides(track, closed=closed, lookahead_m=lookahead_m)
    return bool(np.any(rm) or np.any(lm))


def _compute_signed_curvature(xy: np.ndarray, closed: bool = True) -> np.ndarray:
    """Discrete Menger signed curvature ``kappa`` (positive = left turn, negative = right turn)."""
    n = len(xy)
    if n < 3:
        return np.zeros(n, dtype=np.float64)
    if closed:
        p_prev = np.roll(xy, 1, axis=0)
        p_next = np.roll(xy, -1, axis=0)
    else:
        p_prev = np.vstack([xy[:1], xy[:-1]])
        p_next = np.vstack([xy[1:], xy[-1:]])
    v1 = xy - p_prev
    v2 = p_next - xy
    v3 = p_next - p_prev
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    denom = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) * np.linalg.norm(v3, axis=1)
    kappa = np.where(denom > 1e-9, 2.0 * cross / np.where(denom > 1e-9, denom, 1.0), 0.0)
    if not closed:
        kappa[0] = kappa[1]
        kappa[-1] = kappa[-2]
    return kappa


def smoothed_centerline_valid(
    smooth_track: np.ndarray,
    closed: bool = True,
    min_width: float = 0.25,
    max_seam_angle_deg: float = 35.0,
) -> tuple[bool, list[str]]:
    """Gate 6b: verify finite ``[x, y, w_r, w_l]``, smooth closed seam, positive widths, and no crossing normals."""
    issues: list[str] = []
    arr = np.asarray(smooth_track, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4 or len(arr) < 4:
        return False, ["smooth_track must have shape (N>=4, 4)"]
    if not np.all(np.isfinite(arr)):
        return False, ["non-finite values in smooth_track"]

    if float(arr[:, 2].min()) < min_width or float(arr[:, 3].min()) < min_width:
        issues.append(
            f"width below {min_width:.2f}m (min w_r={arr[:, 2].min():.2f}m, min w_l={arr[:, 3].min():.2f}m)"
        )

    if closed:
        xy = arr[:, :2]
        v_in = xy[0] - xy[-1]
        v_out = xy[1] - xy[0]
        n_in = float(np.linalg.norm(v_in))
        n_out = float(np.linalg.norm(v_out))
        if n_in < 1e-9 or n_out < 1e-9:
            issues.append("degenerate seam step")
        else:
            cos_a = float(np.clip((v_in @ v_out) / (n_in * n_out), -1.0, 1.0))
            ang = float(np.degrees(np.arccos(cos_a)))
            if ang > max_seam_angle_deg:
                issues.append(f"seam heading jump {ang:.1f} deg > {max_seam_angle_deg:.1f} deg")

    if check_normals_crossing(arr, closed=closed):
        issues.append("boundary normals cross at tight hairpin")

    return len(issues) == 0, issues


def _fit_bspline_once(
    prep: np.ndarray,
    closed: bool,
    k_reg: int,
    s_reg: float,
    ds_opt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit periodic (or open) B-spline to ``prep [M, 4]``, apply width compensation, resample at ``ds_opt``."""
    pts = np.vstack([prep, prep[:1]]) if closed else prep
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s_raw = np.r_[0.0, np.cumsum(seg)]
    total_raw = float(s_raw[-1])
    u_raw = s_raw / max(total_raw, 1e-9)

    k_eff = min(int(k_reg), max(1, len(pts) - (2 if closed else 1)))
    tck, _ = splprep(
        [pts[:, 0], pts[:, 1]],
        u=u_raw,
        k=k_eff,
        s=float(s_reg),
        per=1 if closed else 0,
    )

    # Evaluate at the raw parameter values for exact point-to-point signed width compensation
    x_at_raw, y_at_raw = splev(u_raw, tck, der=0)
    dx_r, dy_r = splev(u_raw, tck, der=1)
    sp_r = np.hypot(dx_r, dy_r)
    sp_r = np.where(sp_r > 1e-12, sp_r, 1.0)
    n_left_r = np.column_stack([-dy_r / sp_r, dx_r / sp_r])

    disp = np.column_stack([x_at_raw, y_at_raw]) - pts[:, :2]
    d_left = np.sum(disp * n_left_r, axis=1)
    # Signed width compensation (TUM Sec. 3.4.2): shifting left shrinks w_l and widens w_r.
    w_r_corr_raw = pts[:, 2] + d_left
    w_l_corr_raw = pts[:, 3] - d_left

    # Uniform arc-length resampling along the smoothed B-spline
    n_fine = max(256, int(round(4.0 * total_raw / max(ds_opt, 0.05))))
    u_fine = np.linspace(0.0, 1.0, n_fine, endpoint=True)
    xf, yf = splev(u_fine, tck, der=0)
    s_fine = np.r_[0.0, np.cumsum(np.hypot(np.diff(xf), np.diff(yf)))]
    total_sm = float(s_fine[-1])

    n_opt = max(16 if closed else 4, int(round(total_sm / ds_opt)))
    s_opt = (
        np.linspace(0.0, total_sm, n_opt, endpoint=False)
        if closed
        else np.linspace(0.0, total_sm, n_opt, endpoint=True)
    )
    u_opt = np.interp(s_opt, s_fine, u_fine)
    x_sm, y_sm = splev(u_opt, tck, der=0)
    dx_o, dy_o = splev(u_opt, tck, der=1)
    ddx_o, ddy_o = splev(u_opt, tck, der=2)
    denom = np.power(dx_o * dx_o + dy_o * dy_o, 1.5)
    kappa = np.where(denom > 1e-12, (dx_o * ddy_o - dy_o * ddx_o) / np.where(denom > 1e-12, denom, 1.0), 0.0)

    w_r_opt = np.interp(u_opt, u_raw, w_r_corr_raw)
    w_l_opt = np.interp(u_opt, u_raw, w_l_corr_raw)

    # Return smoothed track, curvature, and lateral displacement percentiles from the raw centerline
    abs_d = np.abs(d_left)
    p99_shift = float(np.percentile(abs_d, 99)) if len(abs_d) else 0.0
    max_shift = float(abs_d.max()) if len(abs_d) else 0.0
    smooth_track = np.column_stack([x_sm, y_sm, w_r_opt, w_l_opt])
    return smooth_track, kappa, p99_shift, max_shift


def _trim_crossing_widths(
    track: np.ndarray, kappa: np.ndarray, closed: bool, w_floor: float
) -> np.ndarray:
    """Minimally trim only the exact half-bars where boundary normals cross."""
    out = track.copy()
    # First enforce analytical radius-of-curvature bound: w_inner <= 0.88 / |kappa|
    pos_k = kappa > 1e-6
    neg_k = kappa < -1e-6
    if np.any(pos_k):
        lim_l = np.maximum(w_floor, 0.88 / kappa[pos_k])
        out[pos_k, 3] = np.minimum(out[pos_k, 3], lim_l)
    if np.any(neg_k):
        lim_r = np.maximum(w_floor, 0.88 / (-kappa[neg_k]))
        out[neg_k, 2] = np.minimum(out[neg_k, 2], lim_r)

    # Iteratively shrink only the exact right/left half-bars that still intersect a neighbor
    for _ in range(16):
        r_mask, l_mask = _crossing_normal_sides(out, closed=closed)
        if not (np.any(r_mask) or np.any(l_mask)):
            break
        out[r_mask, 2] = np.maximum(w_floor, 0.82 * out[r_mask, 2])
        out[l_mask, 3] = np.maximum(w_floor, 0.82 * out[l_mask, 3])
    return out


def smooth_and_resample_centerline(
    raw_track: np.ndarray,
    closed: bool = True,
    ds_prep: float = 0.5,
    k_reg: int = 3,
    s_reg: float = 10.0,
    ds_opt: float = 0.4,
    w_min: float = 0.35,
    max_refine_iters: int = 4,
) -> tuple[np.ndarray, dict]:
    """Step 6 + Gate 6b: periodic cubic B-spline smoothing, signed width compensation, and resampling.

    Scales SciPy's total residual budget ``s`` linearly with ``len(prep)`` so ``s_reg = 10.0``
    produces consistent smoothing across both short 200 m circuits and 2.5 km tracks.
    Implements the Gate 6b feedback loop: if boundary normals cross at tight hairpins, escalates
    ``s_reg`` while keeping lateral shift safely inside the corridor, and minimally trims local
    inner widths at any remaining razor-sharp apex so ``check_normals_crossing`` is ``False``.

    Returns
    -------
    smooth_track : (N, 4) float64 array
        Columns ``[x_sm, y_sm, w_r_corr, w_l_corr]`` at uniform spacing ``~ds_opt``.
    info : dict
        Validation summary (``valid``, ``normals_crossing``, ``s_reg_used``, ``max_curvature``,
        ``min_width``, ``length_m``, ``issues``).
    """
    arr = np.asarray(raw_track, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4 or len(arr) < 4:
        return arr.copy(), {
            "valid": False,
            "normals_crossing": False,
            "s_reg_used": float(s_reg),
            "max_curvature": 0.0,
            "min_width": 0.0,
            "length_m": 0.0,
            "issues": ["insufficient waypoints for spline smoothing"],
        }

    prep = interp_track(arr, ds_prep=ds_prep, closed=closed)
    w_half_med = float(np.median(0.5 * (prep[:, 2] + prep[:, 3])))
    p99_lim = max(0.75, 0.45 * w_half_med)
    max_lim = max(1.35, 0.85 * w_half_med)

    # Scale total residual budget with point count (baseline 250 pts => ~125 m track at ds_prep=0.5)
    # so s_reg=10 gives consistent ~0.20 m RMS smoothing regardless of total track length.
    len_scale = max(1.0, len(prep) / 250.0)

    best_track = None
    best_kappa = None
    best_s = float(s_reg)

    cur_s = float(s_reg)
    for _ in range(max_refine_iters + 1):
        cand, kappa, p99_shift, max_shift = _fit_bspline_once(
            prep, closed=closed, k_reg=k_reg, s_reg=cur_s * len_scale, ds_opt=ds_opt
        )
        if best_track is None or (p99_shift <= p99_lim and max_shift <= max_lim):
            best_track = cand
            best_kappa = kappa
            best_s = cur_s
        else:
            break

        check_cand = best_track.copy()
        check_cand[:, 2] = np.maximum(check_cand[:, 2], w_min)
        check_cand[:, 3] = np.maximum(check_cand[:, 3], w_min)
        valid, issues = smoothed_centerline_valid(check_cand, closed=closed, min_width=w_min - 1e-6)
        if valid:
            steps = np.linalg.norm(
                np.diff(np.vstack([check_cand[:, :2], check_cand[:1, :2]]) if closed else check_cand[:, :2], axis=0),
                axis=1,
            )
            return check_cand, {
                "valid": True,
                "normals_crossing": False,
                "s_reg_used": best_s,
                "max_curvature": float(np.abs(best_kappa).max()),
                "min_width": float(min(check_cand[:, 2].min(), check_cand[:, 3].min())),
                "length_m": float(steps.sum()),
                "issues": [],
            }
        if not any("normals cross" in msg for msg in issues):
            break
        cur_s = cur_s * 2.0 if cur_s > 0.0 else 5.0

    # Clamp widths safely above w_min and minimally trim any remaining crossing inner normals
    assert best_track is not None and best_kappa is not None
    best_track[:, 2] = np.maximum(best_track[:, 2], w_min)
    best_track[:, 3] = np.maximum(best_track[:, 3], w_min)
    if check_normals_crossing(best_track, closed=closed):
        best_track = _trim_crossing_widths(best_track, best_kappa, closed=closed, w_floor=w_min)

    valid, issues = smoothed_centerline_valid(best_track, closed=closed, min_width=w_min - 1e-6)
    steps = np.linalg.norm(
        np.diff(np.vstack([best_track[:, :2], best_track[:1, :2]]) if closed else best_track[:, :2], axis=0),
        axis=1,
    )
    return best_track, {
        "valid": valid,
        "normals_crossing": check_normals_crossing(best_track, closed=closed),
        "s_reg_used": best_s,
        "max_curvature": float(np.abs(best_kappa).max()),
        "min_width": float(min(best_track[:, 2].min(), best_track[:, 3].min())),
        "length_m": float(steps.sum()),
        "issues": issues,
    }
