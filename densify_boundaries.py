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

    # Precompute opposite-colour boundary segments for segment-crossing checks.
    # Tight segments (<= 1.15 * long_thresh) block ALL crossing links (preventing ghost
    # links from jumping straight through the opposite wall); wider segments block long gaps.
    opp_segs = None
    opp_seg_len = None
    tight_seg_lim = 0.0
    if long_thresh is not None and len(opp_xy) >= 2:
        tight_seg_lim = 1.15 * long_thresh
        opp_pairs = opp_tree.query_pairs(1.6 * long_thresh, output_type="ndarray")
        if len(opp_pairs):
            opp_segs = (opp_xy[opp_pairs[:, 0]], opp_xy[opp_pairs[:, 1]])
            opp_seg_mid = 0.5 * (opp_segs[0] + opp_segs[1])
            opp_seg_len = np.linalg.norm(opp_segs[1] - opp_segs[0], axis=1)
            opp_seg_tree = cKDTree(opp_seg_mid)
            max_opp_rad = 0.5 * float(opp_seg_len.max())

    keep = np.ones(len(dd), dtype=bool)
    for e, o_idx in enumerate(cand_opp):
        is_long = long_thresh is not None and dd[e] > long_thresh
        tol = long_clear_tol if (is_long and long_clear_tol is not None) else clear_tol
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
        if opp_segs is not None:
            s_idx = opp_seg_tree.query_ball_point(mid[e], 0.5 * dd[e] + max_opp_rad + 0.1)
            for si in s_idx:
                if not is_long and opp_seg_len[si] > tight_seg_lim:
                    continue
                if _segments_intersect(p0, p1, opp_segs[0][si], opp_segs[1][si]):
                    keep[e] = False
                    break
    return a[keep], b[keep], dd[keep]


def _link_boundary(idx, xy, max_link, closed, max_turn_deg=MAX_TURN_DEG,
                   opp_xy=None, spacing_est=None, prioritize_spacing=False):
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
        # Reject long gap links (> long_thresh) where the opposite-colour wall switches from
        # one side of the segment to the other (jumping across the infield between parallel
        # hairpin legs reverses boundary orientation and cuts through the hairpin divider).
        long_mask = dd > long_thresh
        if long_mask.any():
            opp_tree = cKDTree(opp_xy)
            d_opp, idx_opp = opp_tree.query(pts)
            d_opp_med = float(np.median(d_opp[(d_opp >= 1.8) & (d_opp <= 16.0)])) if np.any((d_opp >= 1.8) & (d_opp <= 16.0)) else 4.0
            opp_lim = max(6.5, 1.55 * d_opp_med)
            opp_vec = opp_xy[idx_opp] - pts
            keep_pol = np.ones(len(dd), dtype=bool)
            for e in np.flatnonzero(long_mask):
                ia, ib = int(a[e]), int(b[e])
                if d_opp[ia] <= opp_lim and d_opp[ib] <= opp_lim and dd[e] > 1e-9:
                    u = (pts[ib] - pts[ia]) / dd[e]
                    oa, ob = opp_vec[ia], opp_vec[ib]
                    ca = float(u[0] * oa[1] - u[1] * oa[0])
                    cb = float(u[0] * ob[1] - u[1] * ob[0])
                    if abs(ca) >= 1.2 and abs(cb) >= 1.2 and (ca * cb) < 0.0:
                        keep_pol[e] = False
            a, b, dd = a[keep_pol], b[keep_pol], dd[keep_pol]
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

    # Optionally down-prioritize tight sub-spacing ghost stubs (< 0.65 * spacing_est)
    # so normal along-wall links (~spacing_est) claim real boundary cones before nearby ghosts.
    if prioritize_spacing and spacing_est is not None and spacing_est > 0:
        order_key = np.where(dd < 0.65 * spacing_est, dd + 2.5 * spacing_est, dd)
    else:
        order_key = dd

    pairs = []
    for e in np.argsort(order_key, kind="stable"):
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


def _extract_ordered_chains(adj, n):
    """Decompose a degree <= 2 adjacency list into ordered chains (nodes, is_cycle) and sizes."""
    visited = np.zeros(n, dtype=bool)
    comp_size = np.zeros(n, dtype=int)
    chains = []
    for start_deg in (1, 2):
        for i in range(n):
            if visited[i] or len(adj[i]) != start_deg:
                continue
            ch = [i]
            visited[i] = True
            prev, cur = i, adj[i][0]
            while not visited[cur]:
                ch.append(cur)
                visited[cur] = True
                nxts = [w for w in adj[cur] if w != prev]
                if not nxts:
                    break
                prev, cur = cur, nxts[0]
            is_cyc = len(adj[ch[-1]]) == 2 and ch[0] in adj[ch[-1]]
            for u in ch:
                comp_size[u] = len(ch)
            chains.append((ch, is_cyc))
    for i in range(n):
        if not visited[i]:
            comp_size[i] = 1
    return chains, comp_size


def estimate_track_width(cones, default=4.0):
    """Scale-invariant track width estimate (m) from blue-to-yellow nearest distances.

    Works seamlessly across narrow Formula Student tracks (~2.5 m), standard FSAI tracks
    (~3.5-4.5 m), and wide full-size circuit maps (~7-12 m).
    """
    arr = np.asarray(cones, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) < 6:
        return float(default)
    b = arr[arr[:, 2] == BLUE, :2]
    y = arr[arr[:, 2] == YELLOW, :2]
    if len(b) >= 3 and len(y) >= 3:
        d_by = cKDTree(y).query(b)[0]
        valid = d_by[(d_by >= 1.8) & (d_by <= 16.0)]
        if len(valid) >= 3:
            return float(np.median(valid))
    return float(default)


def estimate_color_coherence(cones, spacing_est=None):
    """Estimate (labeled_frac, same_color_chain_frac) to check if blue/yellow labels are coherent.

    Returns
    -------
    labeled_frac : float
        Fraction of cones labelled BLUE or YELLOW.
    same_col_frac : float
        Fraction of tight geometric wall links connecting two labeled cones of the SAME colour.
        High (>= 0.82) on clean/FSAI/missing-cone/ghost-cone tracks; low on swapped-colour tracks.
    """
    from resolve_cone_colors import _build_short_geom_chains, _estimate_spacing

    arr = np.asarray(cones, dtype=np.float64)
    if len(arr) < 4:
        return 0.0, 0.0
    xy = arr[:, :2]
    col = arr[:, 2]
    is_by = (col == BLUE) | (col == YELLOW)
    labeled_frac = float(is_by.mean())
    s0 = spacing_est if spacing_est is not None else _estimate_spacing(xy)
    links = _build_short_geom_chains(xy, s0)
    # Prefer smooth degree-2 interior wall links (turn <= ~45 deg) so off-rail ghost cones
    # attached near a wall do not drag down coherence on ghost-cone maps.
    smooth_tot = 0
    smooth_same = 0
    for a in range(len(xy)):
        if len(links[a]) != 2 or not is_by[a]:
            continue
        b, c = links[a]
        if not (is_by[b] and is_by[c]):
            continue
        v1 = xy[a] - xy[b]
        v2 = xy[c] - xy[a]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-9 and n2 > 1e-9 and float((v1 @ v2) / (n1 * n2)) > 0.70:
            smooth_tot += 2
            if col[a] == col[b]:
                smooth_same += 1
            if col[a] == col[c]:
                smooth_same += 1
    if smooth_tot >= 8:
        return labeled_frac, (smooth_same / smooth_tot)

    tot = 0
    same = 0
    for a in range(len(xy)):
        for b in links[a]:
            if a < b and is_by[a] and is_by[b]:
                if float(np.linalg.norm(xy[a] - xy[b])) <= 1.30 * s0:
                    tot += 1
                    if col[a] == col[b]:
                        same += 1
    return labeled_frac, (same / max(tot, 1))


def prune_off_rail_ghosts(cones, spacing_est=None):
    """Conservatively remove off-rail / inside-corridor ghost cones on color-coherent maps.

    Only drops unchained or tiny-stub (size <= 2) non-orange cones that clearly violate the
    two-rail corridor geometry (sandwiched inside the track, too close to the opposite-colour
    wall, or cluttering sideways beside an intact degree-2 interior wall). Leaves sparse
    isolated real cones on missing-cone stretches untouched.
    """
    from load_cone_map import ORANGE_BIG, ORANGE_SMALL, UNKNOWN
    from resolve_cone_colors import _estimate_spacing

    arr = np.asarray(cones, dtype=np.float64)
    n = len(arr)
    if n < 8:
        return arr.copy()
    xy = arr[:, :2]
    col = arr[:, 2]
    s0 = spacing_est if spacing_est is not None else _estimate_spacing(xy)

    adj = [[] for _ in range(n)]
    for cid in (BLUE, YELLOW):
        idx = np.flatnonzero(col == cid)
        if len(idx) < 2:
            continue
        # Do not pass opp_xy here: unpruned wrong-colour ghosts sitting near a real wall
        # would otherwise shatter the real wall chain and shield themselves from pruning.
        pairs = _link_boundary(
            idx, xy, max_link=1.55 * s0, closed=True, max_turn_deg=70.0,
            opp_xy=None, spacing_est=s0, prioritize_spacing=True,
        )
        for a, b in pairs:
            adj[a].append(b)
            adj[b].append(a)

    # Cut any non-smooth chain edge that crosses a straight opposite-colour wall segment
    # (turn <= ~32 deg), disconnecting ghosts that chain straight through the opposite rail.
    def _is_smooth_seg(u, v):
        for node, other in ((u, v), (v, u)):
            if len(adj[node]) != 2:
                return False
            prv = adj[node][0] if adj[node][1] == other else adj[node][1]
            v1 = xy[node] - xy[prv]
            v2 = xy[other] - xy[node]
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-9 or n2 < 1e-9 or float((v1 @ v2) / (n1 * n2)) < 0.85:
                return False
        return True

    sm_trees = {}
    for cid in (BLUE, YELLOW):
        segs = [
            (xy[a], xy[b])
            for a in range(n)
            for b in adj[a]
            if a < b and col[a] == cid and col[b] == cid
            and float(np.linalg.norm(xy[a] - xy[b])) <= 1.35 * s0
            and _is_smooth_seg(a, b)
        ]
        if segs:
            sp0 = np.array([s[0] for s in segs])
            sp1 = np.array([s[1] for s in segs])
            smid = 0.5 * (sp0 + sp1)
            max_sr = 0.5 * float(np.linalg.norm(sp1 - sp0, axis=1).max())
            sm_trees[cid] = (sp0, sp1, cKDTree(smid), max_sr)

    to_cut = []
    for a in range(n):
        if col[a] not in (BLUE, YELLOW):
            continue
        opp = YELLOW if col[a] == BLUE else BLUE
        if opp not in sm_trees:
            continue
        sp0, sp1, stree, max_sr = sm_trees[opp]
        for b in adj[a]:
            if a < b and col[b] == col[a] and not _is_smooth_seg(a, b):
                rm = 0.5 * (xy[a] + xy[b])
                r_half = 0.5 * float(np.linalg.norm(xy[b] - xy[a]))
                for si in stree.query_ball_point(rm, r_half + max_sr + 0.05):
                    if _segments_intersect(xy[a], xy[b], sp0[si], sp1[si]):
                        to_cut.append((a, b))
                        break
    for a, b in to_cut:
        if b in adj[a]:
            adj[a].remove(b)
        if a in adj[b]:
            adj[b].remove(a)

    _, csz = _extract_ordered_chains(adj, n)
    long_b = np.flatnonzero((col == BLUE) & (csz >= 3))
    long_y = np.flatnonzero((col == YELLOW) & (csz >= 3))
    if len(long_b) < 4 or len(long_y) < 4:
        return arr.copy()

    tb = cKDTree(xy[long_b])
    ty = cKDTree(xy[long_y])
    db_y = ty.query(xy[long_b])[0]
    valid_w = db_y[(db_y >= 1.8) & (db_y <= 16.0)]
    w_est = float(np.median(valid_w)) if len(valid_w) else estimate_track_width(arr)

    deg = np.array([len(a) for a in adj])
    int_b = np.flatnonzero((col == BLUE) & (csz >= 4) & (deg == 2))
    int_y = np.flatnonzero((col == YELLOW) & (csz >= 4) & (deg == 2))
    d_lb = tb.query(xy)[0]
    d_ly = ty.query(xy)[0]
    d_ib = cKDTree(xy[int_b]).query(xy)[0] if len(int_b) else np.full(n, 99.0)
    d_iy = cKDTree(xy[int_y]).query(xy)[0] if len(int_y) else np.full(n, 99.0)

    is_orange = np.isin(col, (ORANGE_BIG, ORANGE_SMALL))
    small = (csz <= 3) & ~is_orange
    opp_too_close = np.where(
        col == BLUE, d_ly < 0.72 * w_est,
        np.where(col == YELLOW, d_lb < 0.72 * w_est, False),
    )
    # Also drop degree-1 chain tips sitting directly on the opposite interior rail.
    tip_on_opp = (deg <= 1) & ~is_orange & np.where(
        col == BLUE, d_iy < 0.62 * w_est,
        np.where(col == YELLOW, d_ib < 0.62 * w_est, False),
    )
    sandwiched = (d_lb < 0.82 * w_est) & (d_ly < 0.82 * w_est)
    beside_int_wall = np.where(
        col == BLUE, d_ib < 0.85 * w_est,
        np.where(col == YELLOW, d_iy < 0.85 * w_est, False),
    )
    outside_ghost = np.where(
        col == BLUE, (d_ly > 1.75 * w_est) & (d_ib < 1.5 * w_est),
        np.where(col == YELLOW, (d_lb > 1.75 * w_est) & (d_iy < 1.5 * w_est), False),
    )
    # Drop stray unlabelled ghost cones on color-coherent maps (so they cannot sit on a rail
    # and break the strict blue-yellow corridor).
    stray_unknown = col == UNKNOWN
    drop = (small & (opp_too_close | sandwiched | beside_int_wall | outside_ghost)) | tip_on_opp | stray_unknown
    if np.count_nonzero(drop) > 0.35 * n:
        return arr.copy()
    return arr[~drop].copy()


def _hermite_samples(p, q, n_new, p_prev=None, q_next=None):
    """Sample ``n_new`` interior points along a smooth cubic Hermite curve (or line) p -> q."""
    ts = np.arange(1, n_new + 1, dtype=np.float64) / (n_new + 1)
    dv = q - p
    gap = float(np.linalg.norm(dv))
    if gap < 1e-9:
        return np.repeat(p[None, :], n_new, axis=0)
    u = dv / gap
    ta = u
    tb = u
    if p_prev is not None:
        v0 = p - p_prev
        nv0 = float(np.linalg.norm(v0))
        if nv0 > 1e-9 and float((v0 / nv0) @ u) > 0.55:
            ta = v0 / nv0
    if q_next is not None:
        v1 = q_next - q
        nv1 = float(np.linalg.norm(v1))
        if nv1 > 1e-9 and float((v1 / nv1) @ u) > 0.55:
            tb = v1 / nv1
    h00 = 2.0 * ts ** 3 - 3.0 * ts ** 2 + 1.0
    h10 = ts ** 3 - 2.0 * ts ** 2 + ts
    h01 = -2.0 * ts ** 3 + 3.0 * ts ** 2
    h11 = ts ** 3 - ts ** 2
    return h00[:, None] * p + h10[:, None] * (ta * gap) + h01[:, None] * q + h11[:, None] * (tb * gap)


def _mirror_opposite_walls(cones, chains, s0, use_color):
    """Project virtual opposite-wall cones inward from intact smooth chains across missing-cone holes."""
    from load_cone_map import UNKNOWN

    xy = cones[:, :2]
    col = cones[:, 2]
    if len(xy) < 6 or not chains:
        return cones

    tree = cKDTree(xy)
    w_rough = estimate_track_width(cones)
    search_r = max(6.5, 1.55 * w_rough)
    w_min_hit = max(1.8, 0.55 * w_rough)
    w_max_hit = max(6.2, 1.50 * w_rough)
    lat_min_hit = max(1.6, 0.48 * w_rough)

    width_samples = []
    chain_side = []
    chain_w = []
    for ch, is_cyc in chains:
        m = len(ch)
        if m < 4:
            chain_side.append(0)
            chain_w.append(w_rough)
            continue
        pos_hits = []
        neg_hits = []
        ch_set = set(ch)
        for k in range(m):
            if not is_cyc and (k == 0 or k == m - 1):
                continue
            p_prev = xy[ch[(k - 1) % m]]
            p_cur = xy[ch[k]]
            p_next = xy[ch[(k + 1) % m]]
            t = p_next - p_prev
            nt = float(np.linalg.norm(t))
            if nt < 1e-9:
                continue
            t /= nt
            nrm = np.array([-t[1], t[0]])
            best_p = 99.0
            best_n = 99.0
            for j in tree.query_ball_point(p_cur, search_r):
                if j == ch[k] or (j in ch_set and (j == ch[(k - 1) % m] or j == ch[(k + 1) % m])):
                    continue
                if use_color and col[ch[k]] in (BLUE, YELLOW) and col[j] in (BLUE, YELLOW) and col[j] == col[ch[k]]:
                    continue
                dv = xy[j] - p_cur
                dist = float(np.linalg.norm(dv))
                lat = float(dv @ nrm)
                lon = abs(float(dv @ t))
                if w_min_hit <= dist <= w_max_hit and abs(lat) >= lat_min_hit and lon <= 0.65 * abs(lat):
                    if lat > 0 and dist < best_p:
                        best_p = dist
                    elif lat < 0 and dist < best_n:
                        best_n = dist
            if best_p < 90.0:
                pos_hits.append(best_p)
            if best_n < 90.0:
                neg_hits.append(best_n)
        if len(pos_hits) >= 4 and len(pos_hits) >= 2.0 * len(neg_hits):
            chain_side.append(+1)
            w_c = float(np.median(pos_hits))
            chain_w.append(w_c)
            width_samples.extend(pos_hits)
        elif len(neg_hits) >= 4 and len(neg_hits) >= 2.0 * len(pos_hits):
            chain_side.append(-1)
            w_c = float(np.median(neg_hits))
            chain_w.append(w_c)
            width_samples.extend(neg_hits)
        else:
            chain_side.append(0)
            chain_w.append(w_rough)

    if len(width_samples) < 5:
        return cones
    w_est = float(np.median(width_samples))
    cos_kink = float(np.cos(np.radians(65.0)))
    min_hole_dist = max(2.8, 0.78 * s0)
    min_added_sep = max(2.2, 0.65 * s0)

    opp_trees = {}
    if use_color:
        for cid_opp in (BLUE, YELLOW):
            opp_pts = xy[col == cid_opp]
            if len(opp_pts):
                opp_trees[cid_opp] = cKDTree(opp_pts)

    added_pts = []
    added_cols = []
    for cid_ch, (ch, is_cyc) in enumerate(chains):
        side = chain_side[cid_ch]
        if side == 0 or len(ch) < 5:
            continue
        m = len(ch)
        w_loc = float(np.clip(chain_w[cid_ch], 0.80 * w_est, 1.25 * w_est))
        ch_cols = col[ch]
        nb = int(np.sum(ch_cols == BLUE))
        ny = int(np.sum(ch_cols == YELLOW))
        if use_color and nb > ny and nb >= 2:
            opp_col = YELLOW
        elif use_color and ny > nb and ny >= 2:
            opp_col = BLUE
        else:
            opp_col = UNKNOWN
        opp_tree = opp_trees.get(opp_col)
        ch_tree = cKDTree(xy[ch])
        for k in range(m):
            if not is_cyc and (k == 0 or k == m - 1):
                continue
            p_prev = xy[ch[(k - 1) % m]]
            p_cur = xy[ch[k]]
            p_next = xy[ch[(k + 1) % m]]
            v1 = p_cur - p_prev
            v2 = p_next - p_cur
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-9 or n2 < 1e-9:
                continue
            if float((v1 @ v2) / (n1 * n2)) < cos_kink:
                continue
            # Never mirror from an intact cone that ALREADY has a real opposite-colour partner
            # across the track within 1.35 * w_loc (prevents projecting into the infield when a
            # tight hairpin flips orientation).
            if opp_tree is not None and float(opp_tree.query(p_cur)[0]) <= 1.35 * w_loc:
                continue
            t = (v1 / n1) + (v2 / n2)
            nt = float(np.linalg.norm(t))
            if nt < 1e-9:
                continue
            t /= nt
            n_in = side * np.array([-t[1], t[0]])
            q = p_cur + w_loc * n_in
            # Also skip if the opposite side (-n_in) already has a close opposite-colour cone.
            if opp_tree is not None and float(opp_tree.query(p_cur - w_loc * n_in)[0]) < 0.75 * w_loc:
                continue
            if float(ch_tree.query(q)[0]) < 0.80 * w_loc:
                continue
            if float(tree.query(q)[0]) < min_hole_dist:
                continue
            if float(tree.query(0.5 * (p_cur + q))[0]) < 0.42 * w_loc:
                continue
            if added_pts:
                if float(np.linalg.norm(np.asarray(added_pts) - q, axis=1).min()) < min_added_sep:
                    continue
            added_pts.append(q)
            added_cols.append(opp_col)

    if len(added_pts) < 2:
        return cones
    ap = np.asarray(added_pts, dtype=np.float64)
    ac = np.asarray(added_cols, dtype=np.float64)
    # Drop lone isolated mirrored cones (typically sharp-hairpin artifacts);
    # real missing-wall sections produce 2+ nearby same-colour mirrored cones.
    dmat = np.linalg.norm(ap[:, None, :] - ap[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    dmat[ac[:, None] != ac[None, :]] = np.inf
    keep = dmat.min(axis=1) <= max(6.5, 2.0 * s0)
    if not np.any(keep):
        return cones
    new_rows = np.column_stack([ap[keep], ac[keep]])
    return np.vstack([cones, new_rows])


def _densify_same_curve_pass(cones, max_gap, max_wrap_gap, closed, ordered, max_turn_deg, spacing_est,
                             predict_opposite=False):
    """Single interpolation pass along each boundary curve separately (with optional opposite-wall mirroring)."""
    existing_tree = cKDTree(cones[:, :2]) if len(cones) else None
    xy = cones[:, :2]
    added_xy = []
    inserted = {}
    all_adj = [[] for _ in range(len(cones))]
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
                idx, xy, max_wrap_gap, closed, max_turn_deg,
                opp_xy=opp_xy, spacing_est=spacing_est, prioritize_spacing=predict_opposite,
            )

        adj_c = {int(i): [] for i in idx}
        for a, b in pairs:
            ia, ib = int(a), int(b)
            adj_c[ia].append(ib)
            adj_c[ib].append(ia)
            all_adj[ia].append(ib)
            all_adj[ib].append(ia)

        for a, b in pairs:
            ia, ib = int(a), int(b)
            p, q = xy[ia], xy[ib]
            gap = float(np.hypot(*(q - p)))
            if gap <= max_gap or gap > max_wrap_gap:
                continue
            n_new = int(np.ceil(gap / max_gap)) - 1
            if not ordered and n_new >= 2:
                prev_nbrs = [w for w in adj_c[ia] if w != ib]
                next_nbrs = [w for w in adj_c[ib] if w != ia]
                p_prev = xy[prev_nbrs[0]] if prev_nbrs else None
                q_next = xy[next_nbrs[0]] if next_nbrs else None
                pts = _hermite_samples(p, q, n_new, p_prev=p_prev, q_next=q_next)
            else:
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
                inserted.setdefault(ia, []).append(
                    np.column_stack([arr, np.full(len(arr), color)])
                )

    rows = []
    for i in range(len(cones)):
        rows.append(cones[i : i + 1])
        rows.extend(inserted.get(i, []))
    dense = np.vstack(rows)

    if predict_opposite and not ordered and len(cones) >= 8:
        s0 = spacing_est if spacing_est is not None else 3.8
        chains, _ = _extract_ordered_chains(all_adj, len(cones))
        # Map original cone index -> new row index in `dense` before mirroring against
        # the already-bridged map so mirroring only fills genuine remaining curved holes.
        orig_to_new = np.empty(len(cones), dtype=int)
        pos = 0
        for i in range(len(cones)):
            orig_to_new[i] = pos
            pos += 1 + sum(len(blk) for blk in inserted.get(i, []))
        remapped_chains = [([int(orig_to_new[u]) for u in ch], is_cyc) for ch, is_cyc in chains]
        dense = _mirror_opposite_walls(dense, remapped_chains, s0=s0, use_color=True)
    return dense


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
        n = len(cones)
        s0 = spacing_est if spacing_est is not None else 3.5
        links = _build_short_geom_chains(xy, s0)
        tree = cKDTree(xy)
        inserted = {}
        added_xy = []

        # 1. Fill sparse links already inside short geometric chains (> max_gap).
        for a in range(n):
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
                added_xy.extend(pts)

        # 2. Tangent-guided long-gap bridging between open chain endpoints up to max_wrap_gap.
        chains, _ = _extract_ordered_chains(links, n)
        endpoints = []
        for cid_ch, (ch, is_cyc) in enumerate(chains):
            if is_cyc or len(ch) < 3:
                continue
            t0 = xy[ch[0]] - xy[ch[1]]
            n0 = float(np.linalg.norm(t0))
            if n0 > 1e-9:
                endpoints.append((ch[0], t0 / n0, cid_ch))
            t1 = xy[ch[-1]] - xy[ch[-2]]
            n1 = float(np.linalg.norm(t1))
            if n1 > 1e-9:
                endpoints.append((ch[-1], t1 / n1, cid_ch))

        wsegs = [(xy[a], xy[b]) for a in range(n) for b in links[a] if a < b]
        if wsegs:
            sp0 = np.array([s[0] for s in wsegs])
            sp1 = np.array([s[1] for s in wsegs])
            smid = 0.5 * (sp0 + sp1)
            srad = 0.5 * np.linalg.norm(sp1 - sp0, axis=1)
            stree = cKDTree(smid)
            max_sr = float(srad.max())
        else:
            stree = None

        bridge_cands = []
        for i in range(len(endpoints)):
            a, ta, cida = endpoints[i]
            for j in range(i + 1, len(endpoints)):
                b, tb, cidb = endpoints[j]
                if cida == cidb and len(chains[cida][0]) < 8:
                    continue
                dv = xy[b] - xy[a]
                d = float(np.linalg.norm(dv))
                if d <= max_gap or d > max_wrap_gap:
                    continue
                u = dv / d
                ca = float(ta @ u)
                cb = float(tb @ (-u))
                if ca < 0.57 or cb < 0.57:
                    continue
                n_new = max(1, int(np.ceil(d / max_gap)) - 1)
                pts = _hermite_samples(xy[a], xy[b], n_new, p_prev=xy[a] - ta, q_next=xy[b] - tb)
                if float(tree.query(pts)[0].min()) < 0.48 * s0:
                    continue
                cross = False
                if stree is not None:
                    poly = np.vstack([xy[a], pts, xy[b]])
                    for k in range(len(poly) - 1):
                        p1, p2 = poly[k], poly[k + 1]
                        rm = 0.5 * (p1 + p2)
                        rl = float(np.linalg.norm(p2 - p1))
                        for si in stree.query_ball_point(rm, 0.5 * rl + max_sr + 0.05):
                            if (
                                np.allclose(sp0[si], xy[a]) or np.allclose(sp1[si], xy[a])
                                or np.allclose(sp0[si], xy[b]) or np.allclose(sp1[si], xy[b])
                            ):
                                continue
                            if _segments_intersect(p1, p2, sp0[si], sp1[si]):
                                cross = True
                                break
                        if cross:
                            break
                if cross:
                    continue
                bridge_cands.append((d * (2.2 - 0.6 * (ca + cb)), i, j, a, pts))

        bridge_cands.sort(key=lambda item: item[0])
        used_ep = set()
        for _, i, j, a, pts in bridge_cands:
            if i in used_ep or j in used_ep:
                continue
            used_ep.add(i)
            used_ep.add(j)
            keep_pts = []
            for pt in pts:
                if float(tree.query(pt)[0]) < 0.55 * s0:
                    continue
                if added_xy and min(float(np.hypot(*(pt - prev))) for prev in added_xy) < 1.4:
                    continue
                keep_pts.append(pt)
                added_xy.append(pt)
            if keep_pts:
                arr = np.asarray(keep_pts, dtype=np.float64)
                inserted.setdefault(int(a), []).append(
                    np.column_stack([arr, np.full(len(arr), cones[a, 2])])
                )

        rows = []
        orig_to_new = np.empty(n, dtype=int)
        pos = 0
        for i in range(n):
            orig_to_new[i] = pos
            rows.append(cones[i : i + 1])
            blks = inserted.get(i, [])
            rows.extend(blks)
            pos += 1 + sum(len(blk) for blk in blks)
        dense = np.vstack(rows)

        if predict_opposite and n >= 8:
            remapped_chains = [([int(orig_to_new[u]) for u in ch], is_cyc) for ch, is_cyc in chains]
            dense = _mirror_opposite_walls(dense, remapped_chains, s0=s0, use_color=False)
        return dense

    return _densify_same_curve_pass(
        cones, max_gap, max_wrap_gap, closed, ordered, max_turn_deg, spacing_est,
        predict_opposite=predict_opposite,
    )