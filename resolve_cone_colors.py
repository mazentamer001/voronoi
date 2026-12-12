"""Pipeline step between clean_cones and densify_boundaries.

Turns a noisy cone array into one that contains only blue and yellow cones:

  1. local two-rail corridor model -> fits a pair of parallel (possibly curved)
     boundary rails around each cone so opposite-side cones vote *against* their
     colour rather than cross-contaminating narrow tracks, and flags redundant
     corridor / outside ghost cones.
  2. multi-pass colour propagation -> resolves unknown / orange cones and flips
     swapped colours along both rails simultaneously.
  3. topology ghost pruning -> links each boundary avoiding opposite-colour
     crossings and removes short off-line side-ghosts and isolated strays without
     deleting real cones on wide corners or sparse stretches.

Orange cones are relabelled by side like any other unresolved cone, and their
original positions are returned in ``gate`` for downstream loop-closure steps.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from densify_boundaries import _link_boundary
from load_cone_map import BLUE, ORANGE_BIG, ORANGE_SMALL, UNKNOWN, YELLOW

_ORANGE = (ORANGE_BIG, ORANGE_SMALL)
_EPS = 1e-6

_ANGLES = np.linspace(0.0, np.pi, 18, endpoint=False)
_COS_A = np.cos(_ANGLES)
_SIN_A = np.sin(_ANGLES)
_KAPPAS = np.array([-0.24, -0.12, 0.0, 0.12, 0.24])
_N_GRID = np.linspace(-7.0, 7.0, 29)
_G_SEP = np.abs(_N_GRID[:, None] - _N_GRID[None, :])
_VALID_PAIR = (_G_SEP >= 2.5) & (_G_SEP <= 6.5)
# Preference for one of the two fitted rails to pass through cone i (n=0),
# compensating for cone i itself being excluded from nbrs_o so 4-rail hairpin
# necks don't pair two other rails that skip cone i.
_NEAR_ZERO_BONUS = 0.90 * np.exp(
    -0.5 * (np.minimum(np.abs(_N_GRID[:, None]), np.abs(_N_GRID[None, :])) / 0.65) ** 2
)


class ColorResolution(NamedTuple):
    cones: np.ndarray        # (M, 3) x, y, color; only BLUE / YELLOW, original order kept
    gate: np.ndarray         # (G, 2) positions of the orange cones in the input
    n_flipped: int           # labelled cones whose colour was corrected
    n_relabeled: int         # unknown / orange cones that received a colour
    n_dropped: int           # unresolved / ghost cones removed
    radius: float            # voting / spacing scale actually used


def _vote(tree, ref_labels, query_xy, k, radius, exclude_self):
    """Inverse-distance^2 weighted vote of the nearest labelled cones."""
    kq = k + 1 if exclude_self else k
    d, idx = tree.query(query_xy, k=kq, distance_upper_bound=radius)
    d = d.reshape(len(query_xy), -1)
    idx = idx.reshape(len(query_xy), -1)
    if exclude_self:
        d, idx = d[:, 1:], idx[:, 1:]

    valid = np.isfinite(d)
    w = np.where(valid, 1.0 / np.maximum(d, _EPS) ** 2, 0.0)
    lab = np.where(valid, ref_labels[np.minimum(idx, tree.n - 1)], -1)
    wb = (w * (lab == BLUE)).sum(axis=1)
    wy = (w * (lab == YELLOW)).sum(axis=1)
    return wb, wy, valid.sum(axis=1)


def _estimate_spacing(xy: np.ndarray) -> float:
    """Estimate typical along-boundary spacing while ignoring tight ghost clutter."""
    if len(xy) < 3:
        return 3.5
    k = min(6, len(xy))
    dists = cKDTree(xy).query(xy, k=k)[0][:, 1:]
    valid = dists[(dists >= 1.5) & (dists <= 7.0)]
    return float(np.median(valid)) if len(valid) else 3.5


def _build_short_geom_chains(xy: np.ndarray, s0: float) -> list[list[int]]:
    """Build colour-blind short boundary chains using smoothed curve tangents."""
    n = len(xy)
    if n < 3:
        return [[] for _ in range(n)]
    tree = cKDTree(xy)
    T = np.zeros((n, 2, 2), dtype=np.float64)
    for i in range(n):
        nbrs = [j for j in tree.query_ball_point(xy[i], 2.2 * s0) if j != i]
        if len(nbrs) < 2:
            continue
        dv = xy[nbrs] - xy[i]
        d = np.linalg.norm(dv, axis=1)
        u_vec = dv / np.maximum(d[:, None], 1e-9)
        dots = u_vec @ u_vec.T
        w_d = np.exp(-0.5 * (d / (1.15 * s0)) ** 2)
        sc_mat = np.where(dots < -0.15, (-dots) * (w_d[:, None] * w_d[None, :]), 0.0)
        np.fill_diagonal(sc_mat, 0.0)
        best_flat = int(np.argmax(sc_mat))
        best_sc = float(sc_mat.ravel()[best_flat])
        if best_sc <= 0.0:
            continue
        a, b = np.unravel_index(best_flat, sc_mat.shape)
        tang = u_vec[a] - u_vec[b]
        tang /= max(float(np.linalg.norm(tang)), 1e-9)
        orth = np.abs(u_vec @ tang) < 0.55
        orth_sc = float(sc_mat[np.ix_(orth, orth)].max()) if np.count_nonzero(orth) >= 2 else 0.0
        ratio = max(0.05, (best_sc - 0.85 * orth_sc) / (best_sc + 1e-9))
        T[i] = (best_sc * ratio) * np.outer(tang, tang)

    for _ in range(4):
        T_new = T.copy()
        for i in range(n):
            nbrs = tree.query_ball_point(xy[i], 1.8 * s0)
            w = np.exp(-0.5 * (np.linalg.norm(xy[nbrs] - xy[i], axis=1) / (1.1 * s0)) ** 2)
            T_new[i] = 0.4 * T[i] + 0.6 * (w[:, None, None] * T[nbrs]).sum(axis=0)
        T = T_new
    tangents = np.array([np.linalg.eigh(T[i])[1][:, 1] for i in range(n)])

    short_list = []
    for a, b in tree.query_pairs(1.65 * s0, output_type="ndarray"):
        dv = xy[b] - xy[a]
        d = float(np.linalg.norm(dv))
        if d < 0.4:
            continue
        la = abs(float(dv[0] * (-tangents[a, 1]) + dv[1] * tangents[a, 0]))
        lb = abs(float(dv[0] * (-tangents[b, 1]) + dv[1] * tangents[b, 0]))
        if max(la, lb) <= 1.38 or (d <= 1.05 * s0 and min(la, lb) <= 1.25):
            short_list.append((d + 0.6 * max(la, lb), d, int(a), int(b)))
    short_list.sort()

    links: list[list[int]] = [[] for _ in range(n)]
    cos_lim = -np.cos(np.radians(80.0))
    for _, _, a, b in short_list:
        if len(links[a]) >= 2 or len(links[b]) >= 2:
            continue
        ok = True
        for end, other in ((a, b), (b, a)):
            for k in links[end]:
                v1, v2 = xy[k] - xy[end], xy[other] - xy[end]
                if float(v1 @ v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-9) > cos_lim:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            links[a].append(b)
            links[b].append(a)
    return links


def _best_two_rail_fit(dv_o, w_dist, b_o=None, col_weight=0.25, sigma_n=0.65):
    """Find the best curved 2-rail corridor fit in a cone's local neighbourhood."""
    s_all = dv_o[:, 0][None, :] * _COS_A[:, None] + dv_o[:, 1][None, :] * _SIN_A[:, None]
    n_all = -dv_o[:, 0][None, :] * _SIN_A[:, None] + dv_o[:, 1][None, :] * _COS_A[:, None]
    wb_o = (w_dist * b_o) if b_o is not None else None

    best_sc = -1.0
    best_cfg = None
    for kap in _KAPPAS:
        n_cur = n_all - 0.5 * kap * (s_all ** 2)
        diff = n_cur[:, :, None] - _N_GRID[None, None, :]
        kern = np.exp(-0.5 * (diff / sigma_n) ** 2)
        dens = (kern * w_dist[None, :, None]).sum(axis=1)
        score_base = (
            np.minimum(dens[:, :, None], dens[:, None, :])
            + 0.35 * (dens[:, :, None] + dens[:, None, :])
            + _NEAR_ZERO_BONUS[None, :, :]
        )
        if wb_o is not None and col_weight > 0.0:
            csum = (kern * wb_o[None, :, None]).sum(axis=1)
            score_base = score_base + col_weight * np.abs(csum[:, :, None] - csum[:, None, :])
        pair_sc = np.where(_VALID_PAIR[None, :, :], score_base, -1.0)
        flat_idx = int(np.argmax(pair_sc))
        sc = float(pair_sc.ravel()[flat_idx])
        if sc > best_sc:
            best_sc = sc
            a_idx, g1, g2 = np.unravel_index(flat_idx, pair_sc.shape)
            best_cfg = (
                _N_GRID[g1],
                _N_GRID[g2],
                n_cur[a_idx],
                s_all[a_idx],
                dens[a_idx, g1],
                dens[a_idx, g2],
            )
    return best_cfg


def _rail_is_continuous(on_rail, s_best, dist_o, dv_o, s0):
    """True if a rail already has a cone near s=0 or tightly spans across s=0."""
    if not np.any(on_rail):
        return False
    if np.any(dist_o[on_rail] <= 0.48 * s0):
        return True
    idx_r = np.flatnonzero(on_rail)
    s_r = s_best[on_rail]
    fwd = idx_r[s_r > 0]
    bwd = idx_r[s_r < 0]
    if len(fwd) and len(bwd):
        i_f = fwd[int(np.argmin(s_r[s_r > 0]))]
        i_b = bwd[int(np.argmax(s_r[s_r < 0]))]
        return float(np.linalg.norm(dv_o[i_f] - dv_o[i_b])) <= 1.25 * s0
    return False


def _fit_corridor_patches(xy: np.ndarray, s0: float, orig_bias: np.ndarray | None = None):
    """Build per-cone rail weights and flag clear corridor ghosts."""
    n = len(xy)
    tree = cKDTree(xy)
    patch_radius = float(np.clip(2.2 * s0, 6.5, 9.0))
    patch_data = [None] * n
    corridor_ghost = np.zeros(n, dtype=bool)
    outside_ghost = np.zeros(n, dtype=bool)

    for i in range(n):
        nbrs = tree.query_ball_point(xy[i], patch_radius)
        nbrs_o = np.array([j for j in nbrs if j != i], dtype=int)
        if len(nbrs_o) < 2:
            outside_ghost[i] = True
            continue

        dv_o = xy[nbrs_o] - xy[i]
        dist_o = np.linalg.norm(dv_o, axis=1)
        w_dist = np.exp(-0.5 * (dist_o / (1.3 * s0)) ** 2)
        b_o = orig_bias[nbrs_o] if orig_bias is not None else None

        n1, n2, n_best, s_best, d1, d2 = _best_two_rail_fit(dv_o, w_dist, b_o=b_o)
        width = abs(n1 - n2)
        if abs(n2) < abs(n1):
            n1, n2 = n2, n1
            d1, d2 = d2, d1

        on_r1 = np.abs(n_best - n1) <= 1.0
        on_r2 = np.abs(n_best - n2) <= 1.0
        r1_redundant = _rail_is_continuous(on_r1, s_best, dist_o, dv_o, s0)
        r2_redundant = _rail_is_continuous(on_r2, s_best, dist_o, dv_o, s0)

        # Cone sitting genuinely inside the corridor (not on its own rail at n=0):
        own_near = int(np.count_nonzero((np.abs(n_best) <= 1.0) & (np.abs(s_best) >= 1.2)))
        if n1 * n2 < 0 and min(abs(n1), abs(n2)) >= max(1.4, 0.35 * width) and own_near == 0:
            if r1_redundant and not r2_redundant and abs(n1) <= 2.2 and abs(n2) <= 2.6:
                # Rail 1 is already full across s=0 while rail 2 has a gap: cone i
                # is a position-shifted cone from rail 2, not rail 1.
                n1, n2 = n2, n1
                d1, d2 = d2, d1
            elif (
                r1_redundant
                and r2_redundant
                and min(abs(n1), abs(n2)) >= max(1.35, 0.38 * width)
                and np.any(on_r2 & (np.abs(s_best) <= 1.1 * s0))
            ):
                corridor_ghost[i] = True
        # Ghost sitting outside both rails while rail 1 is already continuous near s=0.
        elif n1 * n2 > 0 and abs(n1) >= 1.8 and min(d1, d2) >= 0.50 and r1_redundant and own_near == 0:
            outside_ghost[i] = True

        w1 = np.exp(-0.5 * ((n_best - n1) / 0.8) ** 2) * w_dist
        w2 = np.exp(-0.5 * ((n_best - n2) / 0.8) ** 2) * w_dist
        patch_data[i] = (nbrs_o, w1, w2)

    return patch_data, corridor_ghost, outside_ghost


def _repair_singular_swaps(xy: np.ndarray, pred: np.ndarray, keep: np.ndarray, s0: float):
    """Flip isolated / degree<=1 cones that lie smoothly on the opposite boundary chord."""
    n = len(xy)
    max_link = max(8.0, 2.5 * s0)
    deg = np.zeros(n, dtype=int)
    for color in (BLUE, YELLOW):
        idx = np.flatnonzero(keep & (pred == color))
        if len(idx) < 4:
            continue
        opp_xy = xy[keep & (pred == (1 - color))]
        pairs = _link_boundary(
            idx, xy, max_link=max_link, closed=True, max_turn_deg=105.0,
            opp_xy=opp_xy, spacing_est=s0,
        )
        for a, b in pairs:
            deg[a] += 1
            deg[b] += 1

    flips = []
    cos_smooth = -np.cos(np.radians(55.0))
    for color in (BLUE, YELLOW):
        opp = 1 - color
        cand_idx = np.flatnonzero(keep & (pred == color) & (deg <= 1))
        opp_idx = np.flatnonzero(keep & (pred == opp))
        if len(cand_idx) == 0 or len(opp_idx) < 2:
            continue
        opp_tree = cKDTree(xy[opp_idx])
        for i in cand_idx:
            dists, locs = opp_tree.query(
                xy[i], k=min(4, len(opp_idx)), distance_upper_bound=1.55 * s0
            )
            dists = np.atleast_1d(dists)
            locs = np.atleast_1d(locs)
            nbrs = opp_idx[locs[np.isfinite(dists)]]
            if len(nbrs) < 2:
                continue
            on_opp_chord = False
            for a_k in range(len(nbrs)):
                u = nbrs[a_k]
                vu = xy[u] - xy[i]
                du = float(np.linalg.norm(vu))
                if du < 0.25 * s0:
                    continue
                for b_k in range(a_k + 1, len(nbrs)):
                    v = nbrs[b_k]
                    vv = xy[v] - xy[i]
                    dv = float(np.linalg.norm(vv))
                    if dv < 0.25 * s0:
                        continue
                    if float(vu @ vv) / (du * dv) >= cos_smooth:
                        continue
                    seg = xy[v] - xy[u]
                    seg_len = float(np.linalg.norm(seg))
                    if seg_len > 2.4 * s0 or seg_len < 1e-9:
                        continue
                    t = float(np.clip(((xy[i] - xy[u]) @ seg) / (seg_len ** 2), 0.0, 1.0))
                    perp = float(np.linalg.norm(xy[i] - (xy[u] + t * seg)))
                    if perp <= 1.0:
                        on_opp_chord = True
                        break
                if on_opp_chord:
                    break
            if on_opp_chord:
                flips.append((i, opp))

    for i, opp in flips:
        pred[i] = opp

    # Second pass: flip tiny disconnected 1-4 cone islands that sit right on the
    # opposite boundary (much closer to the opposite main component than their own).
    island_flips = []
    for color in (BLUE, YELLOW):
        opp = 1 - color
        idx = np.flatnonzero(keep & (pred == color))
        opp_idx = np.flatnonzero(keep & (pred == opp))
        if len(idx) < 16 or len(opp_idx) < 16:
            continue
        pairs = _link_boundary(
            idx, xy, max_link=max_link, closed=True, max_turn_deg=105.0,
            opp_xy=xy[opp_idx], spacing_est=s0,
        )
        if not pairs:
            continue
        g2l = {g: l for l, g in enumerate(idx)}
        g_mat = coo_matrix(
            (np.ones(len(pairs)), ([g2l[a] for a, _ in pairs], [g2l[b] for _, b in pairs])),
            shape=(len(idx), len(idx)),
        )
        nc, clab = connected_components(g_mat, directed=False)
        csizes = np.bincount(clab, minlength=nc)
        if csizes.max() < 16:
            continue
        main_own = idx[csizes[clab] >= 8]
        if len(main_own) < 8:
            continue
        own_tree = cKDTree(xy[main_own])
        opp_tree = cKDTree(xy[opp_idx])
        for c_id in np.flatnonzero((csizes >= 1) & (csizes <= 4)):
            members = idx[clab == c_id]
            d_own = own_tree.query(xy[members])[0]
            d_opp = opp_tree.query(xy[members])[0]
            # Every cone in the tiny island is close to the opposite boundary and
            # clearly separated from its own main boundary -> mislabelled island.
            if (
                np.all(d_opp <= 1.25 * s0)
                and float(np.median(d_own)) > 1.2 * s0
                and float(np.median(d_opp)) < 0.65 * float(np.median(d_own))
            ):
                for m in members:
                    island_flips.append((int(m), opp))

    for i, opp in island_flips:
        pred[i] = opp
    return pred


def _prune_topology_ghosts(xy: np.ndarray, pred: np.ndarray, keep: np.ndarray, s0: float):
    """Prune off-line side-ghosts and far isolated strays using opposite-aware chains."""
    n = len(xy)
    max_link = max(8.0, 2.5 * s0)
    for color in (BLUE, YELLOW):
        idx = np.flatnonzero(keep & (pred == color))
        if len(idx) < 8:
            continue
        opp_xy = xy[keep & (pred == (1 - color))]
        pairs = _link_boundary(
            idx, xy, max_link=max_link, closed=True, max_turn_deg=105.0,
            opp_xy=opp_xy, spacing_est=s0,
        )
        if not pairs:
            continue
        g2l = {g: l for l, g in enumerate(idx)}
        adj = [[] for _ in range(len(idx))]
        for a, b in pairs:
            la, lb = g2l[a], g2l[b]
            adj[la].append(lb)
            adj[lb].append(la)
        pts_idx = xy[idx]
        sub_tree = cKDTree(pts_idx)
        cos_smooth = -np.cos(np.radians(55.0))
        for lb in range(len(idx)):
            if not keep[idx[lb]] or len(adj[lb]) != 2:
                continue
            la, lc = adj[lb]
            va, vc = pts_idx[la] - pts_idx[lb], pts_idx[lc] - pts_idx[lb]
            da, dc = float(np.linalg.norm(va)), float(np.linalg.norm(vc))
            if da > 1.5 * s0 or dc > 1.5 * s0:
                continue
            if float(va @ vc) / max(da * dc, 1e-12) > cos_smooth:
                continue
            for lg in sub_tree.query_ball_point(pts_idx[lb], 0.62 * s0):
                if lg in (lb, la, lc) or not keep[idx[lg]]:
                    continue
                if len(adj[lg]) <= 1:
                    keep[idx[lg]] = False

    b_pts = xy[keep & (pred == BLUE)]
    y_pts = xy[keep & (pred == YELLOW)]
    if len(b_pts) < 3 or len(y_pts) < 3:
        return keep
    db = cKDTree(y_pts).query(xy)[0]
    dy = cKDTree(b_pts).query(xy)[0]
    d_opp = np.where(pred == BLUE, db, dy)
    w_med = float(np.median(d_opp[keep]))

    for color in (BLUE, YELLOW):
        idx = np.flatnonzero(keep & (pred == color))
        if len(idx) < 4:
            continue
        opp_xy = xy[keep & (pred == (1 - color))]
        pairs = _link_boundary(
            idx, xy, max_link=max_link, closed=True, max_turn_deg=105.0,
            opp_xy=opp_xy, spacing_est=s0,
        )
        deg = np.zeros(n, dtype=int)
        for a, b in pairs:
            deg[a] += 1
            deg[b] += 1
        same_tree = cKDTree(xy[idx])
        same_nn = same_tree.query(xy[idx], k=min(2, len(idx)))[0]
        d_same = np.full(n, np.inf)
        d_same[idx] = same_nn[:, 1] if same_nn.ndim == 2 and same_nn.shape[1] > 1 else np.inf

        far_stub = keep & (pred == color) & (deg <= 1) & (d_opp > max(7.2, 1.70 * w_med))
        isolated_far = keep & (pred == color) & (deg == 0) & (
            (d_opp > 1.25 * w_med) | (d_same > 1.25 * d_opp)
        )
        keep[far_stub | isolated_far] = False
        if len(idx) >= 12 and pairs:
            g2l = {g: l for l, g in enumerate(idx)}
            g_mat = coo_matrix(
                (np.ones(len(pairs)), ([g2l[a] for a, _ in pairs], [g2l[b] for _, b in pairs])),
                shape=(len(idx), len(idx)),
            )
            nc, clab = connected_components(g_mat, directed=False)
            csizes = np.bincount(clab, minlength=nc)
            if csizes.max() >= 12:
                for c_idx in np.flatnonzero(csizes <= 5):
                    members = idx[clab == c_idx]
                    if np.all(d_opp[members] > 1.30 * w_med):
                        keep[members] = False
    return keep


def _fallback_vote(
    xy,
    colors,
    k,
    radius,
    radius_scale,
    min_neighbors,
    min_confidence,
    swap_k,
    swap_min_neighbors,
    swap_confidence,
    max_passes,
    fix_swaps,
):
    """Original local voting path for very small / synthetic maps."""
    gate = xy[np.isin(colors, _ORANGE)].copy()
    labels = np.where(np.isin(colors, (BLUE, YELLOW)), colors, -1)
    lab0 = np.flatnonzero(labels >= 0)
    if radius is None:
        nn_dist = cKDTree(xy[lab0]).query(xy[lab0], k=min(2, len(lab0)))[0]
        step = nn_dist[:, 1] if nn_dist.ndim == 2 and nn_dist.shape[1] > 1 else nn_dist.ravel()
        radius = float(radius_scale * np.median(step)) if len(step) else 4.0

    n_flipped = 0
    if fix_swaps and len(lab0) > 1:
        tree = cKDTree(xy[lab0])
        wb, wy, nn = _vote(tree, labels[lab0], xy[lab0], swap_k, radius, exclude_self=True)
        total = wb + wy
        other = np.where(labels[lab0] == BLUE, wy, wb)
        frac_other = np.divide(other, total, out=np.zeros_like(total), where=total > 0)
        flip = (nn >= swap_min_neighbors) & (frac_other >= swap_confidence)
        labels[lab0[flip]] = 1 - labels[lab0[flip]]
        n_flipped = int(flip.sum())

    n_relabeled = 0
    for _ in range(max_passes):
        todo = np.flatnonzero(labels < 0)
        if todo.size == 0:
            break
        lab_idx = np.flatnonzero(labels >= 0)
        tree = cKDTree(xy[lab_idx])
        wb, wy, nn = _vote(tree, labels[lab_idx], xy[todo], k, radius, exclude_self=False)
        total = wb + wy
        conf = np.divide(np.maximum(wb, wy), total, out=np.zeros_like(total), where=total > 0)
        ok = (nn >= min_neighbors) & (conf >= min_confidence)
        if not ok.any():
            break
        labels[todo[ok]] = np.where(wb[ok] >= wy[ok], BLUE, YELLOW)
        n_relabeled += int(ok.sum())

    keep = labels >= 0
    return ColorResolution(
        cones=np.column_stack([xy[keep], labels[keep]]),
        gate=gate,
        n_flipped=n_flipped,
        n_relabeled=n_relabeled,
        n_dropped=int((~keep).sum()),
        radius=radius,
    )


def resolve_cone_colors(
    cones: np.ndarray,
    k: int = 2,
    radius: float | None = None,
    radius_scale: float = 1.25,
    min_neighbors: int = 1,
    min_confidence: float = 0.6,
    swap_k: int = 2,
    swap_min_neighbors: int = 2,
    swap_confidence: float = 0.99,
    max_passes: int = 6,
    fix_swaps: bool = True,
    prune_ghosts: bool = True,
    prune_topology: bool = True,
    use_color: bool = True,
) -> ColorResolution:
    """Resolve unknown / orange / swapped cone colours and prune off-track ghosts.

    Parameters
    ----------
    cones : (N, 3) array of x, y, color (output of clean_cones).
    k, radius, radius_scale, min_neighbors, min_confidence, swap_k,
    swap_min_neighbors, swap_confidence : retained for small-map fallback and
        API compatibility.
    max_passes : minimum number of iterative two-rail propagation passes.
    fix_swaps : set False to keep existing blue/yellow labels unchanged.
    prune_ghosts : set False to disable corridor / outside / side-ghost removal.
    use_color : set False for colour-blind geometric ghost pruning (ignores input
        blue/yellow cone labels so downstream steps rely purely on geometry).
    """
    cones = np.asarray(cones, dtype=np.float64)
    if cones.ndim != 2 or cones.shape[1] != 3:
        raise ValueError(f"cones must have shape (N, 3), got {cones.shape}")
    if not np.isfinite(cones).all():
        raise ValueError("cones contains NaN or inf values")

    xy = cones[:, :2]
    colors = cones[:, 2].astype(int)
    gate = xy[np.isin(colors, _ORANGE)].copy()

    labels = np.where(np.isin(colors, (BLUE, YELLOW)), colors, -1)
    if use_color and (not (labels == BLUE).any() or not (labels == YELLOW).any()):
        raise ValueError("Need at least one blue and one yellow cone to resolve colours")

    if use_color and len(xy) < 12:
        return _fallback_vote(
            xy, colors, k, radius, radius_scale, min_neighbors, min_confidence,
            swap_k, swap_min_neighbors, swap_confidence, max_passes, fix_swaps,
        )

    s0 = _estimate_spacing(xy)
    eff_radius = float(radius) if radius is not None else float(np.clip(1.25 * s0, 3.0, 5.5))

    if not use_color:
        # Pure-geometry Left/Right boundary curve separation (ignores input blue/yellow labels).
        # Seeds from the start gate (if 2+ gate cones sit across corridor width) or the strongest
        # local 2-rail corridor pair, then propagates Left (+1) vs Right (-1) along smooth
        # boundary chains and opposite-rail repulsion, bridging across missing-cone gaps.
        n = len(xy)
        patch_data, corridor_ghost, outside_ghost = _fit_corridor_patches(xy, s0, orig_bias=None)
        chain_links = _build_short_geom_chains(xy, s0)
        geom_valid = ~(corridor_ghost | outside_ghost) if prune_ghosts else np.ones(n, dtype=bool)

        is_sharp_apex = np.zeros(n, dtype=bool)
        for i in range(n):
            if len(chain_links[i]) == 2:
                j1, j2 = chain_links[i]
                v1, v2 = xy[j1] - xy[i], xy[j2] - xy[i]
                if float(v1 @ v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-9) > -np.cos(np.radians(40.0)):
                    is_sharp_apex[i] = True

        bias = np.zeros(n, dtype=np.float64)
        seed_mask = np.zeros(n, dtype=bool)

        seeded = False
        if len(gate) >= 2:
            g_idx = np.flatnonzero(np.isin(colors, _ORANGE))
            for a_k in range(len(g_idx)):
                for b_k in range(a_k + 1, len(g_idx)):
                    dg = float(np.linalg.norm(xy[g_idx[a_k]] - xy[g_idx[b_k]]))
                    if 2.0 <= dg <= 8.0:
                        bias[g_idx[a_k]] = 1.0
                        bias[g_idx[b_k]] = -1.0
                        seed_mask[g_idx[a_k]] = True
                        seed_mask[g_idx[b_k]] = True
                        seeded = True
                        break
                if seeded:
                    break
        if not seeded:
            best_i, best_sc = -1, -1.0
            for i in range(n):
                if not geom_valid[i] or patch_data[i] is None or len(chain_links[i]) < 2:
                    continue
                _, w1, w2 = patch_data[i]
                sc = min(float(w1.sum()), float(w2.sum()))
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            if best_i >= 0:
                nbrs_o, _, w2 = patch_data[best_i]
                j_opp = int(nbrs_o[int(np.argmax(w2))])
                bias[best_i] = 1.0
                bias[j_opp] = -1.0
                seed_mask[best_i] = True
                seed_mask[j_opp] = True

        # Build reverse adjacency so expanding a cone updates all unlabelled cones
        # that reference it via chain_links or patch_data.
        rev_adj: list[set[int]] = [set() for _ in range(n)]
        for i in range(n):
            if not geom_valid[i]:
                continue
            for j in chain_links[i]:
                if geom_valid[j]:
                    rev_adj[j].add(i)
            if patch_data[i] is not None:
                nbrs_o, _, _ = patch_data[i]
                for j in nbrs_o:
                    if geom_valid[int(j)]:
                        rev_adj[int(j)].add(i)

        def _cone_score(i: int) -> tuple[float, float]:
            """Return (signed_score, confidence) for cone i from currently labelled cones."""
            ch_nbrs = [j for j in chain_links[i] if geom_valid[j] and abs(bias[j]) > 0.5]
            ev_ch = sum(float(bias[j]) for j in ch_nbrs)
            tot_ch = float(len(ch_nbrs))

            ev1 = ev2 = tot1 = tot2 = 0.0
            if patch_data[i] is not None:
                nbrs_o, w1, w2 = patch_data[i]
                mask = geom_valid[nbrs_o] & (np.abs(bias[nbrs_o]) > 0.5)
                if mask.any():
                    b_o = bias[nbrs_o[mask]]
                    ev1 = float((w1[mask] * b_o).sum())
                    ev2 = float((w2[mask] * b_o).sum())
                    tot1 = float(w1[mask].sum())
                    tot2 = float(w2[mask].sum())

            if is_sharp_apex[i] and tot_ch > _EPS:
                return ev_ch, abs(ev_ch) * 2.5

            ev_same = ev1 + 2.2 * ev_ch
            tot_same = tot1 + 2.2 * tot_ch
            score = ev_same - ev2
            tot = tot_same + tot2
            if tot <= _EPS:
                return 0.0, 0.0
            # Agreement bonus when both same-rail and opposite-rail support the same sign.
            conf = abs(score) * (abs(score) / tot)
            if tot_same > _EPS and tot2 > _EPS and (ev_same * (-ev2)) > 0.0:
                conf *= 1.35
            return score, conf

        import heapq

        def _expand_frontier():
            heap: list[tuple[float, int]] = []
            for i in range(n):
                if geom_valid[i] and abs(bias[i]) < 0.5:
                    sc, cf = _cone_score(i)
                    if cf > 1e-4:
                        heapq.heappush(heap, (-cf, i))
            while heap:
                neg_cf, i = heapq.heappop(heap)
                if abs(bias[i]) >= 0.5:
                    continue
                sc, cf = _cone_score(i)
                if cf <= 1e-4:
                    continue
                # Skip stale heap entry if confidence dropped significantly.
                if cf + 1e-6 < -neg_cf:
                    heapq.heappush(heap, (-cf, i))
                    continue
                bias[i] = 1.0 if sc >= 0.0 else -1.0
                for nb in rev_adj[i]:
                    if geom_valid[nb] and abs(bias[nb]) < 0.5:
                        _, ncf = _cone_score(nb)
                        if ncf > 1e-4:
                            heapq.heappush(heap, (-ncf, nb))

        # Expand highest-confidence boundary cones first, then bridge any genuine
        # missing-cone gaps using tangent-aligned wall continuation.
        for _ in range(20):
            _expand_frontier()
            unvis = np.flatnonzero(geom_valid & (np.abs(bias) < 0.5))
            vis = np.flatnonzero(geom_valid & (np.abs(bias) >= 0.5))
            if len(unvis) == 0 or len(vis) == 0:
                break
            dists, locs = cKDTree(xy[vis]).query(xy[unvis], k=min(4, len(vis)))
            if dists.ndim == 1:
                dists = dists[:, None]
                locs = locs[:, None]
            best_pair = None
            best_cost = np.inf
            for idx_u, v in enumerate(unvis):
                for col in range(dists.shape[1]):
                    d_uv = float(dists[idx_u, col])
                    if d_uv > 18.0:
                        continue
                    u = int(vis[locs[idx_u, col]])
                    vec = (xy[v] - xy[u]) / max(d_uv, _EPS)
                    # Check if v continues u's boundary tangent (same wall) or sits
                    # perpendicular across the track width (opposite wall).
                    same_sign = True
                    align_bonus = 1.0
                    if chain_links[u]:
                        t_vecs = [
                            (xy[u] - xy[nb]) / max(float(np.linalg.norm(xy[u] - xy[nb])), _EPS)
                            for nb in chain_links[u]
                            if geom_valid[nb] and bias[nb] * bias[u] > 0
                        ]
                        if t_vecs:
                            best_cos = max(float(tv @ vec) for tv in t_vecs)
                            if best_cos >= 0.35:
                                align_bonus = 0.65
                            elif abs(best_cos) < 0.30 and 2.2 <= d_uv <= 6.8:
                                # Directly across the track from u -> opposite side!
                                same_sign = False
                                align_bonus = 0.85
                    cost = d_uv * align_bonus
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (u, int(v), same_sign)
            if best_pair is None:
                break
            u, v, same_sign = best_pair
            bias[v] = float(np.sign(bias[u])) * (1.0 if same_sign else -1.0)
            seed_mask[v] = True

        # Light relaxation polish (10 passes) to clean up any borderline cones.
        for _ in range(10):
            new_bias = bias.copy()
            for i in range(n):
                if not geom_valid[i] or seed_mask[i]:
                    continue
                sc, cf = _cone_score(i)
                if cf > 1e-4:
                    new_bias[i] = 1.0 if sc >= 0.0 else -1.0
            if np.array_equal(new_bias, bias):
                break
            bias[:] = new_bias

        if prune_ghosts:
            for i in np.flatnonzero(corridor_ghost):
                if patch_data[i] is None:
                    continue
                nbrs_o, w1, w2 = patch_data[i]
                if float((w1 * bias[nbrs_o]).sum()) * float((w2 * bias[nbrs_o]).sum()) >= 0.0:
                    corridor_ghost[i] = False
            geom_valid = ~(corridor_ghost | outside_ghost)

        pred = np.where(bias >= 0.0, BLUE, YELLOW)
        keep = geom_valid & (np.abs(bias) > 1e-3)
        if fix_swaps:
            pred = _repair_singular_swaps(xy, pred, keep, s0)
        if prune_ghosts and prune_topology:
            keep = _prune_topology_ghosts(xy, pred, keep, s0)
        return ColorResolution(
            cones=np.column_stack([xy[keep], pred[keep]]),
            gate=gate,
            n_flipped=int(np.count_nonzero(keep & (labels >= 0) & (pred != labels))),
            n_relabeled=int(np.count_nonzero(keep & (labels < 0))),
            n_dropped=int(np.count_nonzero(~keep)),
            radius=eff_radius,
        )

    nb = int(np.count_nonzero(labels == BLUE))
    ny = int(np.count_nonzero(labels == YELLOW))
    nu = int(np.count_nonzero(labels < 0))
    imbalance = abs(nb - ny) / max(nb + ny, 1)
    unk_frac = nu / max(len(xy), 1)
    heavy_color_noise = (imbalance >= 0.18) or (unk_frac >= 0.15)

    # Prior-balanced zero-mean initial bias handles heavily asymmetric colour corruption
    # (e.g. 68% of blue cones swapped to yellow in combined-noise maps) while reducing to
    # (+1.0, -1.0) on normal ~50/50 maps.
    w_b = float(np.clip(2.0 * ny / max(nb + ny, 1), 0.20, 1.80))
    w_y = float(np.clip(-2.0 * nb / max(nb + ny, 1), -1.80, -0.20))
    bias = np.where(labels == BLUE, w_b, np.where(labels == YELLOW, w_y, 0.0))
    orig_bias = bias.copy()
    patch_b = orig_bias if imbalance < 0.30 else None
    patch_data, corridor_ghost, outside_ghost = _fit_corridor_patches(xy, s0, orig_bias=patch_b)
    chain_links = _build_short_geom_chains(xy, s0)

    # Detect sharp boundary corners (e.g. V-apexes >= 40 deg turn) where a gentle quadratic
    # 2-rail fit cannot bend sharply enough; geometric chain neighbours stay reliable there.
    is_sharp_apex = np.zeros(len(xy), dtype=bool)
    for i in range(len(xy)):
        if len(chain_links[i]) == 2:
            j1, j2 = chain_links[i]
            v1, v2 = xy[j1] - xy[i], xy[j2] - xy[i]
            cos_ang = float(v1 @ v2) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-9)
            if cos_ang > -np.cos(np.radians(40.0)):
                is_sharp_apex[i] = True

    geom_valid = ~(corridor_ghost | outside_ghost) if prune_ghosts else np.ones(len(xy), dtype=bool)
    has_vote = np.zeros(len(xy), dtype=bool)

    target_iters = 30 if imbalance >= 0.30 else (12 if heavy_color_noise else max(int(max_passes), 1))
    n_iters = max(int(max_passes), target_iters) if fix_swaps else max(int(max_passes), 1)
    ch_wt = 1.2 if heavy_color_noise else 0.0

    for it in range(n_iters):
        if fix_swaps and imbalance >= 0.30 and 0 < it < n_iters - 2:
            bias = bias - 0.5 * float(np.mean(bias[geom_valid]))
        new_bias = bias.copy()
        for i in range(len(xy)):
            if not fix_swaps and labels[i] >= 0:
                has_vote[i] = True
                continue
            ch_nbrs = [j for j in chain_links[i] if geom_valid[j] or it == 0]
            ev_ch = sum(float(bias[j]) for j in ch_nbrs)
            tot_ch = sum(abs(float(bias[j])) for j in ch_nbrs)

            ev1 = ev2 = tot1 = tot2 = 0.0
            if patch_data[i] is not None:
                nbrs_o, w1, w2 = patch_data[i]
                mask = geom_valid[nbrs_o] if it > 0 else np.ones(len(nbrs_o), dtype=bool)
                b_o = bias[nbrs_o] * mask
                ev1 = float((w1 * b_o).sum())
                ev2 = float((w2 * b_o).sum())
                tot1 = float((w1[mask] * np.abs(bias[nbrs_o[mask]])).sum())
                tot2 = float((w2[mask] * np.abs(bias[nbrs_o[mask]])).sum())

            if is_sharp_apex[i] and tot_ch > _EPS:
                ratio = ev_ch / tot_ch
                has_vote[i] = True
            else:
                ev_same = ev1 + ch_wt * ev_ch
                tot_same = tot1 + ch_wt * tot_ch
                same_color_arms = (
                    imbalance < 0.25
                    and tot_same > _EPS
                    and tot2 > _EPS
                    and (ev_same * ev2) > 0.45 * tot_same * tot2
                )
                if same_color_arms and tot_same >= 0.25 * tot2:
                    ratio = ev_same / tot_same
                    has_vote[i] = True
                elif heavy_color_noise and tot_same > _EPS and tot2 > _EPS:
                    ratio = 0.5 * (ev_same / tot_same - ev2 / tot2)
                    has_vote[i] = True
                elif tot_same + tot2 > _EPS:
                    ratio = (ev_same - ev2) / (tot_same + tot2)
                    has_vote[i] = True
                else:
                    continue

            anchor = (0.04 if it >= 4 else 0.12) if imbalance >= 0.30 else 0.28
            new_bias[i] = np.tanh(2.5 * np.clip(ratio, -1.0, 1.0) + anchor * orig_bias[i])
        bias = new_bias

    # Only keep corridor_ghost flags where the two rails actually resolved to opposite colours.
    if prune_ghosts:
        for i in np.flatnonzero(corridor_ghost):
            if patch_data[i] is None:
                continue
            nbrs_o, w1, w2 = patch_data[i]
            b_o = bias[nbrs_o]
            if float((w1 * b_o).sum()) * float((w2 * b_o).sum()) >= 0.0:
                corridor_ghost[i] = False
        geom_valid = ~(corridor_ghost | outside_ghost)

    # Fallback local vote for any unresolved cones whose 2-rail patch had no labelled support.
    unresolved = (~has_vote) & (labels < 0)
    if unresolved.any():
        confident = np.flatnonzero(has_vote | (labels >= 0))
        if len(confident) > 0:
            c_lab = np.where(bias[confident] >= 0, BLUE, YELLOW)
            wb, wy, nn = _vote(cKDTree(xy[confident]), c_lab, xy[unresolved], k, eff_radius, False)
            tot = wb + wy
            conf = np.divide(np.maximum(wb, wy), tot, out=np.zeros_like(tot), where=tot > 0)
            ok = (nn >= min_neighbors) & (conf >= min_confidence)
            u_idx = np.flatnonzero(unresolved)[ok]
            bias[u_idx] = np.where(wb[ok] >= wy[ok], 1.0, -1.0)
            has_vote[u_idx] = True

    pred = np.where(bias >= 0.0, BLUE, YELLOW)
    if not fix_swaps:
        pred[labels >= 0] = labels[labels >= 0]

    keep = geom_valid & (has_vote | (labels >= 0))
    if fix_swaps:
        pred = _repair_singular_swaps(xy, pred, keep, s0)
    if prune_ghosts and prune_topology:
        keep = _prune_topology_ghosts(xy, pred, keep, s0)

    out = np.column_stack([xy[keep], pred[keep]])
    orig_labelled = labels >= 0
    n_flipped = int(np.count_nonzero(keep & orig_labelled & (pred != labels)))
    n_relabeled = int(np.count_nonzero(keep & ~orig_labelled))
    n_dropped = int(np.count_nonzero(~keep))

    return ColorResolution(
        cones=out,
        gate=gate,
        n_flipped=n_flipped,
        n_relabeled=n_relabeled,
        n_dropped=n_dropped,
        radius=eff_radius,
    )
