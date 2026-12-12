"""clean_cones: step 2. Remove ghost cones from the raw SLAM map.

Runs BEFORE resolve_cone_colors, so it must keep unknown / orange cones: they are
resolved (or dropped) in the next step, and the orange ones mark the gate.

Ghost cones handled here, each with its own rule:

  1. bad rows          NaN / inf rows are dropped.
  2. duplicates        the same physical cone reported more than once. Merged with
                       COMPLETE linkage, so a merged group is never wider than the
                       tolerance and merging cannot chain along a boundary (the bug
                       with connected components at larger tolerances).
                       The tolerance depends on the colour pair:
                         same colour / unknown / orange   -> ``dist_tol``
                         blue vs yellow                   -> ``cross_tol`` (small)
                       Two opposite-colour cones closer than ``cross_tol`` cannot both
                       be real, so they merge into one UNKNOWN cone.
  3. isolated strays   no neighbour of any colour within ``outlier_radius``.
  4. small clusters    groups of fewer than ``min_cluster`` cones that are not linked
                       to the rest of the map within ``link_radius`` (false detections
                       beside the track). Groups containing an orange cone are kept,
                       because a gate is naturally small.

``clean_cones`` returns just the array (drop-in for the old function).
``clean_cones_report`` also returns what was removed and why, for plotting.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from load_cone_map import BLUE, YELLOW, UNKNOWN, ORANGE_BIG, ORANGE_SMALL

DIST_TOL = 0.65         # same-colour / unknown / orange cones closer than this are one cone (m)
                        # pass None to derive it from the map (0.25 x median spacing, 0.3-0.8 m)
CROSS_TOL = 0.4         # blue vs yellow closer than this cannot both be real -> UNKNOWN (m)
OUTLIER_RADIUS = 6.0   # a cone with no neighbour of any colour within this is noise (m)
LINK_RADIUS = 7.0       # cones closer than this belong to the same cluster (m)
MIN_CLUSTER = 4         # clusters smaller than this (without orange) are false detections
MAX_STRAY_FRAC = 0.3    # raise if stray removal would delete more than this share of the map

_ORANGE = (ORANGE_BIG, ORANGE_SMALL)


class CleanReport(NamedTuple):
    cones: np.ndarray            # (M, 3) x, y, color; order of first appearance
    merged_xy: np.ndarray        # (K, 2) original positions of cones that were merged
    isolated_xy: np.ndarray      # (I, 2) removed: no neighbour within outlier_radius
    small_cluster_xy: np.ndarray  # (S, 2) removed: member of a too-small cluster
    n_input: int                 # rows after dropping NaN / inf
    n_merged_away: int           # cones absorbed into another cone
    dist_tol: float              # same-colour tolerance actually used
    cross_tol: float             # blue/yellow tolerance actually used


def _empty_xy():
    return np.empty((0, 2), dtype=np.float64)


def _auto_dist_tol(xy):
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    return float(np.clip(0.25 * np.median(nn), 0.3, 0.8))


def _merge_duplicates(xy, col, dist_tol, cross_tol):
    """Complete-linkage grouping with a colour-dependent tolerance.

    Every pair distance is divided by the tolerance that applies to that pair, then
    complete linkage is cut at 1.0: a group exists only if ALL its pairs are within
    their own tolerance.
    """
    n = len(xy)
    is_by = np.isin(col, (BLUE, YELLOW))
    cross = is_by[:, None] & is_by[None, :] & (col[:, None] != col[None, :])
    tol = np.where(cross, max(cross_tol, 1e-9), dist_tol)
    ratio = squareform(pdist(xy)) / tol
    np.fill_diagonal(ratio, 0.0)
    comp = fcluster(linkage(squareform(ratio, checks=False), method="complete"),
                    t=1.0, criterion="distance") - 1
    return int(comp.max()) + 1, comp


def clean_cones_report(
    cones,
    dist_tol: float | None = DIST_TOL,
    outlier_radius: float = OUTLIER_RADIUS,
    cross_tol: float = CROSS_TOL,
    link_radius: float = LINK_RADIUS,
    min_cluster: int = MIN_CLUSTER,
    max_stray_frac: float | None = MAX_STRAY_FRAC,
) -> CleanReport:
    """Remove ghost cones and report what was removed. See module docstring.

    Args:
        cones: [N, 3] array of x, y, color (output of load_cone_map).
        dist_tol: merge distance for same-colour / unknown / orange cones (m).
            None -> 0.25 x the median nearest-neighbour distance, clipped to 0.3-0.8 m.
            0 disables merging.
        outlier_radius: isolation distance in metres.
        cross_tol: merge distance for a blue/yellow pair (m); kept <= dist_tol.
        link_radius: cones closer than this are in the same cluster (m).
        min_cluster: clusters with fewer cones are removed (unless they hold an orange).
            0 or 1 disables the rule.
        max_stray_frac: raise ValueError if isolated + small-cluster removal would
            delete more than this share of the map (a sign of a bad parameter).
            None disables the check.
    """
    cones = np.asarray(cones, dtype=np.float64)
    if cones.size == 0:
        return CleanReport(np.empty((0, 3)), _empty_xy(), _empty_xy(), _empty_xy(),
                           0, 0, float(dist_tol or 0.0), float(cross_tol))
    if cones.ndim != 2 or cones.shape[1] != 3:
        raise ValueError(f"cones must have shape [N, 3], got {cones.shape}")
    if (dist_tol is not None and dist_tol < 0) or cross_tol < 0 or outlier_radius <= 0 \
            or link_radius <= 0:
        raise ValueError("tolerances must be >= 0 and radii must be > 0")

    cones = cones[np.isfinite(cones).all(axis=1)]
    n = len(cones)
    if n < 2:
        return CleanReport(cones.copy(), _empty_xy(), _empty_xy(), _empty_xy(),
                           n, 0, float(dist_tol or 0.0), float(cross_tol))

    xy = cones[:, :2]
    col = cones[:, 2].astype(int)

    if dist_tol is None:
        dist_tol = _auto_dist_tol(xy)
    cross_tol = min(cross_tol, dist_tol)

    # ---- 1. merge duplicates (colour-aware complete linkage)
    if dist_tol > 0:
        n_comp, comp = _merge_duplicates(xy, col, dist_tol, cross_tol)
    else:
        n_comp, comp = n, np.arange(n)

    count = np.bincount(comp, minlength=n_comp).astype(float)
    mx = np.bincount(comp, weights=xy[:, 0], minlength=n_comp) / count
    my = np.bincount(comp, weights=xy[:, 1], minlength=n_comp) / count

    def has(c):
        return np.bincount(comp, weights=(col == c).astype(float), minlength=n_comp) > 0

    blue, yellow = has(BLUE), has(YELLOW)
    merged_color = np.full(n_comp, UNKNOWN)
    merged_color[blue & ~yellow] = BLUE
    merged_color[yellow & ~blue] = YELLOW
    merged_color[has(ORANGE_SMALL)] = ORANGE_SMALL
    merged_color[has(ORANGE_BIG)] = ORANGE_BIG

    first = np.full(n_comp, n)
    np.minimum.at(first, comp, np.arange(n))
    order = np.argsort(first)
    merged = np.column_stack([mx, my, merged_color])[order]

    n_merged_away = n - n_comp
    merged_xy = xy[count[comp] > 1].copy()
    if n_merged_away > 0.5 * n:
        warnings.warn(f"clean_cones: merging removed {n_merged_away} of {n} cones "
                      f"(dist_tol={dist_tol:.2f}, cross_tol={cross_tol:.2f}); "
                      "check the tolerances.", stacklevel=2)

    # ---- 2. isolated strays
    isolated_xy = _empty_xy()
    if len(merged) > 1:
        nn = cKDTree(merged[:, :2]).query(merged[:, :2], k=2)[0][:, 1]
        iso = nn > outlier_radius
        isolated_xy = merged[iso, :2].copy()
        merged = merged[~iso]

    # ---- 3. small clusters (false detections beside the track)
    small_xy = _empty_xy()
    if min_cluster > 1 and len(merged) > 1:
        pairs = cKDTree(merged[:, :2]).query_pairs(link_radius, output_type="ndarray")
        m = len(merged)
        if len(pairs):
            g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(m, m))
            k, lab = connected_components(g, directed=False)
        else:
            k, lab = m, np.arange(m)
        size = np.bincount(lab, minlength=k)
        orange_in = np.bincount(
            lab, weights=np.isin(merged[:, 2], _ORANGE).astype(float), minlength=k) > 0
        small = (size[lab] < min_cluster) & ~orange_in[lab]
        small_xy = merged[small, :2].copy()
        merged = merged[~small]

    n_stray = len(isolated_xy) + len(small_xy)
    n_before = n_comp
    if max_stray_frac is not None and n_stray > max_stray_frac * n_before:
        raise ValueError(
            f"clean_cones would remove {n_stray} of {n_before} cones as strays "
            f"({len(isolated_xy)} isolated, {len(small_xy)} in small clusters); "
            f"check outlier_radius={outlier_radius}, link_radius={link_radius}, "
            f"min_cluster={min_cluster}")

    return CleanReport(merged, merged_xy, isolated_xy, small_xy,
                       n, n_merged_away, float(dist_tol), float(cross_tol))


def clean_cones(cones, dist_tol: float | None = DIST_TOL,
                outlier_radius: float = OUTLIER_RADIUS, **kwargs):
    """Drop-in replacement: returns cones_clean, an [M, 3] array (M <= N).

    Extra keyword arguments (cross_tol, link_radius, min_cluster, max_stray_frac)
    are passed to ``clean_cones_report``.
    """
    return clean_cones_report(cones, dist_tol=dist_tol,
                              outlier_radius=outlier_radius, **kwargs).cones