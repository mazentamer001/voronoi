"""Step 4 of the Voronoi global planner: build the Voronoi diagram of the cones."""

from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi
from scipy.spatial import QhullError

# Colour encoding (import these from your own module instead if they live there).
from load_cone_map import BLUE, YELLOW

# A closed track needs a real corridor on both sides; fewer than this cannot form a loop.
MIN_CONES_PER_SIDE = 3

# Relative tolerance for the collinearity check (ratio of singular values).
_COLLINEAR_RTOL = 1e-9


def compute_voronoi(cones_dense: np.ndarray) -> Voronoi:
    """Build the Voronoi diagram of the densified cone map.

    Parameters
    ----------
    cones_dense : (N, 3) array
        Columns are x, y, colour (see colour constants above).

    Returns
    -------
    scipy.spatial.Voronoi
        ``vor.vertices``       (V, 2) Voronoi vertices (where edges meet)
        ``vor.ridge_points``   (R, 2) indices into ``cones_dense`` of the two
                               cones each ridge separates
        ``vor.ridge_vertices`` list of R index pairs into ``vor.vertices``;
                               -1 marks a vertex at infinity

    ``ridge_points`` indexes ``cones_dense`` directly, so the next step can
    look up colours with ``cones_dense[vor.ridge_points, 2]`` without any
    re-ordering. The raw SciPy object is returned (no copying).

    Raises
    ------
    ValueError
        If the input is malformed or cannot describe a closed track:
        wrong shape, NaN/inf, exact duplicate points, fewer than 4 points,
        collinear points, or too few blue/yellow cones.
    """
    cones = np.asarray(cones_dense)

    if cones.ndim != 2 or cones.shape[1] != 3:
        raise ValueError(f"cones_dense must have shape (N, 3), got {cones.shape}")
    if not np.isfinite(cones).all():
        raise ValueError("cones_dense contains NaN or inf values")
    if cones.shape[0] < 4:
        raise ValueError(f"Need at least 4 cones for a Voronoi diagram, got {cones.shape[0]}")

    colors = cones[:, 2]
    n_blue = int(np.count_nonzero(colors == BLUE))
    n_yellow = int(np.count_nonzero(colors == YELLOW))
    if n_blue < MIN_CONES_PER_SIDE or n_yellow < MIN_CONES_PER_SIDE:
        raise ValueError(
            f"Need at least {MIN_CONES_PER_SIDE} blue and {MIN_CONES_PER_SIDE} yellow "
            f"cones to build a closed track, got {n_blue} blue / {n_yellow} yellow"
        )

    # Qhull wants contiguous float64; only x, y go in, colour stays in cones_dense.
    xy = np.ascontiguousarray(cones[:, :2], dtype=np.float64)

    # Exact duplicates are silently dropped by Qhull, which would break the
    # ridge_points -> cones_dense indexing guarantee, so reject them up front.
    if np.unique(xy, axis=0).shape[0] != xy.shape[0]:
        raise ValueError("cones_dense contains duplicate points; run clean_cones first")

    # Collinear points make Qhull fail with a cryptic error; catch them early.
    sv = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
    if sv[0] == 0.0 or sv[1] <= _COLLINEAR_RTOL * sv[0]:
        raise ValueError("All cones are collinear; cannot build a Voronoi diagram")

    try:
        vor = Voronoi(xy)
    except QhullError as exc:
        raise ValueError(f"Qhull failed to build the Voronoi diagram: {exc}") from exc

    # Voronoi.ridge_points must index every input cone; guaranteed because
    # duplicates were rejected above.
    return vor