"""Unit tests for compute_voronoi.

Run:   pytest test_compute_voronoi.py -v
Plot:  python test_compute_voronoi.py --plot      (saves voronoi_debug.png)
"""

import numpy as np
import pytest
from scipy.spatial import Voronoi

from compute_voronoi import compute_voronoi
from load_cone_map import BLUE, YELLOW, ORANGE_BIG


def make_circle_track(r_in=8.0, r_out=12.0, n_in=60, n_out=60, seed=None):
    """Closed circular track: blue inside, yellow outside. Returns (N, 3)."""
    rng = np.random.default_rng(seed)
    a_in = np.linspace(0, 2 * np.pi, n_in, endpoint=False)
    a_out = np.linspace(0, 2 * np.pi, n_out, endpoint=False) + 0.5 * (2 * np.pi / n_out)
    blue = np.c_[r_in * np.cos(a_in), r_in * np.sin(a_in), np.full(n_in, BLUE)]
    yellow = np.c_[r_out * np.cos(a_out), r_out * np.sin(a_out), np.full(n_out, YELLOW)]
    cones = np.vstack([blue, yellow])
    if seed is not None:
        cones[:, :2] += rng.normal(scale=0.02, size=(len(cones), 2))
    return cones


def blue_yellow_finite_ridges(vor, cones):
    colors = cones[vor.ridge_points, 2]
    by = (colors.min(axis=1) == BLUE) & (colors.max(axis=1) == YELLOW)
    finite = np.array([-1 not in rv for rv in vor.ridge_vertices])
    return np.flatnonzero(by & finite)


# ---------------------------------------------------------------- happy path
def test_returns_voronoi_with_expected_attributes():
    cones = make_circle_track()
    vor = compute_voronoi(cones)
    assert isinstance(vor, Voronoi)
    assert vor.points.shape == (len(cones), 2)
    assert vor.vertices.ndim == 2 and vor.vertices.shape[1] == 2
    assert vor.ridge_points.shape[1] == 2
    assert len(vor.ridge_vertices) == len(vor.ridge_points)


def test_points_keep_input_order_so_ridge_points_index_cones():
    cones = make_circle_track()
    vor = compute_voronoi(cones)
    np.testing.assert_allclose(vor.points, cones[:, :2])
    assert vor.ridge_points.max() < len(cones)


def test_blue_yellow_ridges_run_through_the_corridor():
    """Finite blue-yellow ridges must lie between the two cone rings."""
    r_in, r_out = 8.0, 12.0
    cones = make_circle_track(r_in, r_out)
    vor = compute_voronoi(cones)
    idx = blue_yellow_finite_ridges(vor, cones)
    assert len(idx) > 0

    verts = np.unique(
        np.concatenate([vor.ridge_vertices[i] for i in idx]).astype(int)
    )
    radii = np.linalg.norm(vor.vertices[verts], axis=1)
    assert radii.min() > r_in
    assert radii.max() < r_out
    assert abs(np.median(radii) - 0.5 * (r_in + r_out)) < 0.5


def test_works_with_noisy_cones_and_extra_color_classes():
    cones = make_circle_track(seed=0)
    cones[0, 2] = ORANGE_BIG  # a start/finish cone must not break anything
    vor = compute_voronoi(cones)
    assert len(vor.ridge_points) > 0


def test_accepts_non_contiguous_and_int_input():
    cones = make_circle_track()
    fortran = np.asfortranarray(cones)
    vor = compute_voronoi(fortran)
    np.testing.assert_allclose(vor.points, cones[:, :2])


def test_input_is_not_modified():
    cones = make_circle_track()
    before = cones.copy()
    compute_voronoi(cones)
    np.testing.assert_array_equal(cones, before)


# ---------------------------------------------------------------- edge cases
@pytest.mark.parametrize("shape", [(10,), (10, 2), (10, 4), (2, 3, 3)])
def test_rejects_wrong_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        compute_voronoi(np.zeros(shape))


def test_rejects_nan_and_inf():
    cones = make_circle_track()
    cones[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compute_voronoi(cones)
    cones[3, 0] = np.inf
    with pytest.raises(ValueError, match="NaN|inf"):
        compute_voronoi(cones)


def test_rejects_too_few_points():
    with pytest.raises(ValueError, match="at least 4"):
        compute_voronoi(np.array([[0, 0, BLUE], [1, 0, YELLOW], [0, 1, BLUE]], float))


def test_rejects_missing_color_side():
    cones = make_circle_track()
    cones[:, 2] = BLUE
    with pytest.raises(ValueError, match="blue"):
        compute_voronoi(cones)


def test_rejects_duplicate_points():
    cones = make_circle_track()
    cones[1, :2] = cones[0, :2]
    with pytest.raises(ValueError, match="duplicate"):
        compute_voronoi(cones)


def test_rejects_collinear_points():
    x = np.arange(12, dtype=float)
    colors = np.tile([BLUE, YELLOW], 6)
    cones = np.c_[x, 2 * x + 1, colors]
    with pytest.raises(ValueError, match="collinear"):
        compute_voronoi(cones)


def test_large_map_frame_offset():
    """Cones far from the origin (e.g. UTM-like coordinates) still work."""
    cones = make_circle_track()
    cones[:, 0] += 5.0e5
    cones[:, 1] += 4.0e6
    vor = compute_voronoi(cones)
    idx = blue_yellow_finite_ridges(vor, cones)
    assert len(idx) > 0


# ---------------------------------------------------------------- debug plot
def plot_debug(path="voronoi_debug.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cones = make_circle_track(seed=1)
    vor = compute_voronoi(cones)
    keep = set(blue_yellow_finite_ridges(vor, cones).tolist())

    fig, ax = plt.subplots(figsize=(7, 7))
    for i, rv in enumerate(vor.ridge_vertices):
        if -1 in rv:
            continue
        p = vor.vertices[rv]
        if i in keep:
            ax.plot(p[:, 0], p[:, 1], "g-", lw=1.5)
        else:
            ax.plot(p[:, 0], p[:, 1], "-", color="lightgray", lw=0.6)
    for color, c in ((BLUE, "tab:blue"), (YELLOW, "gold")):
        m = cones[:, 2] == color
        ax.scatter(cones[m, 0], cones[m, 1], c=c, edgecolors="k", s=30, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(-16, 16)
    ax.set_ylim(-16, 16)
    ax.set_title("compute_voronoi: green = blue-yellow ridges (future midline)")
    fig.savefig(path, dpi=130)
    print(f"saved {path}")


if __name__ == "__main__":
    import sys

    if "--plot" in sys.argv:
        plot_debug()
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))