"""Unit tests for densify_boundaries.   Run: pytest test_densify_boundaries.py -v"""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from load_cone_map import BLUE, YELLOW, UNKNOWN
from densify_boundaries import densify_boundaries, MAX_GAP, MAX_WRAP_GAP
from test_resolve_cone_colors import make_track  # shared synthetic track


@pytest.fixture
def track():
    return make_track(width=4.0, spacing=3.0)


def n_blue(t):
    return int((t[:, 2] == BLUE).sum())


def added(dense, original):
    """Rows of `dense` that are not in `original`."""
    d, _ = cKDTree(original[:, :2]).query(dense[:, :2])
    return dense[d > 1e-9]


def sorted_rows(a):
    return a[np.lexsort((a[:, 2], a[:, 1], a[:, 0]))]


def test_dense_enough_track_is_unchanged(track):
    np.testing.assert_array_equal(densify_boundaries(track), track)


def test_input_is_not_modified(track):
    cut = np.delete(track, 10, axis=0)
    before = cut.copy()
    densify_boundaries(cut)
    np.testing.assert_array_equal(cut, before)


def test_single_missing_cone_is_refilled_near_the_truth(track):
    cut = np.delete(track, 10, axis=0)  # gap of ~6 m on the blue boundary
    dense = densify_boundaries(cut)
    new = added(dense, cut)
    assert len(new) == 1
    assert new[0, 2] == BLUE
    assert np.linalg.norm(new[0, :2] - track[10, :2]) < 0.6
    assert max_neighbour_gap(dense, BLUE) <= MAX_GAP + 1e-9


def max_neighbour_gap(t, color):
    pts = t[t[:, 2] == color][:, :2]
    d, _ = cKDTree(pts).query(pts, k=3)
    return d[:, 1:].max()


def test_gap_larger_than_wrap_gap_is_left_alone(track):
    cut = np.delete(track, [10, 11, 12], axis=0)  # ~12 m gap > 9 m
    assert len(densify_boundaries(cut)) == len(cut)


def test_every_position_on_the_loop_is_filled_including_the_seam(track):
    """Works wherever the gap is, and across the start/end of the array (closed loop)."""
    for i in list(range(0, n_blue(track), 4)) + [0, n_blue(track) - 1]:
        cut = np.delete(track, i, axis=0)
        new = added(densify_boundaries(cut), cut)
        assert len(new) == 1, f"gap at blue cone {i}"
        assert np.linalg.norm(new[0, :2] - track[i, :2]) < 0.6


def test_result_does_not_depend_on_array_order(track):
    cut = np.delete(track, [10, 30, 70], axis=0)
    ref = sorted_rows(added(densify_boundaries(cut), cut))
    assert len(ref) == 3
    for seed in range(5):
        shuffled = cut[np.random.default_rng(seed).permutation(len(cut))]
        got = sorted_rows(added(densify_boundaries(shuffled), shuffled))
        np.testing.assert_allclose(got, ref)


def test_ordered_mode_matches_geometric_mode_on_ordered_input(track):
    cut = np.delete(track, [10, 70], axis=0)  # blue and yellow stay in boundary order
    a = sorted_rows(added(densify_boundaries(cut, ordered=True), cut))
    b = sorted_rows(added(densify_boundaries(cut, ordered=False), cut))
    np.testing.assert_allclose(a, b)


def test_both_colours_are_densified_separately(track):
    nb = n_blue(track)
    cut = np.delete(track, [10, nb + 10], axis=0)
    new = added(densify_boundaries(cut), cut)
    assert sorted(new[:, 2].tolist()) == [BLUE, YELLOW]


def test_does_not_bridge_across_the_infield():
    """Two parallel arms 7 m apart (a hairpin) must not be joined along their length."""
    x = np.arange(0, 31, 3.0)
    arms = np.vstack([np.c_[x, np.zeros_like(x)], np.c_[x, np.full_like(x, 7.0)]])
    cones = np.c_[arms, np.full(len(arms), BLUE)]
    cones = np.vstack([cones, [[15.0, 3.5, YELLOW], [18.0, 3.5, YELLOW]]])
    new = added(densify_boundaries(cones), cones)
    interior = new[(new[:, 0] > 3.5) & (new[:, 0] < 26.5)]
    assert len(interior) == 0


def test_other_colours_pass_through(track):
    extra = np.vstack([track, [[0.0, 0.0, UNKNOWN]]])
    dense = densify_boundaries(extra)
    assert (dense[:, 2] == UNKNOWN).sum() == 1


def test_defaults_and_validation(track):
    assert (MAX_GAP, MAX_WRAP_GAP) == (5.0, 9.0)
    assert densify_boundaries(np.empty((0, 3))).shape == (0, 3)
    with pytest.raises(ValueError, match="shape"):
        densify_boundaries(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="max_gap"):
        densify_boundaries(track, max_gap=0)
    with pytest.raises(ValueError, match="max_wrap_gap"):
        densify_boundaries(track, max_gap=5, max_wrap_gap=4)
    cut = np.delete(track, [10, 11], axis=0)  # 9 m gap, filled when wrap=None -> 15
    assert len(densify_boundaries(cut, max_wrap_gap=None)) > len(cut)


# ------------------------------------------------------------------ regressions
def _two_arms_with_gap():
    """Row A has a 15 m gap (x=30..45); row B is a parallel arm of the same colour 9 m away."""
    def rows(y, xs):
        return np.c_[xs, np.full(len(xs), y), np.full(len(xs), BLUE)]

    xa = np.r_[np.arange(0, 31, 3.0), np.arange(45, 76, 3.0)]
    return np.vstack([rows(0.0, xa), rows(9.0, np.arange(0, 76, 3.0))])


@pytest.mark.parametrize("wrap", [20.0, 40.0, 100.0])
def test_large_max_wrap_gap_fills_the_gap_next_to_a_parallel_arm(wrap):
    cones = _two_arms_with_gap()
    new = added(densify_boundaries(cones, max_gap=5.0, max_wrap_gap=wrap), cones)
    assert len(new) == 2                                   # 15 m / 5 m -> 2 points
    assert np.allclose(new[:, 1], 0.0, atol=1e-6)          # on the gapped boundary
    assert ((new[:, 0] > 30) & (new[:, 0] < 45)).all()


def test_free_arm_ends_are_not_bridged_sideways():
    cones = _two_arms_with_gap()
    new = added(densify_boundaries(cones, max_gap=5.0, max_wrap_gap=40.0), cones)
    assert not ((new[:, 1] > 1.0) & (new[:, 1] < 8.0)).any()


@pytest.mark.parametrize("n_missing", [2, 3, 4])
def test_multi_cone_gap_on_a_real_track_with_large_wrap_gap(track, n_missing):
    cut = np.delete(track, np.arange(20, 20 + n_missing), axis=0)
    dense = densify_boundaries(cut, max_gap=5.0, max_wrap_gap=30.0)
    new = added(dense, cut)
    assert len(new) >= 1
    # every new point lies close to the true boundary (distance to the nearest true cone)
    d, _ = cKDTree(track[:, :2]).query(new[:, :2])
    assert (d < 3.0).all()
    assert max_neighbour_gap(dense, BLUE) <= 5.0 + 1e-9