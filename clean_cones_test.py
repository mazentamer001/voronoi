"""Unit tests for clean_cones.   Run: pytest test_clean_cones.py -v"""

import numpy as np
import pytest

from load_cone_map import BLUE, YELLOW, UNKNOWN, ORANGE_BIG, ORANGE_SMALL
from clean_cones import clean_cones
from test_resolve_cone_colors import make_track  # shared synthetic track


@pytest.fixture
def track():
    return make_track()


def row(x, y, c):
    return np.array([[x, y, c]], dtype=float)


def test_clean_track_is_unchanged(track):
    np.testing.assert_allclose(clean_cones(track), track)


def test_input_is_not_modified(track):
    noisy = np.vstack([track, track[:3] + [0.05, 0.0, 0.0]])
    before = noisy.copy()
    clean_cones(noisy)
    np.testing.assert_array_equal(noisy, before)


def test_merges_same_colour_duplicates(track):
    dup = track[:5] + [0.1, 0.05, 0.0]
    out = clean_cones(np.vstack([track, dup]), dist_tol=0.3)
    assert len(out) == len(track)
    assert (out[:, 2] == track[:, 2]).all()


def test_merged_position_is_the_mean():
    cones = np.vstack([row(0, 0, BLUE), row(0.2, 0, BLUE), row(5, 0, YELLOW)])
    out = clean_cones(cones, dist_tol=0.3)
    assert len(out) == 2
    np.testing.assert_allclose(out[0, :2], [0.1, 0.0])


def test_duplicate_with_unknown_keeps_the_real_colour():
    cones = np.vstack([row(0, 0, BLUE), row(0.1, 0, UNKNOWN), row(4, 0, YELLOW)])
    out = clean_cones(cones)
    assert len(out) == 2
    assert out[0, 2] == BLUE


def test_blue_yellow_conflict_becomes_unknown():
    cones = np.vstack([row(0, 0, BLUE), row(0.1, 0, YELLOW), row(4, 0, BLUE)])
    out = clean_cones(cones)
    assert len(out) == 2
    assert out[0, 2] == UNKNOWN


def test_orange_wins_over_other_colours():
    cones = np.vstack([row(0, 0, BLUE), row(0.1, 0, ORANGE_BIG), row(3, 0, ORANGE_SMALL),
                       row(3.1, 0, UNKNOWN), row(6, 0, YELLOW)])
    out = clean_cones(cones)
    assert [int(c) for c in out[:, 2]] == [ORANGE_BIG, ORANGE_SMALL, YELLOW]


def test_unknown_and_orange_cones_are_kept(track):
    noisy = track.copy()
    noisy[3, 2] = UNKNOWN
    noisy[40, 2] = ORANGE_BIG
    out = clean_cones(noisy)
    assert len(out) == len(track)
    assert (out[:, 2] == UNKNOWN).sum() == 1
    assert (out[:, 2] == ORANGE_BIG).sum() == 1


def test_isolated_outlier_is_removed(track):
    out = clean_cones(np.vstack([track, row(300, 300, BLUE)]), outlier_radius=10.0)
    assert len(out) == len(track)


def test_outlier_radius_is_respected(track):
    stray = row(track[:, 0].max() + 6, 0, BLUE)  # ~6 m from the nearest cone
    assert len(clean_cones(np.vstack([track, stray]), outlier_radius=20.0)) == len(track) + 1
    assert len(clean_cones(np.vstack([track, stray]), outlier_radius=5.0)) == len(track)


def test_nan_rows_are_removed(track):
    bad = np.vstack([track, [[np.nan, 1.0, BLUE]], [[2.0, np.inf, YELLOW]]])
    assert len(clean_cones(bad)) == len(track)


def test_order_of_first_appearance_is_kept():
    cones = np.vstack([row(0, 0, BLUE), row(4, 0, YELLOW), row(0.1, 0, BLUE), row(8, 0, BLUE)])
    out = clean_cones(cones)
    np.testing.assert_allclose(out[:, 0], [0.05, 4, 8])


def test_edge_cases():
    assert clean_cones(np.empty((0, 3))).shape == (0, 3)
    one = row(1, 2, BLUE)
    np.testing.assert_array_equal(clean_cones(one), one)
    with pytest.raises(ValueError, match="shape"):
        clean_cones(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        clean_cones(one, dist_tol=-1)