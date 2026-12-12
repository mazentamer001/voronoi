"""Unit tests for resolve_cone_colors, clean_cones, and densify_boundaries integration."""

import numpy as np
import pytest

from clean_cones import clean_cones
from compute_voronoi import compute_voronoi
from densify_boundaries import densify_boundaries
from load_cone_map import BLUE, ORANGE_BIG, UNKNOWN, YELLOW
from resolve_cone_colors import resolve_cone_colors


def make_oval_track(rx=25.0, ry=14.0, width=4.0, n_cones=60, seed=None):
    """Build a closed oval track with blue inner and yellow outer boundaries."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, n_cones, endpoint=False)
    x_in = (rx - 0.5 * width) * np.cos(t)
    y_in = (ry - 0.5 * width) * np.sin(t)
    x_out = (rx + 0.5 * width) * np.cos(t)
    y_out = (ry + 0.5 * width) * np.sin(t)
    blue = np.c_[x_in, y_in, np.full(n_cones, BLUE)]
    yellow = np.c_[x_out, y_out, np.full(n_cones, YELLOW)]
    cones = np.vstack([blue, yellow])
    if seed is not None:
        cones[:, :2] += rng.normal(scale=0.1, size=(len(cones), 2))
    return cones


def test_clean_narrow_track_is_unchanged():
    # Width (3.0 m) < cone spacing (~3.4 m): must not cross-vote or drop cones.
    track = make_oval_track(rx=30.0, ry=18.0, width=3.0, n_cones=44)
    res = resolve_cone_colors(track)
    assert res.n_flipped == 0
    assert res.n_relabeled == 0
    assert res.n_dropped == 0
    np.testing.assert_allclose(res.cones, track)


def test_resolves_contiguous_unknown_cluster_and_orange_gate():
    track = make_oval_track(width=3.2, n_cones=50)
    noisy = track.copy()
    noisy[10:15, 2] = UNKNOWN  # 5 consecutive unknowns on inner boundary
    noisy[0, 2] = ORANGE_BIG
    noisy[50, 2] = ORANGE_BIG

    res = resolve_cone_colors(noisy)
    assert res.gate.shape == (2, 2)
    assert res.n_relabeled == 7
    assert res.n_flipped == 0
    assert res.n_dropped == 0
    np.testing.assert_array_equal(res.cones[:, 2], track[:, 2])


def test_fixes_heavy_swapped_colors():
    track = make_oval_track(width=3.6, n_cones=60)
    noisy = track.copy()
    rng = np.random.default_rng(42)
    flip_idx = rng.choice(len(noisy), size=int(0.35 * len(noisy)), replace=False)
    noisy[flip_idx, 2] = 1 - noisy[flip_idx, 2]

    res = resolve_cone_colors(noisy)
    accuracy = float(np.mean(res.cones[:, 2] == track[:, 2]))
    assert accuracy > 0.98


def test_prunes_corridor_and_outside_ghost_cones():
    track = make_oval_track(rx=25.0, ry=15.0, width=4.2, n_cones=50)
    # Add corridor ghosts right between the two rails, and far outside ghosts.
    corridor_ghosts = np.array([
        [25.0, 0.0, BLUE],
        [-25.0, 0.0, YELLOW],
        [0.0, 15.0, UNKNOWN],
    ])
    outside_ghosts = np.array([
        [36.0, 0.0, YELLOW],
        [0.0, 25.0, YELLOW],
    ])
    noisy = np.vstack([track, corridor_ghosts, outside_ghosts])
    res = resolve_cone_colors(noisy)
    assert res.n_dropped == len(corridor_ghosts) + len(outside_ghosts)
    assert len(res.cones) == len(track)


def test_fix_swaps_false_preserves_original_labels():
    track = make_oval_track(width=4.0, n_cones=40)
    noisy = track.copy()
    noisy[5, 2] = 1 - noisy[5, 2]
    res = resolve_cone_colors(noisy, fix_swaps=False, prune_ghosts=False)
    assert res.n_flipped == 0
    assert res.cones[5, 2] == noisy[5, 2]


def test_small_track_fallback_and_validation():
    small = np.array([
        [0.0, 0.0, BLUE],
        [3.0, 0.0, BLUE],
        [6.0, 0.0, UNKNOWN],
        [0.0, 4.0, YELLOW],
        [3.0, 4.0, YELLOW],
        [6.0, 4.0, YELLOW],
    ])
    res = resolve_cone_colors(small, radius=3.5)
    assert res.cones[2, 2] == BLUE
    assert res.n_relabeled == 1

    with pytest.raises(ValueError, match="shape"):
        resolve_cone_colors(np.zeros((5, 2)))
    with pytest.raises(ValueError, match="NaN"):
        resolve_cone_colors(np.array([[np.nan, 0.0, BLUE], [1.0, 2.0, YELLOW]]))
    with pytest.raises(ValueError, match="at least one blue"):
        resolve_cone_colors(np.array([[0.0, 0.0, BLUE], [3.0, 0.0, BLUE]]))


def test_full_frontend_handles_noisy_pipeline_end_to_end():
    track = make_oval_track(rx=28.0, ry=16.0, width=3.8, n_cones=60, seed=7)
    noisy = track.copy()
    noisy[20:24, 2] = UNKNOWN
    noisy = np.delete(noisy, [8, 72], axis=0)
    noisy = np.vstack([noisy, noisy[:2] + [0.15, 0.05, 0.0], [[28.0, 0.0, BLUE]]])

    cleaned = clean_cones(noisy)
    resolved = resolve_cone_colors(cleaned)
    dense = densify_boundaries(resolved.cones)
    vor = compute_voronoi(dense)
    assert len(vor.vertices) > 0


def test_use_color_false_separates_both_boundaries_purely_from_geometry():
    track = make_oval_track(rx=28.0, ry=16.0, width=3.8, n_cones=60, seed=11)
    # Scramble all cone colours to UNKNOWN so the solver cannot use colour hints.
    blind = track.copy()
    blind[:, 2] = UNKNOWN

    res = resolve_cone_colors(blind, use_color=False)
    assert len(res.cones) == len(track)

    # Side A / side B may be globally swapped relative to BLUE / YELLOW, so check
    # that all 60 outer cones share one label and all 60 inner cones share the other.
    outer_labels = res.cones[:60, 2]
    inner_labels = res.cones[60:, 2]
    assert np.all(outer_labels == outer_labels[0])
    assert np.all(inner_labels == inner_labels[0])
    assert outer_labels[0] != inner_labels[0]
