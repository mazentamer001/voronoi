"""Unit tests for Step 5 (track widths + Gate 5b) and Step 6 (B-spline smoothing + Gate 6b)."""

from pathlib import Path

import numpy as np
import pytest

from load_cone_map import BLUE, YELLOW
from smooth_centerline import (
    attach_track_widths,
    check_normals_crossing,
    compute_track_boundaries,
    corridor_topology_valid,
    interp_track,
    smooth_and_resample_centerline,
    smoothed_centerline_valid,
)


def _make_oval_track(rx=30.0, ry=18.0, half_w=2.0, n_pts=80, zigzag=0.0):
    """Build a synthetic CCW oval centerline and corresponding blue/yellow cone walls."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    cx = rx * np.cos(theta)
    cy = ry * np.sin(theta)
    # Outward normal on CCW oval is right normal; inward normal is left normal
    nx = ry * np.cos(theta)
    ny = rx * np.sin(theta)
    nn = np.hypot(nx, ny)
    n_out = np.column_stack([nx / nn, ny / nn])
    n_in = -n_out

    center = np.column_stack([cx, cy])
    if zigzag > 0.0:
        sign = np.where(np.arange(n_pts) % 2 == 0, 1.0, -1.0)
        center = center + (zigzag * sign)[:, None] * n_in

    blue = center * 0.0 + np.column_stack([cx, cy]) + half_w * n_in
    yellow = np.column_stack([cx, cy]) + half_w * n_out
    cones = np.vstack([
        np.column_stack([blue, np.full(n_pts, BLUE)]),
        np.column_stack([yellow, np.full(n_pts, YELLOW)]),
    ])
    return center, cones


def test_attach_track_widths_recovers_symmetric_and_asymmetric_clearances():
    center, cones = _make_oval_track(rx=30.0, ry=20.0, half_w=2.0, n_pts=90)
    raw_track = attach_track_widths(center, cones, closed=True)
    assert raw_track.shape == (90, 4)
    assert np.allclose(raw_track[:, 2], 2.0, atol=0.15)
    assert np.allclose(raw_track[:, 3], 2.0, atol=0.15)

    # Shift centerline 0.5 m toward the inner (left) wall -> w_l ~= 1.5, w_r ~= 2.5
    theta = np.linspace(0.0, 2.0 * np.pi, 90, endpoint=False)
    nx = 20.0 * np.cos(theta)
    ny = 30.0 * np.sin(theta)
    nn = np.hypot(nx, ny)
    n_in = -np.column_stack([nx / nn, ny / nn])
    shifted = center + 0.5 * n_in
    raw_shifted = attach_track_widths(shifted, cones, closed=True)
    assert abs(float(np.median(raw_shifted[:, 3])) - 1.5) < 0.15
    assert abs(float(np.median(raw_shifted[:, 2])) - 2.5) < 0.15


def test_corridor_topology_valid_accepts_clean_and_rejects_figure8_and_open():
    center, cones = _make_oval_track(n_pts=60)
    raw_track = attach_track_widths(center, cones, closed=True)

    ok, issues = corridor_topology_valid(raw_track, closed=True)
    assert ok and issues == []

    # Open loop fails Gate 5b
    ok_open, issues_open = corridor_topology_valid(raw_track, closed=False)
    assert not ok_open
    assert any("open" in msg for msg in issues_open)

    # Figure-8 self-crossing fails C_poly
    t = np.linspace(0.0, 2.0 * np.pi, 80, endpoint=False)
    fig8 = np.column_stack([20.0 * np.sin(t), 10.0 * np.sin(2.0 * t), np.full(80, 1.8), np.full(80, 1.8)])
    ok_f8, issues_f8 = corridor_topology_valid(fig8, closed=True)
    assert not ok_f8
    assert any("self-intersecting" in msg for msg in issues_f8)


def test_interp_track_uniform_spacing_around_closed_loop():
    center, cones = _make_oval_track(rx=20.0, ry=20.0, n_pts=32)
    raw_track = attach_track_widths(center, cones, closed=True)
    prep = interp_track(raw_track, ds_prep=0.5, closed=True)
    steps = np.linalg.norm(np.diff(np.vstack([prep[:, :2], prep[:1, :2]]), axis=0), axis=1)
    assert abs(float(np.median(steps)) - 0.5) < 0.05
    assert float(steps.max() - steps.min()) < 0.05


def test_check_normals_crossing_detects_inner_radius_violation():
    # Circle of radius R = 5 m: w_inner = 2 m (< R) must NOT cross; w_inner = 6 m (> R) MUST cross
    n = 80
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xy = np.column_stack([5.0 * np.cos(theta), 5.0 * np.sin(theta)])

    safe = np.column_stack([xy, np.full(n, 2.0), np.full(n, 2.0)])
    assert not check_normals_crossing(safe, closed=True)

    crossing = np.column_stack([xy, np.full(n, 2.0), np.full(n, 6.0)])
    assert check_normals_crossing(crossing, closed=True)


def test_smooth_and_resample_removes_voronoi_zigzag_and_compensates_widths():
    center, cones = _make_oval_track(rx=30.0, ry=18.0, half_w=2.0, n_pts=100, zigzag=0.22)
    raw_track = attach_track_widths(center, cones, closed=True)

    sm_track, info = smooth_and_resample_centerline(raw_track, closed=True, ds_prep=0.5, s_reg=10.0, ds_opt=0.4)
    assert info["valid"] is True
    assert info["normals_crossing"] is False

    # Uniform spacing close to ds_opt = 0.4 m including closing seam
    steps = np.linalg.norm(np.diff(np.vstack([sm_track[:, :2], sm_track[:1, :2]]), axis=0), axis=1)
    assert abs(float(np.median(steps)) - 0.4) < 0.02
    assert float(steps.max()) < 0.45

    # Smoothed total track width stays close to 4.0 m and boundaries don't cross
    w_tot = sm_track[:, 2] + sm_track[:, 3]
    assert abs(float(np.median(w_tot)) - 4.0) < 0.25
    ok, issues = smoothed_centerline_valid(sm_track, closed=True)
    assert ok and issues == []

    # Reconstructed left/right boundaries match expected shapes and stay finite
    bl, br = compute_track_boundaries(sm_track, closed=True)
    assert bl.shape == (len(sm_track), 2)
    assert br.shape == (len(sm_track), 2)
    assert np.all(np.isfinite(bl)) and np.all(np.isfinite(br))


def test_smooth_and_resample_resolves_tight_hairpin_crossing_normals():
    # Sharp kidney/hairpin track with tight inner bend radius where naive normals cross
    t = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    x = 25.0 * np.cos(t) + 8.0 * np.cos(2.0 * t)
    y = 18.0 * np.sin(t) - 6.0 * np.sin(2.0 * t)
    raw_track = np.column_stack([x, y, np.full(120, 2.2), np.full(120, 2.2)])

    sm_track, info = smooth_and_resample_centerline(raw_track, closed=True, ds_prep=0.5, s_reg=5.0, ds_opt=0.4)
    assert info["valid"] is True
    assert info["normals_crossing"] is False
    assert info["min_width"] >= 0.35 - 1e-6


def test_pipeline_end_to_end_produces_valid_smoothed_centerline():
    from run_extract_loop import run_pipeline

    for rel_path in (
        "maps/JSON/train/track (1).json",
        "maps/noisy_inputs/missing_cones/track (11).json",
    ):
        p_file = Path(rel_path)
        if not p_file.exists():
            pytest.skip(f"map file not present: {rel_path}")
        res = run_pipeline(str(p_file))
        assert res.closed is True
        assert res.topology_valid is True
        assert res.smooth_valid is True
        assert res.smooth_info["normals_crossing"] is False
        assert res.smooth_track.ndim == 2 and res.smooth_track.shape[1] == 4
        assert len(res.smooth_track) > 500
