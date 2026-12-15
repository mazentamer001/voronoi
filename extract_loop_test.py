"""Unit and integration tests for steps 5-7b:
filter_blue_yellow_ridges -> build_graph -> extract_loop -> is_loop_closed.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from build_graph import build_graph
from clean_cones import clean_cones
from compute_voronoi import compute_voronoi
from densify_boundaries import densify_boundaries
from extract_loop import extract_loop, is_loop_closed
from filter_blue_yellow_ridges import filter_blue_yellow_ridges, filter_corridor_ridges
from load_cone_map import BLUE, YELLOW, load_cone_map
from resolve_cone_colors import resolve_cone_colors
from resolve_cone_colors_test import make_oval_track


# ------------------------------------------------ filter_blue_yellow_ridges
def test_filter_blue_yellow_ridges_keeps_only_finite_by_edges():
    track = make_oval_track(rx=25.0, ry=15.0, width=4.0, n_cones=50)
    vor = compute_voronoi(track)
    mid_edges = filter_blue_yellow_ridges(vor, track)
    assert mid_edges.ndim == 2 and mid_edges.shape[1] == 2
    assert len(mid_edges) > 40
    assert (mid_edges >= 0).all()

    # Optional length/cone-distance filters should strictly narrow or keep the set.
    tight = filter_blue_yellow_ridges(vor, track, max_cone_dist=6.0, max_ridge_length=5.0)
    assert len(tight) <= len(mid_edges)
    assert len(tight) > 0


def test_filter_blue_yellow_ridges_validation():
    track = make_oval_track(n_cones=20)
    vor = compute_voronoi(track)
    with pytest.raises(ValueError, match="shape"):
        filter_blue_yellow_ridges(vor, track[:, :2])
    with pytest.raises(ValueError, match="max_cone_dist"):
        filter_blue_yellow_ridges(vor, track, max_cone_dist=0.0)
    with pytest.raises(ValueError, match="max_ridge_length"):
        filter_blue_yellow_ridges(vor, track, max_ridge_length=-1.0)


# --------------------------------------------------------------- build_graph
def test_build_graph_weights_and_positions():
    verts = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 4.0]])
    edges = np.array([[0, 1], [1, 2], [2, 2]])  # includes a self-loop to ignore
    G = build_graph(edges, verts)
    assert set(G.nodes()) == {0, 1, 2}
    assert G.number_of_edges() == 2
    assert np.isclose(G[0][1]["weight"], 5.0)
    assert np.isclose(G[1][2]["weight"], 3.0)
    np.testing.assert_allclose(G.nodes[1]["pos"], [3.0, 4.0])


def test_build_graph_empty_and_validation():
    verts = np.array([[0.0, 0.0], [1.0, 0.0]])
    G_empty = build_graph(np.empty((0, 2), dtype=int), verts)
    assert G_empty.number_of_nodes() == 0
    with pytest.raises(ValueError, match="vertices"):
        build_graph(np.array([[0, 1]]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="outside"):
        build_graph(np.array([[0, 5]]), verts)


# --------------------------------------------------- extract_loop & closure
def test_extract_loop_clean_oval_and_start_pose_orientation():
    track = make_oval_track(rx=25.0, ry=15.0, width=4.0, n_cones=50)
    vor = compute_voronoi(track)
    mid_edges = filter_blue_yellow_ridges(vor, track)
    G = build_graph(mid_edges, vor.vertices)

    # Start near (25, 0) heading +y (counter-clockwise)
    loop_ccw = extract_loop(G, start_pose=(25.0, 0.0, np.pi / 2))
    assert is_loop_closed(loop_ccw)
    assert np.linalg.norm(loop_ccw[0] - [25.0, 0.0]) < 2.0
    assert (loop_ccw[1, 1] - loop_ccw[-1, 1]) > 0.0

    # Same start position, opposite heading -y (clockwise)
    loop_cw = extract_loop(G, start_pose=(25.0, 0.0, -np.pi / 2))
    assert is_loop_closed(loop_cw)
    np.testing.assert_allclose(loop_cw[0], loop_ccw[0])
    assert (loop_cw[1, 1] - loop_cw[-1, 1]) < 0.0


def test_extract_loop_prunes_spurs_and_collapses_exterior_bubble():
    # Build a 16-node square cycle with a dead-end spur and a huge exterior bubble.
    theta = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    pts = np.c_[10.0 * np.cos(theta), 10.0 * np.sin(theta)]
    G = nx.Graph()
    for i, p in enumerate(pts):
        G.add_node(i, pos=p)
    for i in range(16):
        j = (i + 1) % 16
        G.add_edge(i, j, weight=float(np.linalg.norm(pts[i] - pts[j])))

    # Add a 2-node dead-end spur at node 2
    G.add_node(100, pos=np.array([20.0, 20.0]))
    G.add_node(101, pos=np.array([30.0, 30.0]))
    G.add_edge(2, 100, weight=15.0)
    G.add_edge(100, 101, weight=14.14)

    # Add a huge exterior parallel bubble between nodes 0 and 1
    G.add_node(200, pos=np.array([60.0, 5.0]))
    G.add_edge(0, 200, weight=50.0)
    G.add_edge(200, 1, weight=50.0)

    loop = extract_loop(G, start_pose=(10.0, 0.0))
    assert len(loop) == 16
    assert is_loop_closed(loop)
    assert np.linalg.norm(loop, axis=1).max() < 11.0


def test_extract_loop_ignores_tiny_ghost_cycle_near_start_pose():
    theta = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    pts = np.c_[20.0 * np.cos(theta), 20.0 * np.sin(theta)]
    G = nx.Graph()
    for i, p in enumerate(pts):
        G.add_node(i, pos=p)
    for i in range(40):
        j = (i + 1) % 40
        G.add_edge(i, j, weight=float(np.linalg.norm(pts[i] - pts[j])))

    # Tiny 4-node ghost cycle right at (0, 0)
    ghost = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    for k, p in enumerate(ghost, start=100):
        G.add_node(k, pos=p)
    for k in range(4):
        G.add_edge(100 + k, 100 + (k + 1) % 4, weight=1.0)

    loop = extract_loop(G, start_pose=(0.5, 0.5))
    assert len(loop) == 40
    assert is_loop_closed(loop)


def test_extract_loop_open_path_reports_not_closed():
    # Open 10-node chain with a side spur -> 2-core is empty, returns 10-node trunk, closed=False.
    G = nx.Graph()
    for i in range(10):
        G.add_node(i, pos=np.array([float(i) * 3.0, 0.0]))
        if i > 0:
            G.add_edge(i - 1, i, weight=3.0)
    G.add_node(99, pos=np.array([15.0, 5.0]))
    G.add_edge(5, 99, weight=5.0)

    loop = extract_loop(G, start_pose=(0.0, 0.0))
    assert len(loop) == 10
    assert not is_loop_closed(loop)
    np.testing.assert_allclose(loop[0], [0.0, 0.0])
    np.testing.assert_allclose(loop[-1], [27.0, 0.0])


def test_end_to_end_real_maps_produce_closed_loops():
    maps_dir = Path(__file__).parent / "maps"
    for name in ("track (1).json", "track (2).json"):
        p = maps_dir / name
        if not p.exists():
            continue
        raw = load_cone_map(str(p))
        dense = densify_boundaries(resolve_cone_colors(clean_cones(raw)).cones)
        vor = compute_voronoi(dense)
        mid_edges = filter_blue_yellow_ridges(vor, dense)
        G = build_graph(mid_edges, vor.vertices)
        loop = extract_loop(G)
        assert len(loop) > 200
        assert is_loop_closed(loop)


def test_corridor_ridges_survive_contiguous_color_swap_without_detour():
    # Flip 5 consecutive inner cones to YELLOW: strict blue-yellow detours outside,
    # whereas soft-colour corridor ridges keep a clean closed loop inside the corridor.
    track = make_oval_track(rx=25.0, ry=15.0, width=4.0, n_cones=50)
    swapped = track.copy()
    swapped[10:15, 2] = YELLOW
    vor = compute_voronoi(swapped)
    mid_edges, same_color = filter_corridor_ridges(vor, swapped)
    G = build_graph(mid_edges, vor.vertices, same_color=same_color)
    loop = extract_loop(G, start_pose=(25.0, 0.0, np.pi / 2))
    assert is_loop_closed(loop)
    assert len(loop) >= 40
    # Every point of the loop should stay inside the outer oval bounding box (no exterior detour).
    assert np.abs(loop[:, 0]).max() < 28.0
    assert np.abs(loop[:, 1]).max() < 18.0


def test_collapse_bubbles_prefers_straight_centerline_over_ladder_detour():
    # A 40-node closed loop where a small (< 22 m) 4-sided ladder cell sits along a straight
    # stretch and the real straight edge (3.2 m) is LONGER than the perpendicular rungs (2.6 m).
    # _collapse_bubbles must cut the ladder detour and keep the smooth straight centerline.
    pts = []
    # Bottom straight: x = 0, 3.2, 6.4, ..., 32.0 at y = 0 (11 pts)
    for k in range(11):
        pts.append([3.2 * k, 0.0])
    # Right semicircle (9 pts)
    for ang in np.linspace(-np.pi / 2, np.pi / 2, 11)[1:-1]:
        pts.append([32.0 + 10.0 * np.cos(ang), 10.0 + 10.0 * np.sin(ang)])
    # Top straight back to x = 0 at y = 20 (11 pts)
    for k in range(10, -1, -1):
        pts.append([3.2 * k, 20.0])
    # Left semicircle (9 pts)
    for ang in np.linspace(np.pi / 2, 3 * np.pi / 2, 11)[1:-1]:
        pts.append([10.0 * np.cos(ang), 10.0 + 10.0 * np.sin(ang)])

    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    G = nx.Graph()
    for i, p in enumerate(pts):
        G.add_node(i, pos=p)
    for i in range(n):
        j = (i + 1) % n
        d = float(np.linalg.norm(pts[i] - pts[j]))
        G.add_edge(i, j, weight=d, length=d, same_color=True)

    # Attach a 4-sided side-step box above the straight edge (4 -> 5) with shorter rungs (2.6 m)
    # and a slightly shorter parallel edge (3.0 m) so longest-edge deletion would break the straight!
    G.add_node(100, pos=np.array([pts[4, 0] + 0.1, 2.6]))
    G.add_node(101, pos=np.array([pts[5, 0] - 0.1, 2.6]))
    for u, v in [(4, 100), (100, 101), (101, 5)]:
        d = float(np.linalg.norm(G.nodes[u]["pos"] - G.nodes[v]["pos"]))
        G.add_edge(u, v, weight=d, length=d, same_color=True)

    loop = extract_loop(G, start_pose=(0.0, 0.0))
    assert is_loop_closed(loop)
    assert len(loop) == n
    # No point on the bottom straight should have jumped up to y = 2.6
    bottom = loop[(loop[:, 0] >= 10.0) & (loop[:, 0] <= 20.0) & (loop[:, 1] < 10.0)]
    assert len(bottom) >= 2
    assert np.allclose(bottom[:, 1], 0.0)


def test_filter_corridor_ridges_blocks_parallel_hairpin_ladder_rungs():
    # Two closely spaced parallel straight lanes (width = 4.0 m, gap between inner walls = 3.8 m,
    # cone spacing ~ 3.8 m) connected at both ends by semicircles, forming a dog-bone / tight
    # parallel corridor with missing/unknown colors on the inner divider.
    from densify_boundaries import _segments_intersect
    from load_cone_map import UNKNOWN

    w = 4.0
    gap = 3.8
    # Upper lane center at y = +(gap/2 + w/2) = +3.9; lower lane center at y = -3.9
    # Inner walls sit at y = +1.9 and y = -1.9 (separated by 3.8 m ~= track width!)
    xs = np.arange(-20.0, 20.1, 3.8)
    upper_outer = np.c_[xs, np.full_like(xs, gap / 2 + w)]
    upper_inner = np.c_[xs, np.full_like(xs, gap / 2)]
    lower_inner = np.c_[xs, np.full_like(xs, -gap / 2)]
    lower_outer = np.c_[xs, np.full_like(xs, -(gap / 2 + w))]

    # Close both ends smoothly with right and left U-turns
    r_in = gap / 2
    r_out = gap / 2 + w
    ang_r = np.linspace(-np.pi / 2, np.pi / 2, 12)[1:-1]
    ang_l = np.linspace(np.pi / 2, 3 * np.pi / 2, 12)[1:-1]
    right_outer = np.c_[20.0 + r_out * np.cos(ang_r), r_out * np.sin(ang_r)]
    right_inner = np.c_[20.0 + r_in * np.cos(ang_r[1::2]), r_in * np.sin(ang_r[1::2])]
    left_outer = np.c_[-20.0 + r_out * np.cos(ang_l), r_out * np.sin(ang_l)]
    left_inner = np.c_[-20.0 + r_in * np.cos(ang_l[1::2]), r_in * np.sin(ang_l[1::2])]

    outer_xy = np.vstack([upper_outer, right_outer, lower_outer[::-1], left_outer])
    inner_xy = np.vstack([upper_inner, right_inner, lower_inner[::-1], left_inner])

    # Mark inner divider cones UNKNOWN/YELLOW to mimic the noisy SLAM case
    outer_col = np.full(len(outer_xy), BLUE)
    inner_col = np.where(np.arange(len(inner_xy)) % 2 == 0, YELLOW, UNKNOWN)
    cones = np.vstack([
        np.column_stack([outer_xy, outer_col]),
        np.column_stack([inner_xy, inner_col]),
    ])

    vor = compute_voronoi(cones)
    mid_edges, same_color = filter_corridor_ridges(vor, cones)
    G = build_graph(mid_edges, vor.vertices, same_color=same_color, same_color_penalty=1.15)
    loop = extract_loop(G, start_pose=(0.0, -(gap / 2 + w / 2)))

    assert is_loop_closed(loop)
    assert len(loop) >= 24

    # Verify zero segments of the extracted loop cross either inner divider wall
    divider_segs = [
        (upper_inner[k], upper_inner[k + 1]) for k in range(len(upper_inner) - 1)
    ] + [
        (lower_inner[k], lower_inner[k + 1]) for k in range(len(lower_inner) - 1)
    ]
    m = len(loop)
    for k in range(m):
        p1, p2 = loop[k], loop[(k + 1) % m]
        for q1, q2 in divider_segs:
            assert not _segments_intersect(p1, p2, q1, q2), (
                f"Loop segment {p1}->{p2} crossed inner hairpin wall {q1}->{q2}"
            )


def test_missing_curved_hairpin_cones_reconstructed_by_densify_and_mirroring():
    # Drop 5 consecutive inner (BLUE) cones along the curved end of an oval (~18 m hole).
    # Long-gap Hermite bridging + opposite-wall normal mirroring should keep the centerline
    # closed and hugging the true track corridor without cutting across the corner.
    track = make_oval_track(rx=28.0, ry=16.0, width=4.0, n_cones=44)
    cut = np.delete(track, np.arange(0, 5), axis=0)
    dense = densify_boundaries(cut, max_gap=4.0, max_wrap_gap=15.0, use_color=True, predict_opposite=True)
    assert len(dense) > len(cut) + 2

    vor = compute_voronoi(dense)
    from filter_blue_yellow_ridges import filter_strict_corridor_ridges

    mid_edges = filter_strict_corridor_ridges(vor, dense)
    G = build_graph(mid_edges, vor.vertices)
    loop = extract_loop(G, start_pose=(28.0, 0.0, np.pi / 2))
    assert is_loop_closed(loop)
    # Centerline should stay close to the true clean oval cones everywhere (no corner cut)
    from scipy.spatial import cKDTree

    d_to_truth = cKDTree(track[:, :2]).query(loop)[0]
    assert float(d_to_truth.max()) < 3.8


def test_prune_off_rail_ghosts_and_strict_filter_reject_corridor_and_outside_ghosts():
    # Inject inside-corridor and outside-track ghost cones into a clean oval; verify the
    # coherent-colour pipeline prunes them and extracts a clean closed centerline inside the track.
    from densify_boundaries import prune_off_rail_ghosts
    from filter_blue_yellow_ridges import filter_strict_corridor_ridges
    from scipy.spatial import cKDTree

    track = make_oval_track(rx=28.0, ry=16.0, width=4.0, n_cones=44)
    ghosts = np.array([
        [0.0, 16.0, BLUE],       # dead-center inside top straight
        [5.0, 15.8, YELLOW],     # dead-center inside top straight
        [0.0, -16.0, YELLOW],    # dead-center inside bottom straight
        [0.0, 22.5, BLUE],       # outside top wall (wrong colour outside yellow)
        [0.0, -22.5, YELLOW],    # outside bottom wall
        [33.5, 0.0, BLUE],       # outside right turn
    ], dtype=float)
    noisy = np.vstack([track, ghosts])

    pruned = prune_off_rail_ghosts(noisy)
    # At least the dead-center inside-corridor ghosts must be removed before Voronoi
    assert len(pruned) < len(noisy) - 2

    dense = densify_boundaries(pruned, max_gap=4.0, max_wrap_gap=15.0, use_color=True, predict_opposite=True)
    vor = compute_voronoi(dense)
    mid_edges = filter_strict_corridor_ridges(vor, dense)
    G = build_graph(mid_edges, vor.vertices)
    loop = extract_loop(G, start_pose=(28.0, 0.0, np.pi / 2))

    assert is_loop_closed(loop)
    assert len(loop) >= 36
    d_to_truth = cKDTree(track[:, :2]).query(loop)[0]
    assert float(d_to_truth.max()) < 3.8


def test_densify_does_not_jump_across_parallel_hairpin_infield_or_mirror_into_infield():
    # Tight parallel hairpin where both the upper and lower inner YELLOW walls have open gaps
    # across from each other (~6 m apart across the empty infield). Densify must NOT bridge
    # diagonally from the upper yellow wall to the lower yellow wall, nor mirror a fake BLUE
    # cone into the infield or into the other track lane.
    xs = np.arange(0.0, 44.1, 3.8)
    # Upper lane: BLUE at y=+8, YELLOW at y=+4; Lower lane: YELLOW at y=-4, BLUE at y=-8
    # Drop 3 yellow cones on the upper wall (indices 4..6) and 2 on the lower wall (indices 2..3)
    upper_blue = np.c_[xs, np.full_like(xs, 8.0), np.full_like(xs, BLUE)]
    upper_yellow = np.c_[np.delete(xs, [4, 5, 6]), np.full(len(xs) - 3, 4.0), np.full(len(xs) - 3, YELLOW)]
    lower_yellow = np.c_[np.delete(xs, [2, 3]), np.full(len(xs) - 2, -4.0), np.full(len(xs) - 2, YELLOW)]
    lower_blue = np.c_[xs, np.full_like(xs, -8.0), np.full_like(xs, BLUE)]
    cones = np.vstack([upper_blue, upper_yellow, lower_yellow, lower_blue])

    dense = densify_boundaries(cones, max_gap=4.0, max_wrap_gap=15.0, use_color=True, predict_opposite=True)
    from scipy.spatial import cKDTree

    added = dense[cKDTree(cones[:, :2]).query(dense[:, :2])[0] > 1e-6]
    # Zero added cones may land inside the empty infield (-2.5 < y < +2.5)
    assert not ((added[:, 1] > -2.5) & (added[:, 1] < 2.5)).any(), f"Infield cones added: {added}"
    # Zero added BLUE cones may land inside either track lane (|y| < 6.5)
    added_blue = added[added[:, 2] == BLUE]
    assert not (np.abs(added_blue[:, 1]) < 6.5).any(), f"Fake BLUE cone inside corridor: {added_blue}"


def test_scale_invariant_wide_track_with_missing_cones():
    # Wide 8.0 m circuit (like track 84) with 4 missing consecutive inner cones:
    # scale-invariant width estimation should mirror the missing wall and extract a closed loop.
    from filter_blue_yellow_ridges import filter_strict_corridor_ridges
    from scipy.spatial import cKDTree

    track = make_oval_track(rx=55.0, ry=35.0, width=8.0, n_cones=60)
    cut = np.delete(track, np.arange(0, 4), axis=0)
    dense = densify_boundaries(cut, max_gap=4.0, max_wrap_gap=15.0, use_color=True, predict_opposite=True)
    assert len(dense) > len(cut)

    vor = compute_voronoi(dense)
    mid_edges = filter_strict_corridor_ridges(vor, dense)
    G = build_graph(mid_edges, vor.vertices)
    loop = extract_loop(G, start_pose=(55.0, 0.0, np.pi / 2), max_edge_len=24.0, max_bridge_gap=48.0)
    assert is_loop_closed(loop)
    assert len(loop) >= 45
    assert float(cKDTree(track[:, :2]).query(loop)[0].max()) < 6.5


def test_stitch_open_endpoints_uses_smooth_hermite_curve():
    # Open 30-node C-shaped track missing a 16 m curved arc between two aligned open ends:
    # _stitch_open_endpoints should insert smooth Hermite intermediate points curving outward
    # rather than a single 16 m straight chord.
    theta = np.linspace(0.35, 2.0 * np.pi - 0.35, 34)
    pts = np.c_[22.0 * np.cos(theta), 22.0 * np.sin(theta)]
    G = nx.Graph()
    for i, p in enumerate(pts):
        G.add_node(i, pos=p)
    for i in range(len(pts) - 1):
        d = float(np.linalg.norm(pts[i + 1] - pts[i]))
        G.add_edge(i, i + 1, weight=d, length=d)

    loop = extract_loop(G, start_pose=(22.0, 0.0), max_bridge_gap=26.0)
    assert is_loop_closed(loop)
    assert len(loop) > len(pts) + 2  # intermediate Hermite points were inserted
    steps = np.linalg.norm(np.diff(np.vstack([loop, loop[:1]]), axis=0), axis=1)
    assert float(steps.max()) < 6.0  # no raw 15 m straight jump
    # Every point on the bridged arc should stay close to the r=22 circle (not cut straight across at x=20.6)
    radii = np.linalg.norm(loop, axis=1)
    assert float(radii.min()) > 21.3
