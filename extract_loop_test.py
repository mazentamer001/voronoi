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
