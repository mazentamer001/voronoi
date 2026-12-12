"""Step 6 of the Voronoi global planner: build a weighted graph from midpoint ridges."""

from __future__ import annotations

import networkx as nx
import numpy as np


def build_graph(
    mid_edges: np.ndarray,
    vertices: np.ndarray,
    same_color: np.ndarray | None = None,
    same_color_penalty: float = 2.0,
) -> nx.Graph:
    """Turn unordered Voronoi midpoint segments into a weighted undirected graph.

    Parameters
    ----------
    mid_edges : (E, 2) int array
        Vertex index pairs returned by ``filter_blue_yellow_ridges`` or ``filter_corridor_ridges``.
    vertices : (V, 2) float array
        Voronoi vertex coordinates (``vor.vertices``).
    same_color : (E,) bool array or None, optional
        Optional mask marking non-(blue, yellow) corridor bridges. When provided,
        those edges receive ``weight = length * same_color_penalty`` while keeping
        their true Euclidean ``length`` attribute.
    same_color_penalty : float, optional
        Soft cost multiplier applied to ``same_color`` edges (default 3.0).

    Returns
    -------
    G : networkx.Graph
        Nodes are integer Voronoi vertex indices with attribute ``pos`` = ``np.ndarray([x, y])``.
        Edges carry ``weight`` (soft routing cost), ``length`` (Euclidean m), and ``same_color``.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 2:
        raise ValueError(f"vertices must have shape (V, 2), got {verts.shape}")

    edges = np.asarray(mid_edges, dtype=np.int64)
    if edges.size == 0:
        return nx.Graph()
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(f"mid_edges must have shape (E, 2), got {edges.shape}")
    if edges.min() < 0 or edges.max() >= len(verts):
        raise ValueError("mid_edges contains vertex indices outside vertices")

    if same_color is not None:
        sc_arr = np.asarray(same_color, dtype=bool).ravel()
        if len(sc_arr) != len(edges):
            raise ValueError("same_color must have the same length as mid_edges")
    else:
        sc_arr = np.zeros(len(edges), dtype=bool)

    G = nx.Graph()
    used_nodes = np.unique(edges)
    for idx in used_nodes:
        i = int(idx)
        G.add_node(i, pos=verts[i].copy())

    for (u_raw, v_raw), is_sc in zip(edges, sc_arr):
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        length = float(np.linalg.norm(verts[u] - verts[v]))
        if not np.isfinite(length):
            continue
        mult = float(same_color_penalty) if is_sc else 1.0
        G.add_edge(u, v, weight=length * mult, length=length, same_color=bool(is_sc))

    return G
