"""Steps 7 & 7b of the Voronoi global planner: extract an ordered track loop and check closure."""

from __future__ import annotations

import networkx as nx
import numpy as np


def _parse_start_pose(start_pose):
    """Parse start_pose as None, (x, y), or (x, y, heading_rad)."""
    if start_pose is None:
        return None, None
    arr = np.asarray(start_pose, dtype=np.float64).ravel()
    if arr.size == 2:
        if not np.isfinite(arr).all():
            raise ValueError("start_pose contains NaN or inf")
        return arr.copy(), None
    if arr.size == 3:
        if not np.isfinite(arr).all():
            raise ValueError("start_pose contains NaN or inf")
        return arr[:2].copy(), float(arr[2])
    raise ValueError(f"start_pose must have length 2 or 3, got {arr.size}")


def _node_pos(G: nx.Graph, node: int) -> np.ndarray:
    return np.asarray(G.nodes[node]["pos"], dtype=np.float64)


def _select_component(G: nx.Graph, start_xy: np.ndarray | None) -> set[int]:
    """Select the main track connected component (largest, or substantial & nearest start_xy)."""
    comps = list(nx.connected_components(G))
    if len(comps) == 1:
        return comps[0]

    max_size = max(len(c) for c in comps)
    if start_xy is None:
        return max(
            comps,
            key=lambda c: (len(c), G.subgraph(c).size(weight="weight")),
        )

    # Ignore tiny ghost bubbles (< 25% of main component) even if close to start_xy.
    min_keep = max(4, int(0.25 * max_size))
    substantial = [c for c in comps if len(c) >= min_keep] or comps

    def min_dist(comp):
        pts = np.array([_node_pos(G, n) for n in comp])
        return float(np.linalg.norm(pts - start_xy, axis=1).min())

    return min(substantial, key=min_dist)


def _extract_chains(G: nx.Graph, junctions: set[int]) -> list[list[int]]:
    """Decompose a 2-core with junctions into maximal chains between junction nodes."""
    chains = []
    visited_edges = set()
    for u in junctions:
        for nxt in G.neighbors(u):
            edge_key = (min(u, nxt), max(u, nxt))
            if edge_key in visited_edges:
                continue
            chain = [u, nxt]
            visited_edges.add(edge_key)
            prev, cur = u, nxt
            while cur not in junctions:
                nbrs = [w for w in G.neighbors(cur) if w != prev]
                if not nbrs:
                    break
                w = nbrs[0]
                visited_edges.add((min(cur, w), max(cur, w)))
                chain.append(w)
                prev, cur = cur, w
            chains.append(chain)
    return chains


def _edge_length(edge_data: dict) -> float:
    return float(edge_data.get("length", edge_data.get("weight", 1.0)))


def _chain_cost(G: nx.Graph, chain: list[int]) -> tuple[float, float, float, float]:
    """Rank parallel chains between two junctions (lower = preferred to KEEP).

    1. Penalize chains with huge exterior jump edges (max_edge > 10 m).
    2. Penalize short jagged outward V-spikes (<= 6 edges with a sharp > 98 deg bend
       or long > 7.5 m spike edge) so smooth inside corridor edges always win.
    3. Preserve well-sampled real corridor lobes/hairpins (>= 10 edges, max_edge <= 6.5 m)
       over short neck-pinch shortcuts.
    4. Among small local bubbles, prefer lower length + turn penalty (colour is soft only).
    """
    n_edges = len(chain) - 1
    lengths = [_edge_length(G[chain[k]][chain[k + 1]]) for k in range(n_edges)]
    sc_len = sum(
        lengths[k] for k in range(n_edges) if G[chain[k]][chain[k + 1]].get("same_color", False)
    )
    total_len = float(sum(lengths))
    max_e = max(lengths) if lengths else 0.0

    # Measure sharpest interior turn along the chain (cos < -0.15 => turn > 98 deg)
    # and count ~70+ deg turns (cos < 0.34) to catch rectangular staircase detours.
    min_cos = 1.0
    turn_pen = 0.0
    n_sharp_70 = 0
    if n_edges >= 2:
        pts = np.array([_node_pos(G, u) for u in chain], dtype=np.float64)
        for k in range(1, n_edges):
            v1 = pts[k] - pts[k - 1]
            v2 = pts[k + 1] - pts[k]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-9 and n2 > 1e-9:
                c = float(np.clip((v1 @ v2) / (n1 * n2), -1.0, 1.0))
                if c < min_cos:
                    min_cos = c
                if c < 0.34:
                    n_sharp_70 += 1
                    turn_pen += (0.34 - c) * 9.0
                if c < 0.0:
                    turn_pen += (-c) * 12.0

    has_jump = 1.0 if max_e > 10.0 else 0.0
    is_v_spike = 1.0 if (
        (n_edges <= 6 and (min_cos < -0.15 or max_e > 7.5))
        or (n_edges <= 8 and n_sharp_70 >= 2)
    ) else 0.0
    is_real_lobe = n_edges >= 10 and max_e <= 6.5
    smooth_cost = total_len + turn_pen + 0.15 * sc_len
    return (has_jump, is_v_spike, -1.0 if is_real_lobe else 0.0, -total_len if is_real_lobe else smooth_cost)


def _local_sharpness(G: nx.Graph, nodes: set[int]) -> float:
    """Measure turn sharpness penalty at degree-2 vertices within ``nodes``."""
    pen = 0.0
    for u in nodes:
        if u not in G or G.degree(u) != 2:
            continue
        a, b = list(G.neighbors(u))
        pu = _node_pos(G, u)
        v1 = pu - _node_pos(G, a)
        v2 = _node_pos(G, b) - pu
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1e-9 and n2 > 1e-9:
            c = float(np.clip((v1 @ v2) / (n1 * n2), -1.0, 1.0))
            if c < 0.45:
                pen += (0.45 - c) ** 2 * 12.0
            if c < 0.25:
                pen += (0.25 - c) * 15.0
            if c < -0.1:
                pen += (-0.1 - c) * 25.0 + 10.0
    return pen


def _collapse_bubbles(G: nx.Graph) -> nx.Graph:
    """Remove self-loop bubbles and spurious parallel detours from a 2-core graph."""
    sub = G.copy()
    for _ in range(len(sub) + 1):
        sub = nx.k_core(sub, k=2).copy()
        if sub.number_of_nodes() == 0:
            return sub

        # 0. Peel tiny (< 22 m) ghost triangles / ladder cells by removing the edge
        #    that leaves the smoothest local 2-core (preserving the straight centerline).
        if sub.number_of_nodes() >= 30:
            cut_tri = False
            small_cycs = []
            for cyc in nx.cycle_basis(sub):
                if len(cyc) > 12:
                    continue
                perim = sum(
                    _edge_length(sub[cyc[k]][cyc[(k + 1) % len(cyc)]]) for k in range(len(cyc))
                )
                if perim < 22.0:
                    small_cycs.append((perim, cyc))
            if small_cycs:
                small_cycs.sort(key=lambda item: item[0])
                cur_bc = max((len(b) for b in nx.biconnected_components(sub)), default=0)
                for _, cyc in small_cycs:
                    region = set(cyc)
                    for u in cyc:
                        region.update(sub.neighbors(u))
                    best_choice = None
                    for k in range(len(cyc)):
                        ua, va = cyc[k], cyc[(k + 1) % len(cyc)]
                        trial = sub.copy()
                        trial.remove_edge(ua, va)
                        tc = nx.k_core(trial, k=2)
                        if (
                            tc.number_of_nodes() >= sub.number_of_nodes() - len(cyc)
                            and nx.is_connected(tc)
                        ):
                            new_bc = max((len(b) for b in nx.biconnected_components(tc)), default=0)
                            if new_bc >= cur_bc - len(cyc):
                                sharp = _local_sharpness(tc, region)
                                is_sc = 1 if sub[ua][va].get("same_color", False) else 0
                                elen = _edge_length(sub[ua][va])
                                score = (round(sharp, 3), -is_sc, -elen)
                                if best_choice is None or score < best_choice[0]:
                                    best_choice = (score, tc)
                    if best_choice is not None:
                        sub = best_choice[1].copy()
                        cut_tri = True
                        break
            if cut_tri:
                continue

        junctions = {n for n, d in sub.degree() if d >= 3}
        if not junctions:
            return sub

        chains = _extract_chains(sub, junctions)
        changed = False

        # 1. Remove short self-loop chains u -> ... -> u when u keeps >= 2 other edges.
        for ch in chains:
            clen = sum(_edge_length(sub[ch[k]][ch[k + 1]]) for k in range(len(ch) - 1))
            if ch[0] == ch[-1] and sub.degree(ch[0]) >= 4 and clen < 26.0:
                for k in range(len(ch) - 1):
                    if sub.has_edge(ch[k], ch[k + 1]):
                        sub.remove_edge(ch[k], ch[k + 1])
                changed = True
                break
        if changed:
            continue

        # 2. Collapse parallel chains between the same junction pair (u, v) when another
        #    path still links u and v in the rest of the loop.
        by_pair: dict[tuple[int, int], list[list[int]]] = {}
        for ch in chains:
            if ch[0] == ch[-1]:
                continue
            key = (min(ch[0], ch[-1]), max(ch[0], ch[-1]))
            by_pair.setdefault(key, []).append(ch)

        for (u, v), group in by_pair.items():
            if len(group) < 2:
                continue
            group_sorted = sorted(group, key=lambda c: _chain_cost(sub, c))
            # Check whether removing all extra chains still leaves u and v in a 2-core.
            trial = sub.copy()
            for drop_ch in group_sorted[1:]:
                for k in range(len(drop_ch) - 1):
                    if trial.has_edge(drop_ch[k], drop_ch[k + 1]):
                        trial.remove_edge(drop_ch[k], drop_ch[k + 1])
            trial_core = nx.k_core(trial, k=2)
            cur_bc = max((len(b) for b in nx.biconnected_components(sub)), default=0)
            new_bc = max((len(b) for b in nx.biconnected_components(trial_core)), default=0)
            dropped_nodes = sum(max(0, len(c) - 2) for c in group_sorted[1:])
            if (
                u in trial_core
                and v in trial_core
                and nx.has_path(trial_core, u, v)
                and new_bc >= cur_bc - dropped_nodes - 2
            ):
                sub = trial_core.copy()
                changed = True
                break

        if not changed:
            return sub
    return sub


def _walk_simple_cycle(
    G: nx.Graph,
    start_xy: np.ndarray | None,
    max_backtracks: int = 12000,
    min_cycle_override: int | None = None,
) -> list[int] | None:
    """Walk an ordered simple cycle in a 2-core graph; returns None if no full cycle is found."""
    biconns = list(nx.biconnected_components(G))
    if biconns:
        best_bc = max(biconns, key=len)
        if len(best_bc) >= 4 and len(best_bc) < G.number_of_nodes():
            G = G.subgraph(best_bc).copy()

    nodes = list(G.nodes())
    by_deg2 = [
        n for n in nodes
        if G.degree(n) == 2 and all(not G[n][w].get("same_color", False) for w in G.neighbors(n))
    ]
    pool = by_deg2 or [n for n in nodes if G.degree(n) == 2] or nodes
    if start_xy is not None:
        primary = min(pool, key=lambda n: float(np.linalg.norm(_node_pos(G, n) - start_xy)))
    else:
        primary = pool[0]
    seed_starts = [primary]
    for frac in (0.33, 0.67):
        cand = pool[min(len(pool) - 1, int(frac * len(pool)))]
        if cand not in seed_starts:
            seed_starts.append(cand)
    start = seed_starts[0]

    min_cycle = min_cycle_override if min_cycle_override is not None else max(4, int(0.45 * G.number_of_nodes()))

    # Fast exact walk when every node has degree 2.
    if all(G.degree(n) == 2 for n in nodes):
        order = [start]
        nbrs = list(G.neighbors(start))
        prev, cur = start, nbrs[0]
        while cur != start:
            order.append(cur)
            nxt_list = [w for w in G.neighbors(cur) if w != prev]
            if not nxt_list:
                return None
            prev, cur = cur, nxt_list[0]
        return order if len(order) >= min_cycle else None

    def ordered_nbrs(prev, cur):
        v_in = (_node_pos(G, cur) - _node_pos(G, prev)) if prev is not None else None
        norm_in = max(float(np.linalg.norm(v_in)), 1e-12) if v_in is not None else 1.0
        nbrs = [w for w in G.neighbors(cur) if w != prev]

        def score(w):
            edge = G[cur][w]
            elen = _edge_length(edge)
            sc = 1.0 if edge.get("same_color", False) else 0.0
            cos_a = 0.0
            if v_in is not None:
                v_out = _node_pos(G, w) - _node_pos(G, cur)
                cos_a = float(v_in @ v_out) / (norm_in * max(float(np.linalg.norm(v_out)), 1e-12))
            return (1.0 if elen > 10.5 else 0.0, -cos_a + 0.25 * sc, elen)

        return sorted(nbrs, key=score)

    def _cycle_score(cyc: list[int]) -> float:
        """Higher is better: rewards longer, smoother cycles with soft blue-yellow preference."""
        m = len(cyc)
        total_len = 0.0
        sc_len = 0.0
        sharp_pen = 0.0
        pts = np.array([_node_pos(G, u) for u in cyc], dtype=np.float64)
        for k in range(m):
            u, v = cyc[k], cyc[(k + 1) % m]
            if not G.has_edge(u, v):
                return -1e9
            edge = G[u][v]
            el = _edge_length(edge)
            total_len += el
            if edge.get("same_color", False):
                sc_len += el
            v1 = pts[k] - pts[(k - 1) % m]
            v2 = pts[(k + 1) % m] - pts[k]
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-9 and n2 > 1e-9:
                cos_t = float(np.clip((v1 @ v2) / (n1 * n2), -1.0, 1.0))
                if cos_t < -0.1:  # strongly penalize sharp >95 deg outward V-spikes
                    sharp_pen += (-0.1 - cos_t) * 16.0 + 5.0
                elif cos_t < 0.34:  # penalize ~70-95 deg staircase/box detours
                    sharp_pen += (0.34 - cos_t) * 8.0
        return total_len - sharp_pen - 0.15 * sc_len

    best_cycle = None
    best_score = -1e12

    for start in seed_starts:
        steps = 0
        steps_after_first = 0
        for first in ordered_nbrs(None, start):
            path = [start, first]
            visited = {start, first}
            stack = [(first, 0, ordered_nbrs(start, first))]
            while stack and steps < max_backtracks:
                steps += 1
                if best_cycle is not None:
                    steps_after_first += 1
                    if steps_after_first > 1200:
                        break
                cur, idx, cands = stack[-1]
                if start in cands and len(path) >= min_cycle:
                    sc = _cycle_score(path)
                    if sc > best_score:
                        best_score = sc
                        best_cycle = path.copy()
                    if len(path) >= int(0.92 * G.number_of_nodes()):
                        return best_cycle
                found_next = False
                while idx < len(cands):
                    nxt = cands[idx]
                    idx += 1
                    if nxt == start:
                        if len(path) >= min_cycle:
                            sc = _cycle_score(path)
                            if sc > best_score:
                                best_score = sc
                                best_cycle = path.copy()
                        continue
                    if nxt not in visited:
                        stack[-1] = (cur, idx, cands)
                        path.append(nxt)
                        visited.add(nxt)
                        stack.append((nxt, 0, ordered_nbrs(cur, nxt)))
                        found_next = True
                        break
                if not found_next:
                    stack.pop()
                    popped = path.pop()
                    visited.remove(popped)
            if best_cycle is not None and steps_after_first > 1200:
                break
        if best_cycle is not None:
            return best_cycle

    # Guaranteed fallback for biconnected graphs with many small bubbles where DFS hits
    # max_backtracks: remove a degree-2 seed node and find the shortest simple path a -> b.
    deg2 = [n for n in pool if G.degree(n) == 2]
    step_k = max(1, len(deg2) // 15)
    for s in deg2[::step_k]:
        a, b = list(G.neighbors(s))
        H = G.copy()
        H.remove_node(s)
        try:
            sp = nx.shortest_path(H, a, b, weight="weight")
        except nx.NetworkXNoPath:
            continue
        cyc = [s] + sp
        if len(cyc) >= min_cycle:
            sc = _cycle_score(cyc)
            if sc > best_score:
                best_score = sc
                best_cycle = cyc
    return best_cycle


def _longest_open_path(G: nx.Graph) -> list[int]:
    """Extract the main trunk (spurs pruned) of an acyclic / open component via 2-pass Dijkstra."""
    seed = next(iter(G.nodes()))
    d1 = nx.single_source_dijkstra_path_length(G, seed, weight="weight")
    end_a = max(d1, key=d1.get)
    d2, paths2 = nx.single_source_dijkstra(G, end_a, weight="weight")
    end_b = max(d2, key=d2.get)
    return list(paths2[end_b])


def _align_loop(coords: np.ndarray, start_xy: np.ndarray | None, heading: float | None, closed: bool) -> np.ndarray:
    """Rotate (if closed) and orient the ordered centerline to match start_pose."""
    if len(coords) < 2:
        return coords

    if closed and start_xy is not None:
        k0 = int(np.argmin(np.linalg.norm(coords - start_xy, axis=1)))
        coords = np.roll(coords, -k0, axis=0)

    if heading is not None:
        h_vec = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
        if closed:
            tangent = coords[1] - coords[-1] if len(coords) >= 3 else coords[1] - coords[0]
            if float(tangent @ h_vec) < 0.0:
                coords = np.vstack([coords[:1], coords[1:][::-1]])
        else:
            k_ref = 0 if start_xy is None else int(np.argmin(np.linalg.norm(coords - start_xy, axis=1)))
            i0 = max(0, k_ref - 1)
            i1 = min(len(coords) - 1, k_ref + 1)
            if float((coords[i1] - coords[i0]) @ h_vec) < 0.0:
                coords = coords[::-1].copy()
    elif not closed and start_xy is not None:
        if np.linalg.norm(coords[-1] - start_xy) < np.linalg.norm(coords[0] - start_xy):
            coords = coords[::-1].copy()

    return coords


def _prune_short_spurs(G: nx.Graph, max_spur_len: float = 12.0) -> nx.Graph:
    """Iteratively remove short dead-end leaf chains attached to junctions (deg >= 3)."""
    H = G.copy()
    while True:
        removed = False
        leaves = [n for n, d in H.degree() if d == 1]
        for leaf in leaves:
            if leaf not in H or H.degree(leaf) != 1:
                continue
            path = [leaf]
            length = 0.0
            prev, cur = None, leaf
            while H.degree(cur) <= 2:
                nbrs = [w for w in H.neighbors(cur) if w != prev]
                if not nbrs:
                    break
                nxt = nbrs[0]
                length += _edge_length(H[cur][nxt])
                path.append(nxt)
                prev, cur = cur, nxt
                if H.degree(cur) >= 3:
                    break
            # Only peel if this branch terminates at a junction (deg >= 3) and is short.
            if H.degree(path[-1]) >= 3 and length <= max_spur_len:
                H.remove_nodes_from(path[:-1])
                removed = True
        if not removed:
            break
    return H


def _stitch_open_endpoints(G: nx.Graph, max_bridge_gap: float) -> nx.Graph:
    """Bridge nearby degree-1 endpoints across missing-cone / hull Voronoi breaks."""
    H = _prune_short_spurs(G, max_spur_len=6.0)
    # Unroll dead-end ghost lollipops (<= 1 anchor to rest of graph) so tips become deg-1.
    for cyc in list(nx.cycle_basis(H)):
        if len(cyc) <= 26:
            perim = sum(
                _edge_length(H[cyc[k]][cyc[(k + 1) % len(cyc)]])
                for k in range(len(cyc))
                if H.has_edge(cyc[k], cyc[(k + 1) % len(cyc)])
            )
            if perim <= 48.0:
                cset = set(cyc)
                anchors = [u for u in cyc if any(w not in cset for w in H.neighbors(u))]
                if len(anchors) <= 1:
                    best_e = max(
                        (
                            (_edge_length(H[cyc[k]][cyc[(k + 1) % len(cyc)]]), cyc[k], cyc[(k + 1) % len(cyc)])
                            for k in range(len(cyc))
                            if H.has_edge(cyc[k], cyc[(k + 1) % len(cyc)])
                        ),
                        default=None,
                    )
                    if best_e is not None:
                        H.remove_edge(best_e[1], best_e[2])
    H = _prune_short_spurs(H, max_spur_len=5.5)
    comps = list(nx.connected_components(H))
    if comps and max(len(c) for c in comps) >= 20:
        for c in comps:
            if len(c) < 8:
                H.remove_nodes_from(c)
    ends = [n for n, d in H.degree() if d == 1]
    if len(ends) < 2:
        return H

    pos = {n: _node_pos(H, n) for n in ends}
    cands = []
    for i in range(len(ends)):
        u = ends[i]
        for j in range(i + 1, len(ends)):
            v = ends[j]
            dist = float(np.linalg.norm(pos[u] - pos[v]))
            if dist <= max_bridge_gap:
                cands.append((dist, u, v))
    cands.sort(key=lambda item: item[0])

    def _outward_corridor_tangent(end_node: int) -> np.ndarray | None:
        """Walk up to 4 hops (~6-8 m) back from a degree-1 endpoint for a smooth heading."""
        p_end = _node_pos(H, end_node)
        cur, prev = end_node, None
        acc = 0.0
        p_back = p_end
        for _ in range(5):
            nbrs = [w for w in H.neighbors(cur) if w != prev]
            if not nbrs:
                break
            nxt = nbrs[0]
            p_nxt = _node_pos(H, nxt)
            acc += float(np.linalg.norm(p_nxt - _node_pos(H, cur)))
            p_back = p_nxt
            prev, cur = cur, nxt
            if acc >= 6.0 or H.degree(cur) >= 3:
                break
        dv = p_end - p_back
        nd = float(np.linalg.norm(dv))
        return (dv / nd) if nd > 1e-9 else None

    def _add_hermite_bridge(u_node: int, v_node: int, bridge_dist: float) -> None:
        """Connect ``u_node -> v_node`` along a smooth heading-matched cubic Hermite curve."""
        pu, pv = _node_pos(H, u_node), _node_pos(H, v_node)
        if bridge_dist <= 5.5:
            H.add_edge(u_node, v_node, weight=bridge_dist * 2.0, length=bridge_dist, same_color=True)
            return

        tu = _outward_corridor_tangent(u_node)
        tv = _outward_corridor_tangent(v_node)
        du = (pv - pu) / max(bridge_dist, 1e-9)
        t_start = tu if tu is not None else du
        t_end = (-tv) if tv is not None else du

        n_seg = max(3, int(round(bridge_dist / 2.5)))
        ts = np.arange(1, n_seg, dtype=np.float64) / n_seg
        h00 = 2.0 * ts ** 3 - 3.0 * ts ** 2 + 1.0
        h10 = ts ** 3 - 2.0 * ts ** 2 + ts
        h01 = -2.0 * ts ** 3 + 3.0 * ts ** 2
        h11 = ts ** 3 - ts ** 2

        # Try full chord-scaled tangents first; damp if tangents would create a wild overshoot loop.
        pts = None
        for scale in (0.95, 0.55, 0.0):
            if scale == 0.0:
                pts = pu[None, :] * (1.0 - ts[:, None]) + pv[None, :] * ts[:, None]
                break
            cand_pts = (
                h00[:, None] * pu
                + h10[:, None] * (t_start * (scale * bridge_dist))
                + h01[:, None] * pv
                + h11[:, None] * (t_end * (scale * bridge_dist))
            )
            poly = np.vstack([pu, cand_pts, pv])
            arc_len = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
            if arc_len <= 1.55 * bridge_dist:
                pts = cand_pts
                break

        next_id = (max(H.nodes()) + 1) if H.number_of_nodes() else 0
        prev_n = u_node
        for pt in pts:
            nid = next_id
            next_id += 1
            H.add_node(nid, pos=pt.copy())
            seg_d = float(np.linalg.norm(pt - _node_pos(H, prev_n)))
            H.add_edge(prev_n, nid, weight=seg_d * 2.0, length=seg_d, same_color=True)
            prev_n = nid
        seg_d = float(np.linalg.norm(pv - _node_pos(H, prev_n)))
        H.add_edge(prev_n, v_node, weight=seg_d * 2.0, length=seg_d, same_color=True)

    total_nodes = H.number_of_nodes()
    used = set()
    for dist, u, v in cands:
        if u in used or v in used:
            continue
        # Don't close a tiny self-fragment or premature partial sub-tour (< 55% of corridor nodes).
        if nx.has_path(H, u, v):
            if nx.shortest_path_length(H, u, v) < 12:
                continue
            if total_nodes >= 30 and len(nx.node_connected_component(H, u)) < 0.55 * total_nodes:
                continue
        _add_hermite_bridge(u, v, dist)
        used.add(u)
        used.add(v)
    return H


def extract_loop(
    G: nx.Graph,
    start_pose=None,
    max_edge_len: float | None = 13.5,
    max_bridge_gap: float = 26.0,
) -> np.ndarray:
    """Extract an ordered [M, 2] centerline loop from the Voronoi ridge graph with spurs pruned.

    Parameters
    ----------
    G : networkx.Graph
        Output of ``build_graph(mid_edges, vor.vertices)`` with node ``pos`` and edge ``weight``.
    start_pose : None, (x, y), or (x, y, heading_rad), optional
        Vehicle / gate start pose used to choose the starting point and travel direction.
    max_edge_len : float or None, optional
        Drop exterior Voronoi ridges longer than this (m) before extracting the loop.
        Set to None to disable.
    max_bridge_gap : float, optional
        Maximum gap (m) across which open degree-1 track endpoints may be stitched when a
        ghost cone or infinite hull ridge breaks the main cycle. Set to 0 to disable.

    Returns
    -------
    loop : (M, 2) float64 array
        Ordered ``[x, y]`` points along the track centerline. If the graph contains a closed
        cycle, the loop is ordered around the cycle starting closest to ``start_pose`` (without
        duplicating the first point at the end). If the graph is broken (no 2-core cycle),
        returns the longest open trunk so ``is_loop_closed(loop)`` can trigger a retry.
    """
    start_xy, heading = _parse_start_pose(start_pose)
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return np.empty((0, 2), dtype=np.float64)

    work = G.copy()
    if max_edge_len is not None:
        long_edges = [
            (u, v) for u, v, d in work.edges(data=True) if _edge_length(d) > max_edge_len
        ]
        if long_edges and len(long_edges) < work.number_of_edges():
            work.remove_edges_from(long_edges)
            work.remove_nodes_from(list(nx.isolates(work)))

    if work.number_of_nodes() == 0 or work.number_of_edges() == 0:
        work = G.copy()

    def _try_core(graph: nx.Graph) -> np.ndarray | None:
        if graph.number_of_nodes() < 3:
            return None
        largest_raw = max(len(c) for c in nx.connected_components(graph))
        core = nx.k_core(graph, k=2)
        if core.number_of_nodes() < 3:
            return None
        largest_core = max(len(c) for c in nx.connected_components(core))
        if largest_core < 0.5 * largest_raw:
            return None
        comp_nodes = _select_component(core, start_xy)
        sub = _collapse_bubbles(core.subgraph(comp_nodes))
        if sub.number_of_nodes() < 3:
            return None
        min_req = max(4, int(0.45 * sub.number_of_nodes()))
        if graph.number_of_nodes() >= 40:
            min_req = max(min_req, int(0.32 * graph.number_of_nodes()))
        order = _walk_simple_cycle(sub, start_xy, min_cycle_override=min_req)
        if order is None:
            return None
        coords = np.array([_node_pos(graph, n) for n in order], dtype=np.float64)
        return _align_loop(coords, start_xy, heading, closed=True)

    loop = _try_core(work)
    if loop is not None:
        return loop

    # If the main track was broken by missing cones or an exterior ridge, stitch nearby open ends.
    if max_bridge_gap > 0:
        stitched = _stitch_open_endpoints(work, max_bridge_gap=max_bridge_gap)
        loop = _try_core(stitched)
        if loop is not None:
            return loop

    # Open / broken graph fallback: extract main trunk (spurs pruned).
    comp_nodes = _select_component(work, start_xy)
    order = _longest_open_path(work.subgraph(comp_nodes))
    coords = np.array([_node_pos(work, n) for n in order], dtype=np.float64)
    # If the main trunk covers the circuit and its two ends lie within max_bridge_gap, close it cleanly.
    if max_bridge_gap > 0 and len(coords) >= max(16, int(0.45 * len(comp_nodes))):
        if float(np.linalg.norm(coords[-1] - coords[0])) <= max_bridge_gap:
            return _align_loop(coords, start_xy, heading, closed=True)
    return _align_loop(coords, start_xy, heading, closed=False)


def is_loop_closed(loop: np.ndarray, max_gap: float | None = None) -> bool:
    """Step 7b: check whether the extracted centerline loop closes cleanly without huge internal jumps.

    Parameters
    ----------
    loop : (M, 2) float array
        Ordered centerline returned by ``extract_loop``.
    max_gap : float or None, optional
        Maximum allowed Euclidean distance (m) between ``loop[-1]`` and ``loop[0]``.
        Default (None) uses ``max(10.0, 4.0 * median_step)`` (up to ``26.5 m`` when bridged).

    Returns
    -------
    bool
        True if ``loop`` has at least 4 finite points, closes within ``max_gap``, and has
        no huge internal teleportation jump.
    """
    pts = np.asarray(loop, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4:
        return False
    if not np.isfinite(pts).all():
        return False

    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    close_dist = float(np.linalg.norm(pts[-1] - pts[0]))
    if max_gap is not None:
        if max_gap <= 0:
            raise ValueError("max_gap must be > 0")
        tol = float(max_gap)
        max_step_tol = max(28.0, 2.5 * tol)
    else:
        med = float(np.median(steps)) if len(steps) else 1.0
        tol = max(12.0, 4.0 * med)
        max_step_tol = max(28.0, 8.0 * med)

    return close_dist <= tol and float(steps.max()) <= max_step_tol
