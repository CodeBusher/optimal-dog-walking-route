from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.graph import Graph


@dataclass
class BellmanFordResult:
    source: int
    dist: dict[int, float] = field(default_factory=dict)
    predecessor: dict[int, int | None] = field(default_factory=dict)
    has_negative_cycle: bool = False


def bellman_ford(graph: Graph, source: int) -> BellmanFordResult:
    """Run Bellman-Ford from *source* using each edge's ``final_weight``.

    Returns a :class:`BellmanFordResult` with shortest distances,
    predecessor pointers, and a negative-cycle flag.
    """
    dist: dict[int, float] = {nid: math.inf for nid in graph.nodes}
    predecessor: dict[int, int | None] = {nid: None for nid in graph.nodes}
    dist[source] = 0.0

    num_nodes = graph.get_node_count()

    # Relax all edges |V| - 1 times
    for _ in range(num_nodes - 1):
        for edge in graph.edges:
            assert edge.final_weight is not None
            if dist[edge.from_id] + edge.final_weight < dist[edge.to_id]:
                dist[edge.to_id] = dist[edge.from_id] + edge.final_weight
                predecessor[edge.to_id] = edge.from_id

    # Check for negative-weight cycles (one more pass)
    has_negative_cycle = False
    for edge in graph.edges:
        assert edge.final_weight is not None
        if dist[edge.from_id] + edge.final_weight < dist[edge.to_id]:
            has_negative_cycle = True
            break

    return BellmanFordResult(
        source=source,
        dist=dist,
        predecessor=predecessor,
        has_negative_cycle=has_negative_cycle,
    )


def find_best_round_trip(
    graph: Graph, source: int
) -> tuple[list[int], float]:
    """Find the cheapest loop starting and ending at *source*.

    Runs Bellman-Ford twice — once on the forward graph, once on the
    reversed graph — then picks the intermediate node *v* (v ≠ source)
    that minimises dist_forward[v] + dist_reverse[v].

    Returns (path, total_cost).  path is empty if no loop exists.
    """
    forward = bellman_ford(graph, source)
    if forward.has_negative_cycle:
        raise ValueError("Negative cycle detected — round trip undefined.")

    reversed_graph = graph.build_reversed_graph()
    reverse = bellman_ford(reversed_graph, source)
    if reverse.has_negative_cycle:
        raise ValueError("Negative cycle detected — round trip undefined.")

    best_cost = math.inf
    best_v: int | None = None
    for v in graph.nodes:
        if v == source:
            continue
        if math.isinf(forward.dist[v]) or math.isinf(reverse.dist[v]):
            continue
        cost = forward.dist[v] + reverse.dist[v]
        if cost < best_cost:
            best_cost = cost
            best_v = v

    if best_v is None:
        return [], math.inf

    forward_path = reconstruct_path(forward, source, best_v)
    reverse_path = reconstruct_path(reverse, source, best_v)
    reverse_path.reverse()  # [best_v, ..., source] in original graph

    return forward_path + reverse_path[1:], best_cost


def route_with_waypoints(
    graph: Graph,
    source: int,
    waypoints: list[int],
    dest: int | None = None,
) -> tuple[list[int], float]:
    """Route from *source* through *waypoints* to *dest*.

    Pass dest=None for a round trip (last leg returns to *source*).
    Each leg is an independent Bellman-Ford run; paths are stitched
    together removing the duplicate boundary node between legs.

    Returns (full_path, total_cost).  path is empty if any leg is
    unreachable.
    """
    final_stop = source if dest is None else dest
    stops = [source] + waypoints + [final_stop]

    full_path: list[int] = []
    total_cost = 0.0

    for i in range(len(stops) - 1):
        leg_source = stops[i]
        leg_dest = stops[i + 1]

        result = bellman_ford(graph, leg_source)
        if result.has_negative_cycle:
            raise ValueError("Negative cycle detected.")

        if math.isinf(result.dist.get(leg_dest, math.inf)):
            return [], math.inf

        leg_path = reconstruct_path(result, leg_source, leg_dest)
        if not leg_path:
            return [], math.inf

        total_cost += result.dist[leg_dest]
        full_path = full_path + (leg_path if not full_path else leg_path[1:])

    return full_path, total_cost


def reconstruct_path(
    result: BellmanFordResult, source: int, dest: int
) -> list[int]:
    """Trace the predecessor map to build an ordered path ``[source, ..., dest]``.

    Returns an empty list if *dest* is unreachable.
    Raises :class:`ValueError` if a negative cycle was detected.
    """
    if result.has_negative_cycle:
        raise ValueError(
            "Negative cycle detected — shortest paths are undefined."
        )

    if math.isinf(result.dist.get(dest, math.inf)):
        return []

    path: list[int] = []
    current: int | None = dest
    while current is not None:
        path.append(current)
        if current == source:
            break
        current = result.predecessor.get(current)
    else:
        # source was never reached — dest is unreachable
        return []

    path.reverse()
    return path
