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
    graph: Graph, source: int, midpoint: int
) -> tuple[list[int], float]:
    """Find the cheapest loop source → midpoint → source.

    Runs Bellman-Ford twice on the original graph:
      1. From source to find the best path to midpoint.
      2. From midpoint to find the best path back to source.

    Returns (path, total_cost). path is empty if either leg is unreachable.
    Uses the distances from the |V|-1 relaxation passes even when a negative
    cycle is detected.
    """
    forward = bellman_ford(graph, source)
    forward_path = reconstruct_path(forward, source, midpoint)
    if not forward_path:
        return [], math.inf

    backward = bellman_ford(graph, midpoint)
    backward_path = reconstruct_path(backward, midpoint, source)
    if not backward_path:
        return [], math.inf

    total_cost = forward.dist[midpoint] + backward.dist[source]
    return forward_path + backward_path[1:], total_cost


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
    unreachable.  Uses BF distances even when a negative cycle is detected.
    """
    final_stop = source if dest is None else dest
    stops = [source] + waypoints + [final_stop]

    full_path: list[int] = []
    total_cost = 0.0

    for i in range(len(stops) - 1):
        leg_source = stops[i]
        leg_dest = stops[i + 1]

        result = bellman_ford(graph, leg_source)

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

    Returns an empty list if *dest* is unreachable or if following predecessors
    leads into a cycle (which can happen when a negative cycle corrupted the
    predecessor map).
    """
    if math.isinf(result.dist.get(dest, math.inf)):
        return []

    path: list[int] = []
    visited: set[int] = set()
    current: int | None = dest
    while current is not None:
        if current in visited:
            return []
        visited.add(current)
        path.append(current)
        if current == source:
            break
        current = result.predecessor.get(current)
    else:
        # source was never reached — dest is unreachable
        return []

    path.reverse()
    return path
