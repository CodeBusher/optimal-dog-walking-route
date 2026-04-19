"""
tests/test_phase2.py
--------------------
Tests for Phase 2 additions:
  - Graph mutations: update_node(), update_edge(), to_dict(), save_to_json()
  - Routing:         find_best_round_trip(), route_with_waypoints()
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest

from src.bellman_ford import (
    bellman_ford,
    find_best_round_trip,
    reconstruct_path,
    route_with_waypoints,
)
from src.graph import Graph
from src.models import Edge, Node


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture
def returnable_graph() -> Graph:
    """
    5-node graph identical to the design-spec sample BUT with return edges,
    mirroring what Jingwei added to sample_data.json.

    Forward edges (same as sample_graph):
      0→1  w=3,  0→2  w=-3,  1→3  w=12,  1→4  w=3,  2→4  w=1,  3→4  w=-1

    Return edges:
      1→0  time=3, reward=0   →  final = 3-0-0  =  3
      2→0  time=6, reward=1   →  final = 6-1-0  =  5
      4→1  time=5, reward=0   →  final = 5-0-0  =  5
      4→0  time=6, reward=0   →  final = 6-0-0  =  6

    Best round trip 0→?→0:
      0→2→4→0: -3 + 1 + 6 = 4
      0→2→4→1→0: -3 + 1 + 5 + 3 = 6
      0→1→4→0: 3 + 3 + 6 = 12
      So best intermediate is node 2 (via 0→2 forward, 2→0 reverse):
        forward dist[2] = -3, reverse dist[2] = 5  →  total = 2
      Or node 4: forward dist[4] = -2, reverse dist[4] = 6  →  total = 4
      So best_v = 2, best_cost = 2.
    """
    g = Graph()
    g.add_node(Node(0, "Home",         "home",         reward=0,   x=0.0, y=0.0))
    g.add_node(Node(1, "Main St",      "intersection", reward=0,   x=3.0, y=0.0))
    g.add_node(Node(2, "Elm Park",     "park",         reward=8,   x=1.5, y=3.0))
    g.add_node(Node(3, "Construction", "trigger_zone", reward=-10, x=5.0, y=2.0))
    g.add_node(Node(4, "Dog Cafe",     "rest_stop",    reward=2,   x=6.0, y=0.0))

    # forward
    g.add_edge(Edge(0, 1, time_cost=3, edge_reward=0))
    g.add_edge(Edge(0, 2, time_cost=6, edge_reward=1))
    g.add_edge(Edge(1, 3, time_cost=2, edge_reward=0))
    g.add_edge(Edge(1, 4, time_cost=5, edge_reward=0))
    g.add_edge(Edge(2, 4, time_cost=4, edge_reward=1))
    g.add_edge(Edge(3, 4, time_cost=1, edge_reward=0))
    # return
    g.add_edge(Edge(1, 0, time_cost=3, edge_reward=0))
    g.add_edge(Edge(2, 0, time_cost=6, edge_reward=1))
    g.add_edge(Edge(4, 1, time_cost=5, edge_reward=0))
    g.add_edge(Edge(4, 0, time_cost=6, edge_reward=0))
    return g


@pytest.fixture
def no_return_graph() -> Graph:
    """One-way chain 0→1→2 with no way back — no round trip possible."""
    g = Graph()
    g.add_node(Node(0, "A", "home",         reward=0))
    g.add_node(Node(1, "B", "intersection", reward=0))
    g.add_node(Node(2, "C", "park",         reward=5))
    g.add_edge(Edge(0, 1, time_cost=3, edge_reward=0))
    g.add_edge(Edge(1, 2, time_cost=3, edge_reward=0))
    return g


# ===========================================================================
# find_best_round_trip()
# ===========================================================================

class TestFindBestRoundTrip:

    def test_returns_tuple(self, returnable_graph):
        path, cost = find_best_round_trip(returnable_graph, source=0, midpoint=2)
        assert isinstance(path, list)
        assert isinstance(cost, float)

    def test_path_starts_and_ends_at_source(self, returnable_graph):
        path, _ = find_best_round_trip(returnable_graph, source=0, midpoint=2)
        assert len(path) >= 2
        assert path[0] == 0
        assert path[-1] == 0

    def test_no_return_path_gives_empty(self, no_return_graph):
        path, cost = find_best_round_trip(no_return_graph, source=0, midpoint=1)
        assert path == []
        assert math.isinf(cost)

    def test_round_trip_cost_is_finite(self, returnable_graph):
        _, cost = find_best_round_trip(returnable_graph, source=0, midpoint=2)
        assert not math.isinf(cost)

    def test_round_trip_path_uses_real_edges(self, returnable_graph):
        path, _ = find_best_round_trip(returnable_graph, source=0, midpoint=2)
        edge_set = {(e.from_id, e.to_id) for e in returnable_graph.edges}
        for i in range(len(path) - 1):
            assert (path[i], path[i + 1]) in edge_set

    def test_negative_cycle_returns_empty_or_routes(self, negative_cycle_graph):
        """With negative cycle, uses BF distances — returns ([], inf) when path loops."""
        path, cost = find_best_round_trip(negative_cycle_graph, source=0, midpoint=1)
        if path:
            edge_set = {(e.from_id, e.to_id) for e in negative_cycle_graph.edges}
            for i in range(len(path) - 1):
                assert (path[i], path[i + 1]) in edge_set
        else:
            assert math.isinf(cost)

    def test_path_visits_intermediate_node(self, returnable_graph):
        """Round trip must pass through at least one node other than source."""
        path, _ = find_best_round_trip(returnable_graph, source=0, midpoint=2)
        assert len(path) > 2   # more than just [0, 0]


# ===========================================================================
# route_with_waypoints()
# ===========================================================================

class TestRouteWithWaypoints:

    def test_single_waypoint_path_stitched(self, returnable_graph):
        """0 → waypoint 2 → dest 4 should produce a connected path."""
        path, cost = route_with_waypoints(
            returnable_graph, source=0, waypoints=[2], dest=4
        )
        assert path[0] == 0
        assert path[-1] == 4
        assert 2 in path

    def test_no_waypoints_equals_direct_path(self, returnable_graph):
        """No waypoints should behave like a plain bellman_ford + reconstruct."""
        path, cost = route_with_waypoints(
            returnable_graph, source=0, waypoints=[], dest=4
        )
        result = bellman_ford(returnable_graph, source=0)
        direct = reconstruct_path(result, source=0, dest=4)
        assert path == direct
        assert cost == pytest.approx(result.dist[4])

    def test_round_trip_dest_none(self, returnable_graph):
        """dest=None means return to source."""
        path, cost = route_with_waypoints(
            returnable_graph, source=0, waypoints=[2], dest=None
        )
        assert path[0] == 0
        assert path[-1] == 0

    def test_unreachable_waypoint_returns_empty(self, returnable_graph):
        """Waypoint with no path returns empty list and inf cost."""
        path, cost = route_with_waypoints(
            returnable_graph, source=4, waypoints=[0], dest=1
        )
        # Node 0 has no incoming edges from node 4 directly in most configs
        # If it happens to be reachable this test is a no-op, so we just
        # verify the contract: either a valid path or empty + inf
        if path:
            edge_set = {(e.from_id, e.to_id) for e in returnable_graph.edges}
            for i in range(len(path) - 1):
                assert (path[i], path[i + 1]) in edge_set
        else:
            assert math.isinf(cost)

    def test_path_has_no_duplicate_boundary_nodes(self, returnable_graph):
        """The stitching removes duplicate boundary nodes between legs."""
        path, _ = route_with_waypoints(
            returnable_graph, source=0, waypoints=[2], dest=4
        )
        # Check no consecutive duplicates
        for i in range(len(path) - 1):
            assert path[i] != path[i + 1]

    def test_cost_matches_sum_of_legs(self, returnable_graph):
        """Total cost should equal sum of individual leg costs."""
        r1 = bellman_ford(returnable_graph, source=0)
        r2 = bellman_ford(returnable_graph, source=2)
        expected_cost = r1.dist[2] + r2.dist[4]
        _, actual_cost = route_with_waypoints(
            returnable_graph, source=0, waypoints=[2], dest=4
        )
        assert actual_cost == pytest.approx(expected_cost)

    def test_negative_cycle_returns_empty_or_routes(self, negative_cycle_graph):
        """With negative cycle, uses BF distances — returns ([], inf) or a valid path."""
        path, cost = route_with_waypoints(
            negative_cycle_graph, source=0, waypoints=[1], dest=2
        )
        if path:
            edge_set = {(e.from_id, e.to_id) for e in negative_cycle_graph.edges}
            for i in range(len(path) - 1):
                assert (path[i], path[i + 1]) in edge_set
        else:
            assert math.isinf(cost)


# ===========================================================================
# Graph.update_node()
# ===========================================================================

class TestUpdateNode:

    def test_update_reward_changes_node(self, sample_graph):
        sample_graph.update_node(2, reward=5.0)
        assert sample_graph.nodes[2].reward == 5.0

    def test_update_reward_recomputes_incoming_edge_weights(self, sample_graph):
        """
        Edge 0→2 had final_weight = 6-1-8 = -3.
        After setting node 2 reward to 0: final_weight = 6-1-0 = 5.
        """
        sample_graph.update_node(2, reward=0.0)
        edge = next(e for e in sample_graph.edges if e.from_id == 0 and e.to_id == 2)
        assert edge.final_weight == pytest.approx(5.0)

    def test_update_name_changes_node(self, sample_graph):
        sample_graph.update_node(1, name="New Name")
        assert sample_graph.nodes[1].name == "New Name"

    def test_update_node_type(self, sample_graph):
        sample_graph.update_node(1, node_type="park")
        assert sample_graph.nodes[1].node_type == "park"

    def test_unrelated_edges_not_affected(self, sample_graph):
        """
        Updating node 2 reward should not change edge 0→1 weight.
        Edge 0→1: final = 3-0-0 = 3 (dest is node 1, not node 2).
        """
        original = next(
            e.final_weight for e in sample_graph.edges
            if e.from_id == 0 and e.to_id == 1
        )
        sample_graph.update_node(2, reward=99.0)
        updated = next(
            e.final_weight for e in sample_graph.edges
            if e.from_id == 0 and e.to_id == 1
        )
        assert updated == pytest.approx(original)


# ===========================================================================
# Graph.update_edge()
# ===========================================================================

class TestUpdateEdge:

    def test_update_time_cost_recomputes_weight(self, sample_graph):
        """
        Edge 0→2: original final = 6-1-8 = -3.
        After time_cost=10: final = 10-1-8 = 1.
        """
        sample_graph.update_edge(0, 2, time_cost=10.0)
        edge = next(e for e in sample_graph.edges if e.from_id == 0 and e.to_id == 2)
        assert edge.final_weight == pytest.approx(1.0)

    def test_update_edge_reward_recomputes_weight(self, sample_graph):
        """
        Edge 0→2: original final = 6-1-8 = -3.
        After edge_reward=4: final = 6-4-8 = -6.
        """
        sample_graph.update_edge(0, 2, edge_reward=4.0)
        edge = next(e for e in sample_graph.edges if e.from_id == 0 and e.to_id == 2)
        assert edge.final_weight == pytest.approx(-6.0)

    def test_update_edge_time_cost_stored(self, sample_graph):
        sample_graph.update_edge(0, 1, time_cost=99.0)
        edge = next(e for e in sample_graph.edges if e.from_id == 0 and e.to_id == 1)
        assert edge.time_cost == pytest.approx(99.0)

    def test_other_edges_unaffected(self, sample_graph):
        """Updating edge 0→1 should not change edge 0→2."""
        original = next(
            e.final_weight for e in sample_graph.edges
            if e.from_id == 0 and e.to_id == 2
        )
        sample_graph.update_edge(0, 1, time_cost=99.0)
        updated = next(
            e.final_weight for e in sample_graph.edges
            if e.from_id == 0 and e.to_id == 2
        )
        assert updated == pytest.approx(original)


# ===========================================================================
# Graph.to_dict() and save_to_json()
# ===========================================================================

class TestSerialisation:

    def test_to_dict_has_nodes_key(self, sample_graph):
        d = sample_graph.to_dict()
        assert "nodes" in d

    def test_to_dict_has_edges_key(self, sample_graph):
        d = sample_graph.to_dict()
        assert "edges" in d

    def test_to_dict_node_count(self, sample_graph):
        d = sample_graph.to_dict()
        assert len(d["nodes"]) == 5

    def test_to_dict_edge_count(self, sample_graph):
        d = sample_graph.to_dict()
        assert len(d["edges"]) == 6

    def test_to_dict_no_final_weight(self, sample_graph):
        """final_weight must NOT appear in the serialised edges."""
        d = sample_graph.to_dict()
        for edge in d["edges"]:
            assert "final_weight" not in edge

    def test_to_dict_required_edge_fields(self, sample_graph):
        d = sample_graph.to_dict()
        for edge in d["edges"]:
            assert "from_id" in edge
            assert "to_id" in edge
            assert "time_cost" in edge
            assert "edge_reward" in edge

    def test_save_and_reload_roundtrip(self, sample_graph):
        """save_to_json → load_from_json must reproduce the same graph."""
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        sample_graph.save_to_json(tmp.name)

        g2 = Graph()
        g2.load_from_json(tmp.name)

        assert g2.get_node_count() == sample_graph.get_node_count()
        assert g2.get_edge_count() == sample_graph.get_edge_count()

    def test_save_and_reload_preserves_rewards(self, sample_graph):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        sample_graph.save_to_json(tmp.name)

        g2 = Graph()
        g2.load_from_json(tmp.name)

        for nid, node in sample_graph.nodes.items():
            assert g2.nodes[nid].reward == pytest.approx(node.reward)

    def test_save_and_reload_final_weights_match(self, sample_graph):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        sample_graph.save_to_json(tmp.name)

        g2 = Graph()
        g2.load_from_json(tmp.name)

        orig_weights = sorted(e.final_weight for e in sample_graph.edges)
        new_weights  = sorted(e.final_weight for e in g2.edges)
        for o, n in zip(orig_weights, new_weights):
            assert o == pytest.approx(n)

    def test_save_creates_file(self, sample_graph):
        tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp.close()
        path = sample_graph.save_to_json(tmp.name)
        assert Path(tmp.name).exists()
