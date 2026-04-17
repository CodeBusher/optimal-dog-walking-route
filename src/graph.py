from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from src.models import Edge, Node


class Graph:
    """Weighted directed graph stored as an adjacency list."""

    def __init__(self) -> None:
        self.nodes: dict[int, Node] = {}
        self.edges: list[Edge] = []
        self.adj: dict[int, list[Edge]] = defaultdict(list)

    def clear(self) -> None:
        """Reset all graph state."""
        self.nodes.clear()
        self.edges.clear()
        self.adj = defaultdict(list)

    def _rebuild_adjacency(self) -> None:
        """Rebuild the adjacency list from the edge collection."""
        self.adj = defaultdict(list)
        for edge in self.edges:
            self.adj[edge.from_id].append(edge)

    def _compute_final_weight(self, edge: Edge) -> None:
        """Recompute a single edge weight from the current destination node."""
        if edge.from_id not in self.nodes:
            raise ValueError(f"Source node {edge.from_id} does not exist.")
        if edge.to_id not in self.nodes:
            raise ValueError(f"Destination node {edge.to_id} does not exist.")
        dest_node = self.nodes[edge.to_id]
        edge.final_weight = edge.time_cost - edge.edge_reward - dest_node.reward

    def _recompute_all_edge_weights(self) -> None:
        """Recompute final weights for every edge."""
        for edge in self.edges:
            self._compute_final_weight(edge)

    def _find_edge(self, from_id: int, to_id: int) -> Edge:
        """Return the unique edge matching (from_id, to_id)."""
        for edge in self.edges:
            if edge.from_id == from_id and edge.to_id == to_id:
                return edge
        raise ValueError(f"Edge {from_id} -> {to_id} does not exist.")

    def _edge_exists(self, from_id: int, to_id: int, *, ignore: Edge | None = None) -> bool:
        """Check whether a directed edge already exists."""
        return any(
            edge is not ignore and edge.from_id == from_id and edge.to_id == to_id
            for edge in self.edges
        )

    def add_node(self, node: Node) -> None:
        """Register a location in the graph."""
        self.nodes[node.node_id] = node
        self._recompute_all_edge_weights()

    def add_edge(self, edge: Edge) -> None:
        """Add a directed, weighted connection."""
        self._compute_final_weight(edge)
        self.edges.append(edge)
        self.adj[edge.from_id].append(edge)

    def update_node(
        self,
        node_id: int,
        *,
        new_node_id: int | None = None,
        name: str | None = None,
        node_type: str | None = None,
        reward: float | None = None,
        x: float | None = None,
        y: float | None = None,
    ) -> Node:
        """Update a node and keep dependent graph state consistent."""
        if node_id not in self.nodes:
            raise ValueError(f"Node {node_id} does not exist.")

        node = self.nodes[node_id]
        target_node_id = node.node_id if new_node_id is None else new_node_id
        if target_node_id != node_id and target_node_id in self.nodes:
            raise ValueError(f"Node {target_node_id} already exists.")

        if target_node_id != node_id:
            del self.nodes[node_id]
            node.node_id = target_node_id
            self.nodes[target_node_id] = node
            for edge in self.edges:
                if edge.from_id == node_id:
                    edge.from_id = target_node_id
                if edge.to_id == node_id:
                    edge.to_id = target_node_id

        if name is not None:
            node.name = name
        if node_type is not None:
            node.node_type = node_type
        if reward is not None:
            node.reward = reward
        node.x = x
        node.y = y

        self._recompute_all_edge_weights()
        self._rebuild_adjacency()
        return node

    def update_edge(
        self,
        from_id: int,
        to_id: int,
        *,
        new_from_id: int | None = None,
        new_to_id: int | None = None,
        time_cost: float | None = None,
        edge_reward: float | None = None,
    ) -> Edge:
        """Update an edge and recompute graph state as needed."""
        edge = self._find_edge(from_id, to_id)

        target_from_id = edge.from_id if new_from_id is None else new_from_id
        target_to_id = edge.to_id if new_to_id is None else new_to_id

        if target_from_id not in self.nodes:
            raise ValueError(f"Source node {target_from_id} does not exist.")
        if target_to_id not in self.nodes:
            raise ValueError(f"Destination node {target_to_id} does not exist.")
        if self._edge_exists(target_from_id, target_to_id, ignore=edge):
            raise ValueError(
                f"Edge {target_from_id} -> {target_to_id} already exists."
            )

        edge.from_id = target_from_id
        edge.to_id = target_to_id
        if time_cost is not None:
            edge.time_cost = time_cost
        if edge_reward is not None:
            edge.edge_reward = edge_reward

        self._recompute_all_edge_weights()
        self._rebuild_adjacency()
        return edge

    def to_dict(self) -> dict[str, list[dict[str, int | float | str | None]]]:
        """Serialize the graph to the JSON schema used by the app."""
        nodes = [
            {
                "node_id": node.node_id,
                "name": node.name,
                "node_type": node.node_type,
                "reward": node.reward,
                "x": node.x,
                "y": node.y,
            }
            for node in sorted(self.nodes.values(), key=lambda item: item.node_id)
        ]
        edges = [
            {
                "from_id": edge.from_id,
                "to_id": edge.to_id,
                "time_cost": edge.time_cost,
                "edge_reward": edge.edge_reward,
            }
            for edge in sorted(self.edges, key=lambda item: (item.from_id, item.to_id))
        ]
        return {"nodes": nodes, "edges": edges}

    def save_to_json(self, filepath: str) -> Path:
        """Persist the graph to a JSON file and return the written path."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    def load_from_json(self, filepath: str) -> None:
        """Load graph from a JSON file.

        Expected schema::

            {
              "nodes": [{"node_id": 0, "name": "Home", "node_type": "home", "reward": 0}],
              "edges": [{"from_id": 0, "to_id": 1, "time_cost": 6.0, "edge_reward": 1.0}]
            }
        """
        self.clear()

        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)

        for n in data["nodes"]:
            self.add_node(Node(**n))

        for e in data["edges"]:
            self.add_edge(Edge(**e))

    def get_node_count(self) -> int:
        return len(self.nodes)

    def get_edge_count(self) -> int:
        return len(self.edges)
