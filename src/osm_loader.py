from __future__ import annotations

import math

import osmnx as ox
import pandas as pd

from src.graph import Graph
from src.models import Edge, Node

_WALK_SPEED_M_PER_MIN = 83.0

# Static highway type → edge_reward mapping
_HIGHWAY_EDGE_REWARD: dict[str, float] = {
    "footway": 2.0,
    "path": 2.0,
    "cycleway": 2.0,
    "pedestrian": 2.0,
    "steps": 1.0,
    "living_street": 0.0,
    "residential": 0.0,
    "unclassified": 0.0,
    "service": 0.0,
    "secondary": -1.0,
    "secondary_link": -1.0,
    "tertiary": -1.0,
    "tertiary_link": -1.0,
    "primary": -3.0,
    "primary_link": -3.0,
    "trunk": -3.0,
    "trunk_link": -3.0,
    "motorway": -3.0,
    "motorway_link": -3.0,
}

_HEAVY_TRAFFIC_HIGHWAY = {
    "primary", "primary_link",
    "trunk", "trunk_link",
    "motorway", "motorway_link",
}

# Static OSM tag → (node_type, reward) for POIs, ordered highest reward first
# so that if a node matches multiple rules, the best one wins.
_POI_RULES: list[tuple[str, str, str, float]] = [
    ("leisure", "dog_park", "park", 10.0),
    ("leisure", "park", "park", 8.0),
    ("amenity", "drinking_water", "rest_stop", 5.0),
    ("amenity", "cafe", "rest_stop", 3.0),
]

_POI_FETCH_TAGS: dict[str, list[str]] = {
    "leisure": ["dog_park", "park"],
    "amenity": ["cafe", "drinking_water"],
}


def geocode_address(address: str) -> tuple[float, float]:
    """Convert a plain-text address to (lat, lon)."""
    return ox.geocode(address)


def has_real_coordinates(graph: Graph) -> bool:
    """Return True if node coordinates look like real-world lat/lon values."""
    if not graph.nodes:
        return False
    for node in graph.nodes.values():
        if node.x is None or node.y is None:
            return False
        if not (-180.0 <= node.x <= 180.0 and -90.0 <= node.y <= 90.0):
            return False
        # Fictional sample data uses small integers (0–10 range).
        # Real coordinates have at least one axis outside that range.
        if abs(node.x) > 10.0 or abs(node.y) > 10.0:
            return True
    return False


def load_graph_from_osm(lat: float, lon: float, radius: int = 800) -> Graph:
    """Fetch a walking graph from OpenStreetMap and return our Graph object.

    Nothing is written to disk.  The graph covers a circle of *radius* metres
    centred on (*lat*, *lon*).  The full network is loaded so routing is always
    accurate; display filtering is handled separately in the UI layer.
    """
    ox_graph = ox.graph_from_point(
        (lat, lon), dist=radius, network_type="walk", simplify=True
    )
    nodes_gdf, edges_gdf = ox.graph_to_gdfs(ox_graph)

    # Pre-build osmid → list of adjacent street names (for intersection naming)
    node_street_names: dict[int, list[str]] = {osmid: [] for osmid in nodes_gdf.index}
    for (u, v, _), edge_row in edges_gdf.iterrows():
        raw = edge_row.get("name", None)
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            continue
        street = str(raw)
        for osmid in (u, v):
            if osmid in node_street_names and street not in node_street_names[osmid]:
                node_street_names[osmid].append(street)

    # Classify nodes that sit near a POI
    poi_overrides: dict[int, tuple[str, float]] = {}
    try:
        pois_gdf = ox.features_from_point((lat, lon), tags=_POI_FETCH_TAGS, dist=radius)
        if not pois_gdf.empty:
            for _, poi_row in pois_gdf.iterrows():
                classification = _classify_poi(poi_row)
                if classification is None:
                    continue
                node_type, reward = classification
                geom = poi_row.geometry
                centroid = geom.centroid if geom.geom_type != "Point" else geom
                nearest_osmid = ox.nearest_nodes(ox_graph, centroid.x, centroid.y)
                # Keep the highest-reward classification for each node
                if nearest_osmid not in poi_overrides or reward > poi_overrides[nearest_osmid][1]:
                    poi_overrides[nearest_osmid] = (node_type, reward)
    except Exception:
        pass

    # Classify nodes that are predominantly served by heavy-traffic roads
    node_highway_types: dict[int, list[str]] = {osmid: [] for osmid in nodes_gdf.index}
    for (u, v, _), edge_row in edges_gdf.iterrows():
        hw = _highway_str(edge_row)
        for osmid in (u, v):
            if osmid in node_highway_types:
                node_highway_types[osmid].append(hw)

    # Compute final classification for every node
    all_classifications: dict[int, tuple[str, float]] = {}
    for osmid in nodes_gdf.index:
        if osmid in poi_overrides:
            all_classifications[osmid] = poi_overrides[osmid]
        else:
            hw_types = node_highway_types.get(osmid, [])
            heavy_count = sum(1 for h in hw_types if h in _HEAVY_TRAFFIC_HIGHWAY)
            if hw_types and heavy_count / len(hw_types) >= 0.75:
                all_classifications[osmid] = ("trigger_zone", -10.0)
            else:
                all_classifications[osmid] = ("intersection", 0.0)

    # Build full Graph — all nodes and edges retained for accurate routing
    graph = Graph()
    node_id_map: dict[int, int] = {}  # osmid → sequential node_id
    type_counters: dict[str, int] = {}

    for seq_id, (osmid, node_row) in enumerate(nodes_gdf.iterrows()):
        node_type, reward = all_classifications[osmid]
        type_counters[node_type] = type_counters.get(node_type, 0) + 1
        name = _build_node_name(
            osmid, node_row, node_street_names, node_type, type_counters[node_type]
        )
        graph.add_node(Node(
            node_id=seq_id,
            name=name,
            node_type=node_type,
            reward=reward,
            x=float(node_row.geometry.x),
            y=float(node_row.geometry.y),
        ))
        node_id_map[osmid] = seq_id

    # Deduplicate parallel edges: keep the lowest time_cost for each (u, v) pair
    best_edges: dict[tuple[int, int], tuple[float, float]] = {}
    for (u, v, _), edge_row in edges_gdf.iterrows():
        if u not in node_id_map or v not in node_id_map:
            continue
        from_id = node_id_map[u]
        to_id = node_id_map[v]
        if from_id == to_id:
            continue

        raw_length = edge_row.get("length", 50.0)
        length = 50.0 if pd.isna(raw_length) else float(raw_length)
        time_cost = max(length / _WALK_SPEED_M_PER_MIN, 0.1)
        edge_reward = _HIGHWAY_EDGE_REWARD.get(_highway_str(edge_row), 0.0)

        key = (from_id, to_id)
        if key not in best_edges or time_cost < best_edges[key][0]:
            best_edges[key] = (time_cost, edge_reward)

    for (from_id, to_id), (time_cost, edge_reward) in best_edges.items():
        graph.add_edge(Edge(from_id, to_id, time_cost, edge_reward))

    return graph


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


_MAX_TRIGGER_ZONES = 5  # cap to avoid drowning the map in red nodes


def _select_nodes(
    nodes_gdf: pd.DataFrame,
    classifications: dict[int, tuple[str, float]],
    node_limit: int,
) -> list[int]:
    """Return at most *node_limit* osmids, prioritising non-intersection nodes.

    Selection order:
    1. Parks and rest stops (positive reward) — sorted by reward descending.
    2. Trigger zones — capped at _MAX_TRIGGER_ZONES, sorted by reward ascending
       (most penalising first, so walkers know where NOT to go).
    3. Remaining slots filled by intersections sorted by street_count descending.
    """
    park_osmids: list[tuple[float, int]] = []      # (-reward, osmid)
    trigger_osmids: list[tuple[float, int]] = []   # (reward, osmid)  ascending = worst first
    int_osmids: list[tuple[int, int]] = []         # (-street_count, osmid)

    for osmid in nodes_gdf.index:
        node_type, reward = classifications[osmid]
        if node_type == "intersection":
            street_count = int(nodes_gdf.loc[osmid].get("street_count", 1) or 1)
            int_osmids.append((-street_count, osmid))
        elif node_type == "trigger_zone":
            trigger_osmids.append((reward, osmid))
        else:
            park_osmids.append((-reward, osmid))

    park_osmids.sort()
    trigger_osmids.sort()
    int_osmids.sort()

    selected: list[int] = (
        [osmid for _, osmid in park_osmids]
        + [osmid for _, osmid in trigger_osmids[:_MAX_TRIGGER_ZONES]]
    )
    remaining = node_limit - len(selected)
    if remaining > 0:
        selected += [osmid for _, osmid in int_osmids[:remaining]]

    return selected


def _highway_str(edge_row: pd.Series) -> str:
    """Extract a single highway string from an edge row (value may be a list)."""
    raw = edge_row.get("highway", "")
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    return str(raw) if raw and not (isinstance(raw, float) and math.isnan(raw)) else ""


def _classify_poi(poi_row: pd.Series) -> tuple[str, float] | None:
    """Return (node_type, reward) for a POI row, or None if unrecognised."""
    for tag_key, tag_value, node_type, reward in _POI_RULES:
        val = poi_row.get(tag_key, None)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        if str(val) == tag_value:
            return node_type, reward
    return None


def _build_node_name(
    osmid: int,
    node_row: pd.Series,
    node_street_names: dict[int, list[str]],
    node_type: str,
    counter: int,
) -> str:
    """Build a human-readable name for a node."""
    name = node_row.get("name", None)
    if name and not (isinstance(name, float) and math.isnan(name)):
        return str(name)

    if node_type == "intersection":
        streets = node_street_names.get(osmid, [])
        if streets:
            return " & ".join(streets[:2])

    return f"{node_type.replace('_', ' ').title()} #{counter}"
