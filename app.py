from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st

from src.bellman_ford import bellman_ford, find_best_round_trip, reconstruct_path
from src.graph import Graph
from src.models import Edge, Node
from src.osm_loader import geocode_address, load_graph_from_osm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_DATA_PATH = Path("data/sample_data.json")
DEFAULT_SAVE_PATH = Path("data/edited_graph.json")
PATH_COLOR = "#F1C40F"

DEFAULT_NODE_COLOR = "#8E44AD"
DEFAULT_NODE_LABEL_PREFIX = "📍"

NODE_TYPE_COLORS: dict[str, str] = {
    "home": "#4A90D9",
    "park": "#27AE60",
    "intersection": "#95A5A6",
    "rest_stop": "#F39C12",
    "trigger_zone": "#E74C3C",
    "trail": "#2ECC71",
}

NODE_TYPE_LABELS: dict[str, str] = {
    "home": "🏠 Home",
    "park": "🌳 Park",
    "intersection": "🔀 Intersection",
    "rest_stop": "☕ Rest Stop",
    "trigger_zone": "⚠️ Trigger Zone",
    "trail": "🥾 Trail",
}


def _discover_sample_files() -> dict[str, Path]:
    """Scan data/ and data/sample_data/ for JSON files."""
    files: dict[str, Path] = {}
    if SAMPLE_DATA_PATH.exists():
        files[SAMPLE_DATA_PATH.stem] = SAMPLE_DATA_PATH
    for path in sorted(Path("data/sample_data").glob("*.json")):
        files[path.stem] = path
    return files


def _node_color(node_type: str) -> str:
    return NODE_TYPE_COLORS.get(node_type, DEFAULT_NODE_COLOR)


def _node_label(node_type: str) -> str:
    return NODE_TYPE_LABELS.get(
        node_type,
        f"{DEFAULT_NODE_LABEL_PREFIX} {node_type.replace('_', ' ').title()}",
    )


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------


def load_graph_from_dict(data: dict) -> Graph:
    """Build a Graph from parsed JSON data."""
    graph = Graph()
    for node_data in data["nodes"]:
        graph.add_node(Node(**node_data))
    for edge_data in data["edges"]:
        graph.add_edge(Edge(**edge_data))
    return graph


def _load_graph_into_session(
    graph: Graph,
    *,
    source_label: str,
    source_path: str | None,
) -> None:
    """Replace the current graph in session state."""
    st.session_state.graph = graph
    st.session_state.graph_source_label = source_label
    st.session_state.graph_source_path = source_path
    st.session_state.graph_dirty = False
    default_path = source_path or str(DEFAULT_SAVE_PATH)
    st.session_state.save_target_path = default_path
    st.session_state.status_message = ("success", f"Loaded {source_label}.")


def _parse_optional_float(raw_value: str, label: str) -> float | None:
    """Convert an optional text field into float or None."""
    value = raw_value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be blank or a valid number.") from exc


def _set_status(level: str, message: str) -> None:
    """Store a transient message for the next render."""
    st.session_state.status_message = (level, message)


def _render_status_message() -> None:
    """Render and clear any transient status message."""
    message = st.session_state.get("status_message")
    if not message:
        return

    level, text = message
    if level == "success":
        st.success(text)
    elif level == "error":
        st.error(text)
    else:
        st.info(text)
    st.session_state.status_message = None


def _to_nx(graph: Graph) -> nx.DiGraph:
    """Convert internal Graph to a networkx DiGraph for layout."""
    G = nx.DiGraph()
    for node_id in graph.nodes:
        G.add_node(node_id)
    for edge in graph.edges:
        G.add_edge(edge.from_id, edge.to_id)
    return G


def _path_edge_set(path: list[int] | None) -> set[tuple[int, int]]:
    """Return (from, to) pairs along a path."""
    if not path or len(path) < 2:
        return set()
    return {(path[i], path[i + 1]) for i in range(len(path) - 1)}


def _node_positions(
    graph: Graph, G: nx.DiGraph,
) -> dict[int, tuple[float, float]]:
    """Use node x,y coordinates when every node has them, else spring layout."""
    if all(node.x is not None and node.y is not None for node in graph.nodes.values()):
        return {node_id: (node.x, node.y) for node_id, node in graph.nodes.items()}
    return nx.spring_layout(G, seed=42, k=2.5)


def _collect_path_edges(graph: Graph, path: list[int]) -> list[Edge]:
    """Return the ordered list of Edge objects along *path*."""
    edges: list[Edge] = []
    for i in range(len(path) - 1):
        edge = next(
            item for item in graph.edges
            if item.from_id == path[i] and item.to_id == path[i + 1]
        )
        edges.append(edge)
    return edges


def _node_rows(graph: Graph) -> list[dict[str, int | float | str | None]]:
    """Tabular representation of nodes."""
    return [
        {
            "ID": node_id,
            "Name": node.name,
            "Type": node.node_type,
            "Reward": node.reward,
            "x": node.x,
            "y": node.y,
        }
        for node_id, node in sorted(graph.nodes.items())
    ]


def _edge_rows(graph: Graph) -> list[dict[str, int | float | str | None]]:
    """Tabular representation of edges."""
    return [
        {
            "From ID": edge.from_id,
            "From": graph.nodes[edge.from_id].name,
            "To ID": edge.to_id,
            "To": graph.nodes[edge.to_id].name,
            "Time Cost": edge.time_cost,
            "Edge Reward": edge.edge_reward,
            "Final Weight": edge.final_weight,
        }
        for edge in sorted(graph.edges, key=lambda item: (item.from_id, item.to_id))
    ]


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def create_graph_figure(
    graph: Graph,
    path: list[int] | None = None,
) -> plt.Figure:
    """Render the graph with the optimal path highlighted in gold."""
    G = _to_nx(graph)
    pos = _node_positions(graph, G)

    path_edges = _path_edge_set(path)
    path_nodes = set(path) if path else set()
    other_edges = [edge for edge in G.edges() if edge not in path_edges]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    node_size = 600

    if other_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=other_edges, ax=ax,
            edge_color="#666666", width=1.5, arrows=True,
            arrowsize=20, arrowstyle="-|>",
            node_size=node_size, alpha=0.4,
        )

    if path_edges:
        nx.draw_networkx_edges(
            G, pos, edgelist=list(path_edges), ax=ax,
            edge_color=PATH_COLOR, width=3.5, arrows=True,
            arrowsize=25, arrowstyle="-|>",
            node_size=node_size,
        )

    node_list = list(G.nodes())
    colors = [_node_color(graph.nodes[node_id].node_type) for node_id in node_list]
    border_colors = [
        PATH_COLOR if node_id in path_nodes else "#2C3E50"
        for node_id in node_list
    ]
    linewidths = [3.0 if node_id in path_nodes else 1.5 for node_id in node_list]

    nx.draw_networkx_nodes(
        G, pos, nodelist=node_list, ax=ax,
        node_color=colors, node_size=node_size,
        edgecolors=border_colors, linewidths=linewidths,
    )

    y_values = [value[1] for value in pos.values()]
    label_offset = (max(y_values) - min(y_values)) * 0.08 if len(y_values) > 1 else 0.12
    label_pos = {key: (value[0], value[1] + label_offset) for key, value in pos.items()}
    labels = {node_id: node.name for node_id, node in graph.nodes.items()}
    nx.draw_networkx_labels(
        G, label_pos, labels=labels, ax=ax,
        font_size=9, font_weight="bold", font_color="white",
        bbox=dict(
            boxstyle="round,pad=0.3", facecolor="#333333",
            edgecolor="none", alpha=0.7,
        ),
    )

    edge_labels = {
        (edge.from_id, edge.to_id): f"{edge.final_weight:+.1f}"
        for edge in graph.edges
    }
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, ax=ax,
        font_size=7, font_color="#CCCCCC",
        bbox=dict(
            boxstyle="round,pad=0.2", facecolor="#222222",
            edgecolor="none", alpha=0.8,
        ),
    )

    ax.set_axis_off()
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------


def _render_step_breakdown(graph: Graph, edges_list: list[Edge]) -> None:
    """Render the step-by-step expanders for a route."""
    for index, edge in enumerate(edges_list):
        from_node = graph.nodes[edge.from_id]
        to_node = graph.nodes[edge.to_id]
        with st.expander(
            f"Step {index + 1}: {from_node.name} → {to_node.name}  "
            f"(weight {edge.final_weight:+.1f})",
            expanded=True,
        ):
            col1, col2, col3 = st.columns(3)
            col1.metric("Travel Time", f"{edge.time_cost:.1f} min")
            col2.metric("Edge Reward", f"{edge.edge_reward:+.1f}")
            col3.metric("Dest. Reward", f"{to_node.reward:+.1f}")
            st.caption(
                f"Weight = {edge.time_cost:.1f} − {edge.edge_reward:.1f} "
                f"− ({to_node.reward:+.1f}) = {edge.final_weight:+.1f}"
            )


def _render_graph_tables(graph: Graph) -> None:
    """Render node and edge data tables."""
    with st.expander("All Nodes", expanded=True):
        st.dataframe(_node_rows(graph), width="stretch", hide_index=True)

    with st.expander("All Edges", expanded=True):
        st.dataframe(_edge_rows(graph), width="stretch", hide_index=True)


def _render_edit_page(graph: Graph) -> None:
    """Render the graph editing page."""
    st.title("✏️ Edit Graph Data")
    st.caption(
        "Update nodes and edges from the UI. Graph recalculation and JSON "
        "persistence are handled by the backend graph model."
    )

    meta_col1, meta_col2, meta_col3 = st.columns(3)
    meta_col1.metric("Nodes", str(graph.get_node_count()))
    meta_col2.metric("Edges", str(graph.get_edge_count()))
    meta_col3.metric(
        "Status",
        "Unsaved Changes" if st.session_state.graph_dirty else "Saved / Loaded",
    )

    edit_col1, edit_col2 = st.columns(2)
    node_ids = sorted(graph.nodes.keys())

    with edit_col1:
        st.subheader("Update Node")
        selected_node_id = st.selectbox(
            "Node to edit",
            node_ids,
            format_func=lambda node_id: (
                f"{node_id}: {graph.nodes[node_id].name} "
                f"({graph.nodes[node_id].node_type})"
            ),
            key="edit_node_id",
        )
        node = graph.nodes[selected_node_id]
        node_type_options = list(NODE_TYPE_LABELS.keys())
        if node.node_type not in node_type_options:
            node_type_options.append(node.node_type)

        with st.form("update_node_form"):
            new_node_id = st.number_input(
                "Node ID",
                min_value=0,
                value=int(node.node_id),
                step=1,
            )
            name = st.text_input("Name", value=node.name)
            node_type = st.selectbox(
                "Type",
                options=node_type_options,
                index=node_type_options.index(node.node_type),
                format_func=lambda value: _node_label(value),
            )
            reward = st.number_input("Reward", value=float(node.reward), step=1.0)
            x_value = st.text_input("x coordinate", value="" if node.x is None else str(node.x))
            y_value = st.text_input("y coordinate", value="" if node.y is None else str(node.y))
            node_submitted = st.form_submit_button(
                "Update node",
                use_container_width=True,
            )

        if node_submitted:
            try:
                graph.update_node(
                    selected_node_id,
                    new_node_id=None if int(new_node_id) == selected_node_id else int(new_node_id),
                    name=name.strip(),
                    node_type=node_type,
                    reward=float(reward),
                    x=_parse_optional_float(x_value, "x coordinate"),
                    y=_parse_optional_float(y_value, "y coordinate"),
                )
                st.session_state.graph_dirty = True
                _set_status("success", f"Updated node {selected_node_id}.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    with edit_col2:
        st.subheader("Update Edge")
        edge_options = [(edge.from_id, edge.to_id) for edge in graph.edges]
        selected_edge = st.selectbox(
            "Edge to edit",
            edge_options,
            format_func=lambda pair: (
                f"{pair[0]} ({graph.nodes[pair[0]].name}) → "
                f"{pair[1]} ({graph.nodes[pair[1]].name})"
            ),
            key="edit_edge_pair",
        )
        edge = next(
            item for item in graph.edges
            if item.from_id == selected_edge[0] and item.to_id == selected_edge[1]
        )

        with st.form("update_edge_form"):
            new_from_id = st.selectbox(
                "From node",
                node_ids,
                index=node_ids.index(edge.from_id),
                format_func=lambda node_id: f"{node_id}: {graph.nodes[node_id].name}",
            )
            new_to_id = st.selectbox(
                "To node",
                node_ids,
                index=node_ids.index(edge.to_id),
                format_func=lambda node_id: f"{node_id}: {graph.nodes[node_id].name}",
            )
            time_cost = st.number_input("Time Cost", value=float(edge.time_cost), step=0.5)
            edge_reward = st.number_input("Edge Reward", value=float(edge.edge_reward), step=0.5)
            edge_submitted = st.form_submit_button(
                "Update edge",
                use_container_width=True,
            )

        if edge_submitted:
            try:
                graph.update_edge(
                    selected_edge[0],
                    selected_edge[1],
                    new_from_id=int(new_from_id),
                    new_to_id=int(new_to_id),
                    time_cost=float(time_cost),
                    edge_reward=float(edge_reward),
                )
                st.session_state.graph_dirty = True
                _set_status(
                    "success",
                    f"Updated edge {selected_edge[0]} → {selected_edge[1]}.",
                )
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    st.markdown("---")
    st.subheader("Save Graph")
    save_path = st.text_input(
        "Output path",
        key="save_target_path",
        help="Local path where the edited graph JSON should be written.",
    )
    if st.button("Save graph to JSON", use_container_width=True):
        if not save_path.strip():
            st.error("Provide an output path before saving.")
        else:
            saved_path = graph.save_to_json(save_path.strip())
            st.session_state.graph_dirty = False
            st.session_state.graph_source_path = str(saved_path)
            st.session_state.graph_source_label = saved_path.name
            _set_status("success", f"Saved graph to {saved_path}.")
            st.rerun()

    st.markdown("---")
    st.subheader("Graph Preview")
    preview_figure = create_graph_figure(graph)
    st.pyplot(preview_figure, width="stretch")
    plt.close(preview_figure)

    st.markdown("---")
    _render_graph_tables(graph)


def _render_route_page(
    graph: Graph,
    source_id: int | None,
    dest_id: int | None,
    round_trip: bool = False,
    midpoint_id: int | None = None,
) -> None:
    """Render the route planning page."""
    st.title("🐕 Optimal Dog Walking Route")
    st.caption(
        "Find the most rewarding path for your dog walk — balancing travel time "
        "with parks, trails, and rest stops while avoiding trigger zones."
    )

    if source_id is None:
        st.info("Choose a start location from the sidebar.")
        return
    if round_trip and midpoint_id is None:
        st.info("Choose a midpoint from the sidebar.")
        return
    if not round_trip and dest_id is None:
        st.info("Choose a destination from the sidebar.")
        return

    # Compute path
    path: list[int] = []
    total_cost: float = math.inf
    result = None

    try:
        if round_trip:
            path, total_cost = find_best_round_trip(graph, source_id, midpoint_id)
        else:
            result = bellman_ford(graph, source_id)
            if result.has_negative_cycle:
                st.error("Negative cycle detected — shortest paths are undefined.")
                figure = create_graph_figure(graph)
                st.pyplot(figure, width="stretch")
                plt.close(figure)
                return
            path = reconstruct_path(result, source_id, dest_id)
            total_cost = result.dist.get(dest_id, math.inf)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.subheader("Route Map")
    figure = create_graph_figure(graph, path or None)
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    st.markdown("---")

    # All-destinations table — only for point-to-point
    if result is not None:
        st.subheader("All Destinations from " + graph.nodes[source_id].name)
        destination_rows = []
        for node_id, node in graph.nodes.items():
            if node_id == source_id:
                continue
            distance = result.dist.get(node_id, math.inf)
            reachable = not math.isinf(distance)
            destination_rows.append(
                {
                    "Destination": node.name,
                    "Type": node.node_type,
                    "Optimal Cost": f"{distance:+.1f}" if reachable else "—",
                    "Reachable": "✓" if reachable else "✗",
                }
            )
        destination_rows.sort(
            key=lambda row: (
                float(row["Optimal Cost"]) if row["Reachable"] == "✓" else float("inf")
            )
        )
        st.dataframe(destination_rows, width="stretch", hide_index=True)
        st.markdown("---")

    if not path or math.isinf(total_cost):
        if round_trip:
            st.warning(
                f"No round-trip found from **{graph.nodes[source_id].name}** "
                f"via **{graph.nodes[midpoint_id].name}** back home. "
                "Check that return edges exist in the graph."
            )
        else:
            st.warning(
                f"No reachable path from **{graph.nodes[source_id].name}** "
                f"to **{graph.nodes[dest_id].name}**."
            )
    else:
        st.subheader("Route Details")
        output_edges = _collect_path_edges(graph, path)
        output_time = sum(edge.time_cost for edge in output_edges)
        output_rewards = output_time - total_cost

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Cost", f"{total_cost:+.1f}")
        col2.metric("Walking Time", f"{output_time:.0f} min")
        col3.metric("Rewards Earned", f"{output_rewards:+.1f}")
        col4.metric("Stops", str(len(path)))

        if round_trip and path[0] == path[-1]:
            st.success(f"Round trip confirmed — starts and ends at **{graph.nodes[path[0]].name}**.")

        st.markdown(
            "**Optimal Path:** "
            + " → ".join(f"**{graph.nodes[node_id].name}**" for node_id in path)
        )
        st.markdown("**Step-by-Step Breakdown:**")
        _render_step_breakdown(graph, output_edges)

    st.markdown("---")
    _render_graph_tables(graph)


# ---------------------------------------------------------------------------
# Page config & session state
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Optimal Dog Walking Route",
    page_icon="🐕",
    layout="wide",
)

if "graph" not in st.session_state:
    st.session_state.graph = None
if "graph_source_label" not in st.session_state:
    st.session_state.graph_source_label = None
if "graph_source_path" not in st.session_state:
    st.session_state.graph_source_path = None
if "graph_dirty" not in st.session_state:
    st.session_state.graph_dirty = False
if "save_target_path" not in st.session_state:
    st.session_state.save_target_path = str(DEFAULT_SAVE_PATH)
if "status_message" not in st.session_state:
    st.session_state.status_message = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

source_id: int | None = None
dest_id: int | None = None
midpoint_id: int | None = None
round_trip: bool = False
sample_files = _discover_sample_files()

with st.sidebar:
    st.title("🐕 Route Planner")
    st.markdown("---")

    mode = st.radio(
        "Mode",
        ["Route Planner", "Edit Data"],
        help="Switch between route analysis and graph editing.",
    )

    st.markdown("---")
    st.subheader("Graph Data")
    data_source = st.radio(
        "Data source",
        ["Sample data", "Upload JSON", "Real-time (OSM)"],
        label_visibility="collapsed",
    )

    if data_source == "Sample data":
        if not sample_files:
            st.error("No sample data files found in data/.")
        else:
            sample_names = list(sample_files.keys())
            selected_sample = st.selectbox(
                "Choose dataset",
                sample_names,
                key="selected_sample_name",
            )
            if st.button("Load selected dataset", use_container_width=True):
                selected_path = sample_files[selected_sample]
                graph = Graph()
                graph.load_from_json(str(selected_path))
                _load_graph_into_session(
                    graph,
                    source_label=selected_path.name,
                    source_path=str(selected_path),
                )
                st.rerun()
    elif data_source == "Upload JSON":
        uploaded_file = st.file_uploader("Upload a JSON file", type=["json"])
        if st.button("Load uploaded JSON", use_container_width=True):
            if uploaded_file is None:
                st.error("Choose a JSON file before loading.")
            else:
                try:
                    uploaded_data = json.load(uploaded_file)
                    graph = load_graph_from_dict(uploaded_data)
                    _load_graph_into_session(
                        graph,
                        source_label=uploaded_file.name,
                        source_path=None,
                    )
                    st.rerun()
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    st.error(f"Invalid JSON: {exc}")
    else:
        address = st.text_input(
            "Address",
            placeholder="e.g. Boston Common, Boston, MA",
            key="osm_address",
        )
        radius = st.slider(
            "Search radius (m)", min_value=200, max_value=2000,
            value=800, step=100, key="osm_radius",
        )
        if st.button("Fetch from OpenStreetMap", use_container_width=True):
            if not address.strip():
                st.error("Enter an address before fetching.")
            else:
                with st.spinner("Fetching real-time data from OpenStreetMap…"):
                    try:
                        lat, lon = geocode_address(address.strip())
                        osm_graph = load_graph_from_osm(lat, lon, radius=radius)
                        _load_graph_into_session(
                            osm_graph,
                            source_label=f"OSM: {address.strip()}",
                            source_path=None,
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to fetch OSM data: {exc}")

    if st.session_state.graph is not None:
        loaded_graph = st.session_state.graph
        dirty_suffix = " • unsaved edits" if st.session_state.graph_dirty else ""
        st.success(
            f"Loaded {loaded_graph.get_node_count()} nodes, "
            f"{loaded_graph.get_edge_count()} edges{dirty_suffix}"
        )
        if st.session_state.graph_source_label:
            st.caption(f"Source: {st.session_state.graph_source_label}")

    if mode == "Route Planner" and st.session_state.graph is not None:
        st.markdown("---")
        st.subheader("Route Selection")
        route_graph = st.session_state.graph
        route_node_ids = sorted(route_graph.nodes.keys())
        source_id = st.selectbox(
            "Start location",
            route_node_ids,
            format_func=lambda node_id: (
                f"{route_graph.nodes[node_id].name} "
                f"({route_graph.nodes[node_id].node_type})"
            ),
            key="route_source_id",
        )

        round_trip = st.checkbox("Round Trip", key="round_trip_mode")

        if round_trip:
            midpoint_options = [nid for nid in route_node_ids if nid != source_id]
            midpoint_id = st.selectbox(
                "Midpoint (must-visit)",
                midpoint_options,
                format_func=lambda node_id: (
                    f"{route_graph.nodes[node_id].name} "
                    f"({route_graph.nodes[node_id].node_type})"
                ),
                key="route_midpoint_id",
            )
        else:
            default_dest_index = len(route_node_ids) - 1 if route_node_ids else 0
            dest_id = st.selectbox(
                "Destination",
                route_node_ids,
                format_func=lambda node_id: (
                    f"{route_graph.nodes[node_id].name} "
                    f"({route_graph.nodes[node_id].node_type})"
                ),
                index=default_dest_index,
                key="route_dest_id",
            )

    st.markdown("---")
    st.subheader("Legend")
    seen_types: set[str] = set()
    if st.session_state.graph is not None:
        seen_types = {node.node_type for node in st.session_state.graph.nodes.values()}
    all_types = list(NODE_TYPE_LABELS.keys()) + sorted(seen_types - NODE_TYPE_LABELS.keys())
    for node_type in all_types:
        if node_type not in seen_types and st.session_state.graph is not None:
            continue
        st.markdown(
            f'<span style="color:{_node_color(node_type)}; font-size:16px;">●</span> '
            f'{_node_label(node_type)}',
            unsafe_allow_html=True,
        )
    st.markdown("---")
    st.caption("**Path Colors**")
    st.markdown(
        f'<span style="color:{PATH_COLOR}; font-weight:bold;">━━</span> Optimal path',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

_render_status_message()

if st.session_state.graph is None:
    st.title("🐕 Optimal Dog Walking Route")
    st.caption(
        "Load a graph dataset from the sidebar, then switch between route "
        "analysis and data editing."
    )
    st.info("👈 Load graph data from the sidebar to get started.")
    st.stop()

current_graph = st.session_state.graph

if mode == "Edit Data":
    _render_edit_page(current_graph)
else:
    _render_route_page(current_graph, source_id, dest_id, round_trip=round_trip, midpoint_id=midpoint_id)
