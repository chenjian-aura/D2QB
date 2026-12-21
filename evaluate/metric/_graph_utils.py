from __future__ import annotations

import json
from pathlib import Path

import networkx as nx


def load_graph(graph_path: Path) -> nx.Graph:
    """Load graph JSON and return an undirected graph while preserving nodes/edge attrs."""
    with open(graph_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    directed_graph = nx.DiGraph()

    if isinstance(data, dict):
        for node in data.get("nodes", []):
            if not isinstance(node, dict):
                continue
            node_id = node.get("id")
            if node_id is None:
                continue
            attrs = {k: v for k, v in node.items() if k != "id"}
            directed_graph.add_node(node_id, **attrs)

        for edge in data.get("edges", []):
            if not isinstance(edge, dict):
                continue
            source = edge.get("source")
            target = edge.get("target")
            if source is None or target is None:
                continue
            attrs = {k: v for k, v in edge.items() if k not in {"source", "target"}}
            directed_graph.add_edge(source, target, **attrs)

    undirected_graph = nx.Graph()
    undirected_graph.add_nodes_from(directed_graph.nodes(data=True))

    for u, v, attrs in directed_graph.edges(data=True):
        if undirected_graph.has_edge(u, v):
            existing = undirected_graph[u][v]
            existing_weight = float(existing.get("weight", 0.0) or 0.0)
            new_weight = float(attrs.get("weight", 0.0) or 0.0)
            if new_weight > existing_weight:
                merged = dict(existing)
                merged.update(attrs)
                undirected_graph[u][v].update(merged)
        else:
            undirected_graph.add_edge(u, v, **dict(attrs))

    return undirected_graph
