import json
from pathlib import Path
from typing import Dict, List, Union

import networkx as nx
from networkx.readwrite import json_graph
from tqdm import tqdm
import re

from .logger import log_step


def create_graph(all_notes: Dict[str, Dict[str, str]], file_name: str = "", process_dir: str = "process", verbose: bool = False) -> nx.Graph:
    """
    Build an undirected graph from notes:
    - root node as entry point
    - one Topic node per unique topic text (connected to root)
    - one Subtopic node per (topic, subtopic) (connected to Topic)
    - notes attached to Subtopic node

    Supported input:
    1) {chunk_id: [{"Topic":"", "SubTopic":"", "notes":""}, ...]}
    2) [{"Topic":"", "SubTopic":"", "notes":""}, ...]
    """
    graph = nx.Graph()

    root_id = "root"
    if root_id not in graph:
        graph.add_node(root_id, node_type="Root", name="Root")
        if file_name:
            log_step(file_name, "graph_generator", "root_created", process_dir=process_dir, verbose=verbose)

    subtopic_notes = {}

    for chunk_id in tqdm(all_notes.keys(), desc="adding nodes"):
        notes = all_notes[chunk_id]
        for note in notes:
            topic = note["Topic"]
            subtopic = note["Subtopic"]
            note_content = note["Note"]

            if not topic or not subtopic:
                continue

            if re.match(r"[（(]Cont\.[)）]$", subtopic):
                subtopic = re.sub(r" ?[（(]Cont\.[)）]$", "", subtopic)

            subtopic_key = f"{topic}::{subtopic}"
            if note_content:
                if subtopic_key not in subtopic_notes.keys():
                    subtopic_notes[subtopic_key] = []
                subtopic_notes[subtopic_key].append(note_content)

            topic_id = f"topic::{topic}"
            if topic_id not in graph:
                graph.add_node(topic_id, node_type="Topic", name=topic)
                graph.add_edge(root_id, topic_id)

            subtopic_id = f"subtopic::{topic}::{subtopic}"
            if subtopic_id not in graph:
                graph.add_node(
                    subtopic_id,
                    node_type="Subtopic",
                    name=subtopic,
                    topic=topic,
                    notes=[],
                )

            if not graph.has_edge(topic_id, subtopic_id):
                graph.add_edge(topic_id, subtopic_id)

        for subtopic_key, notes in subtopic_notes.items():
            subtopic_id = f"subtopic::{subtopic_key}"
            if subtopic_id in graph:
                graph.nodes[subtopic_id]["notes"] = notes

    return graph


def get_subtopic_notes(graph: nx.Graph, subtopic_name: str, topic_name: str = "") -> List[str]:
    """
    Get notes by subtopic display name.
    If topic_name is provided, only match within that topic.
    """
    if not subtopic_name:
        return []

    result: List[str] = []
    for _, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "Subtopic":
            continue
        if attrs.get("name") != subtopic_name:
            continue
        if topic_name and attrs.get("topic") != topic_name:
            continue
        result.extend(attrs.get("notes", []))

    return result


def save_graph(graph: Union[nx.DiGraph, nx.Graph, Dict], output_path: Path) -> None:
    """Save graph to JSON file. Supports networkx graph and plain dict."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(graph, (nx.DiGraph, nx.Graph)):
        data = json_graph.node_link_data(graph)
    else:
        data = graph

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_graph(graph_path: Path) -> nx.Graph:
    """Load graph JSON and return an undirected graph while preserving nodes/edge attrs."""
    with open(graph_path, "r") as f:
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
