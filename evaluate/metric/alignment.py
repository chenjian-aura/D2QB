from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import networkx as nx

from ._graph_utils import load_graph

from .utils import expand_pair_records, load_json_file, pairs_path_for, save_json


@dataclass
class AlignmentContext:
    llm_to_human: Dict[str, str]
    human_to_llm: Dict[str, str]
    human_id_to_name: Dict[str, str]
    human_name_to_id: Dict[str, str]
    llm_id_to_name: Dict[str, str]
    mapping_results: List[Dict]
    edge_mapping_results: List[Dict]

    def to_dict(self) -> Dict:
        return {
            "llm_to_human": self.llm_to_human,
            "human_to_llm": self.human_to_llm,
            "human_id_to_name": self.human_id_to_name,
            "human_name_to_id": self.human_name_to_id,
            "llm_id_to_name": self.llm_id_to_name,
            "mapping_results": self.mapping_results,
            "edge_mapping_results": self.edge_mapping_results,
        }


def _normalize(value: str) -> str:
    return str(value if value else "").strip()


def _node_type(attrs: Dict) -> str:
    return _normalize(attrs.get("node_type", "")).lower()


def _is_subtopic(attrs: Dict) -> bool:
    return _node_type(attrs) == "subtopic"


def _is_root(attrs: Dict) -> bool:
    return _node_type(attrs) == "root"


def _node_importance(attrs: Dict) -> float:
    value = attrs.get("softmax_importance", attrs.get("importance", 0.0) if attrs.get("importance", 0.0) else 0.0)
    try:
        return float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0


def _node_lookups(graph: nx.Graph) -> Tuple[Dict[str, str], Dict[str, str]]:
    id_to_name: Dict[str, str] = {}
    name_to_id: Dict[str, str] = {}
    for node_id, attrs in graph.nodes(data=True):
        node_id = str(node_id)
        node_name = _normalize(attrs.get("name", ""))
        id_to_name[node_id] = node_name if node_name else node_id
        if node_name and node_name not in name_to_id:
            name_to_id[node_name] = node_id
    return id_to_name, name_to_id


def _safe_list(value) -> List:
    return list(value) if isinstance(value, list) else []


def _pair_endpoint(pair: Dict, primary_key: str, fallback_key: str) -> str:
    return _normalize(pair.get(primary_key) if pair.get(primary_key) else pair.get(fallback_key) if pair.get(fallback_key) else "")


def _pair_human_id(value: str, alignment: AlignmentContext) -> str:
    normalized = _normalize(value)
    if not normalized:
        return ""
    if normalized in alignment.human_id_to_name:
        return normalized
    mapped = alignment.llm_to_human.get(normalized, "")
    if mapped and mapped in alignment.human_id_to_name:
        return mapped
    return ""


def _pair_name(node_id: str, alignment: AlignmentContext) -> str:
    return alignment.human_id_to_name.get(node_id, node_id)


def _normalize_pair(left: str, right: str) -> Tuple[str, str]:
    return tuple(sorted((_normalize(left), _normalize(right))))


def alignment_context_from_dict(data: Dict) -> AlignmentContext:
    data = data if isinstance(data, dict) else {}
    return AlignmentContext(
        llm_to_human=dict(_safe_list(data.get("llm_to_human", {})) if isinstance(data.get("llm_to_human", {}), list) else data.get("llm_to_human", {}) or {}),
        human_to_llm=dict(_safe_list(data.get("human_to_llm", {})) if isinstance(data.get("human_to_llm", {}), list) else data.get("human_to_llm", {}) or {}),
        human_id_to_name=dict(data.get("human_id_to_name", {}) or {}),
        human_name_to_id=dict(data.get("human_name_to_id", {}) or {}),
        llm_id_to_name=dict(data.get("llm_id_to_name", {}) or {}),
        mapping_results=_safe_list(data.get("mapping_results", [])),
        edge_mapping_results=_safe_list(data.get("edge_mapping_results", [])),
    )


def build_alignment_context_from_detail(detail: Dict, human_graph: nx.Graph, llm_graph: nx.Graph) -> AlignmentContext:
    mapping_results = _safe_list(detail.get("mapping_results", []))
    edge_mapping_results = _safe_list(detail.get("edge_mapping_results", []))

    llm_to_human: Dict[str, str] = {}
    human_to_llm: Dict[str, str] = {}
    for item in mapping_results:
        if not isinstance(item, dict):
            continue
        llm_id = _normalize(item.get("llm_node_id", ""))
        human_id = _normalize(item.get("mapped_human_id", ""))
        if not llm_id or not human_id:
            continue
        llm_to_human[llm_id] = human_id
        human_to_llm.setdefault(human_id, llm_id)

    human_id_to_name, human_name_to_id = _node_lookups(human_graph)
    llm_id_to_name, _ = _node_lookups(llm_graph)
    return AlignmentContext(
        llm_to_human=llm_to_human,
        human_to_llm=human_to_llm,
        human_id_to_name=human_id_to_name,
        human_name_to_id=human_name_to_id,
        llm_id_to_name=llm_id_to_name,
        mapping_results=mapping_results,
        edge_mapping_results=edge_mapping_results,
    )


def _pair_endpoints(pair: Dict) -> List[str]:
    """Return all endpoint IDs of a tuple, falling back to the legacy pair keys."""
    source_ids = pair.get("source_ids")
    if isinstance(source_ids, list) and source_ids:
        return [_normalize(node_id) for node_id in source_ids if node_id]
    endpoints = []
    left = _pair_endpoint(pair, "source_id", "knowledge")
    right = _pair_endpoint(pair, "related_id", "related_knowledge")
    if left:
        endpoints.append(left)
    if right:
        endpoints.append(right)
    return endpoints


def remap_pairs_to_human(pairs: Iterable[Dict], alignment: AlignmentContext) -> Tuple[List[Dict], Dict]:
    pair_list = list(pairs)
    remapped: List[Dict] = []
    skipped_reasons: Counter[str] = Counter()

    for pair in pair_list:
        if not isinstance(pair, dict):
            skipped_reasons["invalid_record"] += 1
            continue

        raw_endpoints = _pair_endpoints(pair)
        if not raw_endpoints:
            skipped_reasons["no_endpoints"] += 1
            continue

        human_ids: List[str] = []
        mapped = True
        for raw in raw_endpoints:
            human_id = _pair_human_id(raw, alignment)
            if not human_id:
                skipped_reasons["endpoint_unmapped"] += 1
                mapped = False
                break
            human_ids.append(human_id)
        if not mapped or not human_ids:
            continue

        human_names = [_pair_name(human_id, alignment) for human_id in human_ids]
        aligned_pair = dict(pair)
        aligned_pair.update(
            {
                "source_id": human_ids[0],
                "related_id": human_ids[1] if len(human_ids) > 1 else human_ids[0],
                "source_ids": human_ids,
                "knowledge": human_names[0],
                "related_knowledge": human_names[1] if len(human_names) > 1 else human_names[0],
                "knowledge_list": human_names,
                "source_human_id": human_ids[0],
                "related_human_id": human_ids[1] if len(human_ids) > 1 else human_ids[0],
                "source_human_ids": human_ids,
                "source_human_name": human_names[0],
                "related_human_name": human_names[1] if len(human_names) > 1 else human_names[0],
                "pair_key": sorted(human_ids),
            }
        )
        remapped.append(aligned_pair)

    stats = {
        "pair_count": len(pair_list),
        "mapped_pair_count": len(remapped),
        "skipped_pair_count": len(pair_list) - len(remapped),
        "skipped_reasons": dict(skipped_reasons),
    }
    return remapped, stats


def build_human_pair_stats(remapped_pairs: List[Dict], human_graph: nx.Graph) -> List[Dict]:
    pair_counts: Counter[str] = Counter()
    for pair in remapped_pairs:
        if not isinstance(pair, dict):
            continue
        source_human_ids = pair.get("source_human_ids")
        if isinstance(source_human_ids, list) and source_human_ids:
            for human_id in dict.fromkeys(str(item) for item in source_human_ids if item):
                pair_counts[human_id] += 1
            continue
        left = _pair_endpoint(pair, "source_human_id", "source_id")
        right = _pair_endpoint(pair, "related_human_id", "related_id")
        if left:
            pair_counts[left] += 1
        if right:
            pair_counts[right] += 1

    total_pairs = len(remapped_pairs)
    items: List[Dict] = []
    for node_id, attrs in human_graph.nodes(data=True):
        if not _is_subtopic(attrs):
            continue
        node_id = str(node_id)
        name = _normalize(attrs.get("name", node_id)) or node_id
        pair_count = int(pair_counts.get(node_id, 0))
        items.append(
            {
                "id": node_id,
                "name": name,
                "importance": _node_importance(attrs),
                "pair_count": pair_count,
                "pair_ratio": pair_count / total_pairs if total_pairs > 0 else 0.0,
            }
        )
    return items


def human_subtopic_items(human_graph: nx.Graph) -> List[Dict]:
    items: List[Dict] = []
    for node_id, attrs in human_graph.nodes(data=True):
        if not _is_subtopic(attrs):
            continue
        node_id = str(node_id)
        name = _normalize(attrs.get("name", node_id)) or node_id
        items.append({"id": node_id, "name": name, "importance": _node_importance(attrs)})
    return items


def summarize_alignment(alignment: AlignmentContext, human_graph: nx.Graph, llm_graph: nx.Graph) -> Dict:
    human_mapped = {
        str(item["mapped_human_id"])
        for item in alignment.mapping_results
        if isinstance(item, dict) and item.get("mapping_success") and item.get("mapped_human_id")
    }

    total_llm_nodes = sum(1 for _, attrs in llm_graph.nodes(data=True) if not _is_root(attrs))
    mapped_llm_nodes = sum(1 for item in alignment.mapping_results if isinstance(item, dict) and item.get("mapping_success"))
    unmapped_llm_nodes = total_llm_nodes - mapped_llm_nodes

    human_nodes_total = sum(1 for _, attrs in human_graph.nodes(data=True) if not _is_root(attrs))
    human_nodes_mapped = len(human_mapped)
    human_nodes_unmapped = human_nodes_total - human_nodes_mapped
    llm_node_success_rate = mapped_llm_nodes / total_llm_nodes if total_llm_nodes else 0.0
    human_node_coverage = human_nodes_mapped / human_nodes_total if human_nodes_total else 0.0
    node_union = human_nodes_mapped + human_nodes_unmapped + unmapped_llm_nodes
    node_jaccard = human_nodes_mapped / node_union if node_union else 0.0

    human_edge_set = {
        _normalize_pair(left, right)
        for left, right in human_graph.edges()
        if not (_is_root(human_graph.nodes.get(left, {})) or _is_root(human_graph.nodes.get(right, {})))
    }

    llm_edge_set: set[Tuple[str, str]] = set()
    mapped_human_edges: set[Tuple[str, str]] = set()
    edge_endpoint_unmapped = 0
    edge_distance_rejects = 0
    mapped_llm_edges = 0

    for item in alignment.edge_mapping_results:
        if not isinstance(item, dict):
            continue

        llm_edge = item.get("llm_edge", [])
        if isinstance(llm_edge, list) and len(llm_edge) == 2:
            llm_edge_set.add(_normalize_pair(llm_edge[0], llm_edge[1]))

        if item.get("mapping_success"):
            mapped_llm_edges += 1
            mapped_human_edge = item.get("mapped_human_edge", [])
            if isinstance(mapped_human_edge, list) and len(mapped_human_edge) == 2 and mapped_human_edge[0] and mapped_human_edge[1]:
                mapped_human_edges.add(_normalize_pair(mapped_human_edge[0], mapped_human_edge[1]))
            continue

        if not item.get("mapped_human_left") or not item.get("mapped_human_right"):
            edge_endpoint_unmapped += 1
        else:
            edge_distance_rejects += 1

    total_human_edges = len(human_edge_set)
    total_llm_edges = len(llm_edge_set)
    human_edges_mapped = len(mapped_human_edges)
    human_edges_unmapped = total_human_edges - human_edges_mapped
    llm_edges_unmapped = total_llm_edges - mapped_llm_edges
    edge_union = human_edges_mapped + human_edges_unmapped + llm_edges_unmapped
    edge_jaccard = human_edges_mapped / edge_union if edge_union else 0.0

    return {
        "jaccard": node_jaccard,
        "node_jaccard": node_jaccard,
        "edge_jaccard": edge_jaccard,
        "llm_node_success_rate": llm_node_success_rate,
        "human_node_coverage": human_node_coverage,
        "total_llm_nodes": total_llm_nodes,
        "mapped_llm_nodes": mapped_llm_nodes,
        "unmapped_llm_nodes": unmapped_llm_nodes,
        "low_similarity_rejects": sum(
            1
            for item in alignment.mapping_results
            if isinstance(item, dict) and item.get("decision_log", {}).get("low_similarity_reject")
        ),
        "judge_rejects": sum(
            1
            for item in alignment.mapping_results
            if isinstance(item, dict) and item.get("decision_log", {}).get("judge_decision") == "reject"
        ),
        "human_nodes_total": human_nodes_total,
        "human_nodes_mapped": human_nodes_mapped,
        "human_nodes_unmapped": human_nodes_unmapped,
        "node_intersection": human_nodes_mapped,
        "node_union": node_union,
        "total_human_edges": total_human_edges,
        "total_llm_edges": total_llm_edges,
        "mapped_llm_edges": mapped_llm_edges,
        "unmapped_llm_edges": llm_edges_unmapped,
        "edge_intersection": human_edges_mapped,
        "edge_union": edge_union,
        "edge_endpoint_unmapped": edge_endpoint_unmapped,
        "edge_distance_rejects": edge_distance_rejects,
        "node_weight_variance": 0.0,
        "edge_weight_variance": 0.0,
    }


def save_alignment_bundle(path: str | Path, bundle: Dict) -> None:
    save_json(Path(path), bundle)


def load_alignment_bundle(path: str | Path) -> Dict:
    return load_json_file(Path(path), {})


def refresh_reflect_knowledge_pair(
    alignment_path: str | Path,
    human_graph_path: str | Path,
    result_dir: str = "result",
    experiment_name: str = "",
    process_dir: str = "process",
) -> List[Dict]:
    alignment_file = Path(alignment_path)
    if not alignment_file.exists():
        raise FileNotFoundError(f"Alignment bundle not found: {alignment_file}")

    bundle = load_json_file(alignment_file, {})
    if not isinstance(bundle, dict):
        bundle = {}

    alignment = alignment_context_from_dict(bundle.get("alignment", bundle))
    source_paths = bundle.get("source_paths", {}) if isinstance(bundle.get("source_paths", {}), dict) else {}
    _ = source_paths.get("llm_graph_path", "")

    human_graph_file = Path(human_graph_path)
    if not human_graph_file.is_absolute():
        human_graph_file = Path(human_graph_path)

    propose_pairs = _load_propose_pairs(process_dir, experiment_name)
    if not propose_pairs:
        propose_pairs = []

    if human_graph_file.exists() and propose_pairs:
        human_graph = load_graph(human_graph_file)
        reflect_pairs = build_reflect_knowledge_pairs_bundle(human_graph, list(propose_pairs), alignment)
    else:
        reflect_pairs = []

    detail_dir = Path(result_dir) / experiment_name / "details" if experiment_name else Path(result_dir) / "details"
    save_json(detail_dir / "reflect_knowledge_pair.json", reflect_pairs)
    return reflect_pairs


def _distance_weight(graph: nx.Graph, left: str, right: str) -> float:
    try:
        distance = float(nx.shortest_path_length(graph, source=left, target=right))
    except (nx.NodeNotFound, nx.NetworkXNoPath, nx.NetworkXError):
        return 0.0
    return math.exp(-distance)


def build_reflect_knowledge_pairs_bundle(
    human_graph: nx.Graph,
    knowledge_pairs: List[Dict],
    alignment: AlignmentContext,
) -> List[Dict]:
    reflected: List[Dict] = []
    for pair in expand_pair_records(knowledge_pairs):
        if not isinstance(pair, dict):
            continue

        left_human_id = _pair_human_id(_pair_endpoint(pair, "source_id", "knowledge"), alignment)
        right_human_id = _pair_human_id(_pair_endpoint(pair, "related_id", "related_knowledge"), alignment)
        if not left_human_id or not right_human_id:
            continue

        left_attrs = human_graph.nodes.get(left_human_id, {})
        reflected_pair = dict(pair)
        reflected_pair.update(
            {
                "source_id": left_human_id,
                "related_id": right_human_id,
                "knowledge": _pair_name(left_human_id, alignment),
                "related_knowledge": _pair_name(right_human_id, alignment),
                "source_human_id": left_human_id,
                "related_human_id": right_human_id,
                "source_human_name": _pair_name(left_human_id, alignment),
                "related_human_name": _pair_name(right_human_id, alignment),
                "softmax_importance": _node_importance(left_attrs),
                "relevance": _distance_weight(human_graph, left_human_id, right_human_id),
            }
        )
        reflected.append(reflected_pair)
    return reflected


def _load_propose_pairs(process_dir: str, experiment_name: str) -> List[Dict]:
    pairs_path = pairs_path_for(process_dir, experiment_name)
    data = load_json_file(pairs_path, [])
    return data 


def _build_alignment_bundle(
    human_graph: nx.Graph,
    llm_graph: nx.Graph,
    alignment: AlignmentContext,
    experiment_name: str,
    process_dir: str,
    result_dir: str,
    existing_bundle: Dict,
) -> Dict:
    summary = existing_bundle.get("summary", {}) if isinstance(existing_bundle.get("summary", {}), dict) else {}
    if not summary:
        summary = summarize_alignment(alignment, human_graph, llm_graph)

    knowledge_pairs = _load_propose_pairs(process_dir, experiment_name)
    expanded_pairs = expand_pair_records(list(knowledge_pairs))
    reflect_pairs = build_reflect_knowledge_pairs_bundle(human_graph, list(knowledge_pairs), alignment)
    summary["alignment_remap_stats"] = {
        **summary.get("alignment_remap_stats", {}),
        "pair_count": len(expanded_pairs),
        "mapped_pair_count": len(reflect_pairs),
        "skipped_pair_count": len(expanded_pairs) - len(reflect_pairs),
    }

    bundle = {
        "alignment": alignment.to_dict(),
        "reflect_knowledge_pair": reflect_pairs,
        "summary": summary,
        "source_paths": {
            "human_graph_path": str(Path(process_dir) / experiment_name / "graph" / "human_graph.json"),
            "llm_graph_path": str(Path(process_dir) / experiment_name / "graph" / "graph.json"),
        },
    }
    if experiment_name:
        detail_dir = Path(result_dir) / experiment_name / "details"
        save_json(detail_dir / "alignment.json", bundle)
        save_json(detail_dir / "reflect_knowledge_pair.json", reflect_pairs)
    return bundle


def _alignment_metrics(
    experiment_name: str,
    process_dir: str,
    human_graph_path: str,
    llm_graph_path: str,
    alignment_path: str,
    use_llm_alignment: bool,
    result_dir: str,
    judge_url: str,
    judge_key: str,
    judge_model_name: str,
    judge_temperature: float,
) -> Dict:
    if not llm_graph_path:
        raise ValueError("alignment evaluation requires an LLM graph path")

    human_graph = load_graph(Path(human_graph_path))
    llm_graph = load_graph(Path(llm_graph_path))
    alignment_file = Path(alignment_path) if alignment_path else Path(result_dir) / experiment_name / "details" / "alignment.json"
    bundle = load_json_file(alignment_file, {}) if alignment_file.exists() else {}

    if use_llm_alignment:
        from .graph import NodeMapper

        mapper = NodeMapper(
            api_url=judge_url,
            api_key=judge_key,
            model_name=judge_model_name,
            temperature=judge_temperature,
        )
        summary, detail = mapper.map_nodes(human_graph, llm_graph)
        alignment = build_alignment_context_from_detail(detail, human_graph, llm_graph)
        bundle = {
            "alignment": alignment.to_dict(),
            "summary": summary,
            "source_paths": {"human_graph_path": human_graph_path, "llm_graph_path": llm_graph_path},
        }
        aligned_bundle = _build_alignment_bundle(human_graph, llm_graph, alignment, experiment_name, process_dir, result_dir, bundle)
        return aligned_bundle["summary"]

    if not bundle:
        raise FileNotFoundError(f"Alignment bundle not found: {alignment_file}")

    alignment = alignment_context_from_dict(bundle.get("alignment", bundle))
    refreshed_pairs = refresh_reflect_knowledge_pair(
        alignment_file,
        human_graph_path,
        result_dir=result_dir,
        experiment_name=experiment_name,
        process_dir=process_dir,
    )
    summary = bundle.get("summary", {}) if isinstance(bundle.get("summary", {}), dict) else {}
    if not summary:
        summary = summarize_alignment(alignment, human_graph, llm_graph)
    summary = dict(summary)
    summary["alignment_remap_stats"] = {
        **summary.get("alignment_remap_stats", {}),
        "pair_count": len(refreshed_pairs),
        "mapped_pair_count": len(refreshed_pairs),
        "skipped_pair_count": 0,
    }
    save_json((Path(result_dir) / experiment_name / "details" if experiment_name else Path(result_dir) / "details") / "alignment.json", {
        "alignment": alignment.to_dict(),
        "reflect_knowledge_pair": refreshed_pairs,
        "summary": summary,
        "source_paths": bundle.get("source_paths", {}),
    })
    return summary
