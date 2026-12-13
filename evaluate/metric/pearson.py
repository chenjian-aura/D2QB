from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

from ._graph_utils import load_graph

from .alignment import alignment_context_from_dict, build_human_pair_stats, human_subtopic_items, remap_pairs_to_human
from .utils import load_json_file


def _load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if data else {}


def _pearson(x: List[float], y: List[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0

    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    dx = [v - mean_x for v in x]
    dy = [v - mean_y for v in y]
    denom_x = math.sqrt(sum(v * v for v in dx))
    denom_y = math.sqrt(sum(v * v for v in dy))
    if denom_x <= 0 or denom_y <= 0:
        return 0.0
    return sum(a * b for a, b in zip(dx, dy)) / (denom_x * denom_y)


def _kl_divergence(p: List[float], q: List[float], epsilon: float = 1e-12) -> float:
    if len(p) != len(q) or not p:
        return 0.0

    total_p = sum(p)
    total_q = sum(q)
    if total_p <= 0 or total_q <= 0:
        return 0.0

    p_norm = [max(v / total_p, epsilon) for v in p]
    q_norm = [max(v / total_q, epsilon) for v in q]
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p_norm, q_norm))


def _mean_pair_variance(importances: List[float], ratios: List[float]) -> float:
    if len(importances) != len(ratios) or not importances:
        return 0.0

    variances = [(imp - ratio) ** 2 / 2.0 for imp, ratio in zip(importances, ratios)]
    return sum(variances) / len(variances) if variances else 0.0


def _graph_subtopic_order(graph_path: str) -> Dict[str, int]:
    if not graph_path:
        return {}

    graph = load_graph(Path(graph_path))
    order: Dict[str, int] = {}
    index = 0
    for _, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "Subtopic":
            continue
        key = str(attrs.get("name", ""))
        if key and key not in order:
            order[key] = index
            index += 1
    return order


def _reorder_by_graph(names: List[str], importance: List[float], pair_ratio: List[float], graph_path: str, pair_count: List[float] = None) -> Tuple:
    order_map = _graph_subtopic_order(graph_path)
    if not order_map:
        if pair_count is not None:
            return names, importance, pair_ratio, pair_count
        return names, importance, pair_ratio

    indexed = list(range(len(names)))
    indexed.sort(key=lambda i: (order_map.get(names[i], 10**9), i))
    result_names = [names[i] for i in indexed]
    result_importance = [importance[i] for i in indexed]
    result_ratio = [pair_ratio[i] for i in indexed]
    if pair_count is not None:
        result_count = [pair_count[i] for i in indexed]
        return result_names, result_importance, result_ratio, result_count
    return result_names, result_importance, result_ratio


def _extract_pairs(stats: Dict) -> Tuple[List[str], List[float], List[float], List[float]]:
    items = stats.get("items", [])
    if not isinstance(items, list):
        return [], [], [], []

    names: List[str] = []
    importance: List[float] = []
    pair_count: List[float] = []
    pair_ratio: List[float] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        names.append(str(item.get("name", item.get("id", ""))))
        importance.append(float(item.get("importance", 0.0) or 0.0))
        pair_count.append(float(item.get("pair_count", 0.0) or 0.0))
        pair_ratio.append(float(item.get("pair_ratio", 0.0) or 0.0))
    return names, importance, pair_count, pair_ratio


def _build_llm_pair_stats(raw_pairs: List[Dict], llm_graph) -> List[Dict]:
    """Build pair stats from raw knowledge pairs and LLM graph (no remapping)."""
    pair_counts: Dict[str, int] = {}
    for pair in raw_pairs:
        if not isinstance(pair, dict):
            continue
        source_ids = pair.get("source_ids")
        if isinstance(source_ids, list) and source_ids:
            for source_id in source_ids:
                source_id = str(source_id).strip()
                if source_id:
                    pair_counts[source_id] = pair_counts.get(source_id, 0) + 1
            continue
        left = str(pair.get("source_id", pair.get("knowledge", ""))).strip()
        right = str(pair.get("related_id", pair.get("related_knowledge", ""))).strip()
        if left:
            pair_counts[left] = pair_counts.get(left, 0) + 1
        if right:
            pair_counts[right] = pair_counts.get(right, 0) + 1

    total_pairs = len(raw_pairs)
    items: List[Dict] = []
    for node_id, attrs in llm_graph.nodes(data=True):
        node_type = str(attrs.get("node_type", "")).strip().lower()
        if node_type != "subtopic":
            continue
        node_id = str(node_id)
        name = str(attrs.get("name", node_id) or node_id).strip()
        pair_count = int(pair_counts.get(node_id, 0))
        importance = float(attrs.get("softmax_importance", attrs.get("importance", 0.0)) or 0.0)
        items.append({
            "id": node_id,
            "name": name,
            "importance": importance,
            "pair_count": pair_count,
            "pair_ratio": pair_count / total_pairs if total_pairs > 0 else 0.0,
        })
    return items


def _has_soft_importance(llm_graph) -> bool:
    """Check if any subtopic node in the LLM graph has the softmax_importance key."""
    for _, attrs in llm_graph.nodes(data=True):
        node_type = str(attrs.get("node_type", "")).strip().lower()
        if node_type == "subtopic" and "softmax_importance" in attrs:
            return True
    return False


def evaluate_pearson(
    stats_path: str,
    process_dir: str = "process",
    result_dir: str = "result",
    experiment_name: str = "",
    human_graph_path: str = "",
    llm_graph_path: str = "",
    alignment_path: str = "",
    graph_path: str = "",
    **kwargs,
) -> Dict:
    stats_path_obj = Path(stats_path)
    _ = _load_json(stats_path_obj)

    if not human_graph_path and graph_path:
        human_graph_path = graph_path
    if not human_graph_path:
        raise FileNotFoundError("Pearson evaluation requires --human_graph_path")

    human_graph = load_graph(Path(human_graph_path))
    human_pairs_path = pairs_path_for(process_dir, experiment_name)

    human_pairs = load_json_file(human_pairs_path, [])
    if not isinstance(human_pairs, list):
        human_pairs = []

    if not alignment_path or not Path(alignment_path).exists():
        raise FileNotFoundError(f"Pearson evaluation requires --alignment_path, file not found: {alignment_path}")
    alignment_data = load_json_file(Path(alignment_path), {})
    # alignment.json may be nested like { "alignment": {...}, "summary": {...} }; extract the inner layer
    if isinstance(alignment_data, dict) and "alignment" in alignment_data and isinstance(alignment_data["alignment"], dict):
        alignment_data = alignment_data["alignment"]
    alignment = alignment_context_from_dict(alignment_data) if alignment_data else None
    if alignment:
        human_pairs, _ = remap_pairs_to_human(human_pairs, alignment)

    if human_pairs:
        stats = {"items": build_human_pair_stats(human_pairs, human_graph)}
    else:
        stats = {"items": human_subtopic_items(human_graph)}

    names, importance, pair_count, pair_ratio = _extract_pairs(stats)
    names, importance, pair_ratio, pair_count = _reorder_by_graph(names, importance, pair_ratio, human_graph_path, pair_count)

    human_pearson_ratio = _pearson(importance, pair_ratio)
    human_pearson_count = _pearson(importance, pair_count)
    human_kl_ratio = _kl_divergence(importance, pair_ratio)
    human_variance_ratio = _mean_pair_variance(importance, pair_ratio)

    llm_graph_path_resolved = llm_graph_path if llm_graph_path else str(Path(process_dir) / experiment_name / "graph" / "graph.json")
    llm_graph_file = Path(llm_graph_path_resolved)
    llm_pearson_ratio = 0.0
    llm_pearson_count = 0.0
    llm_kl = 0.0
    llm_variance = 0.0
    llm_count = 0
    llm_has_soft_importance = False
    if llm_graph_file.exists():
        llm_graph = load_graph(llm_graph_file)
        if _has_soft_importance(llm_graph):
            llm_has_soft_importance = True
            raw_pairs = load_json_file(pairs_path_for(process_dir, experiment_name), [])
            if not isinstance(raw_pairs, list):
                raw_pairs = []
            llm_stats = {"items": _build_llm_pair_stats(raw_pairs, llm_graph)}
            llm_names, llm_importance, llm_pair_count, llm_pair_ratio = _extract_pairs(llm_stats)
            llm_names, llm_importance, llm_pair_ratio, llm_pair_count = _reorder_by_graph(
                llm_names, llm_importance, llm_pair_ratio, llm_graph_path_resolved, llm_pair_count
            )
            llm_count = len(llm_importance)
            llm_pearson_ratio = _pearson(llm_importance, llm_pair_ratio)
            llm_pearson_count = _pearson(llm_importance, llm_pair_count)
            llm_kl = _kl_divergence(llm_importance, llm_pair_ratio)
            llm_variance = _mean_pair_variance(llm_importance, llm_pair_ratio)

    return {
        "source": stats_path,
        "count": len(importance),
        "importance_question_count_pearson": human_pearson_ratio,
        "importance_pair_count_pearson": human_pearson_count,
        "importance_question_count_kl_divergence": human_kl_ratio,
        "per_knowledge_point_pair_variance_mean": human_variance_ratio,
        "llm_importance_question_count_pearson": llm_pearson_ratio,
        "llm_importance_pair_count_pearson": llm_pearson_count,
        "llm_importance_question_count_kl_divergence": llm_kl,
        "llm_per_knowledge_point_pair_variance_mean": llm_variance,
        "llm_count": llm_count,
        "llm_has_soft_importance": llm_has_soft_importance,
    }
