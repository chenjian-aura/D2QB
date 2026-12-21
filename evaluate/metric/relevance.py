from __future__ import annotations
import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Set

from ._graph_utils import load_graph

from .alignment import alignment_context_from_dict, remap_pairs_to_human
from .utils import load_json_file, save_json

def _load_json(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data if isinstance(data, list) else []

def _pair_key(pair: Dict) -> tuple[str, ...]:
    source_ids = pair.get('source_ids')
    if isinstance(source_ids, list) and source_ids:
        return tuple(sorted(str(sid or '').strip() for sid in source_ids))
    left = str(pair.get('source_id') if pair.get('source_id') else pair.get('knowledge') if pair.get('knowledge') else '')
    right = str(pair.get('related_id') if pair.get('related_id') else pair.get('related_knowledge') if pair.get('related_knowledge') else '')
    return tuple(sorted((left.strip(), right.strip())))


def _mean_relevance(pairs: List[Dict]) -> float:
    rho_values = []
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        value = pair.get('relevance_score', 0.0)
        try:
            rho_values.append(float(value if value is not None else 0.0))
        except (TypeError, ValueError):
            continue
    return mean(rho_values) if rho_values else 0.0


def _pair_importance_sum(pairs: List[Dict], graph_path: str = "", prefix: str = "") -> Dict:
    """Compute importance coverage from a given graph. Returns dict with keys prefixed by 'prefix'."""
    node_importance: Dict[str, float] = {}
    if graph_path and Path(graph_path).exists():
        graph = load_graph(Path(graph_path))
        for node_id, attrs in graph.nodes(data=True):
            if str(attrs.get('node_type', '')).lower() != 'subtopic':
                continue
            name = str(attrs.get('name', node_id)).strip()
            if not name:
                continue
            importance = attrs.get('softmax_importance', attrs.get('importance', 0.0) if attrs.get('importance', 0.0) else 0.0)
            try:
                node_importance[name] = float(importance if importance is not None else 0.0)
            except (TypeError, ValueError):
                node_importance[name] = 0.0

    pair_node_counts: List[int] = []
    unique_nodes: Set[str] = set()
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        knowledge_list = pair.get('knowledge_list')
        if isinstance(knowledge_list, list) and knowledge_list:
            node_names = [str(name or '').strip() for name in knowledge_list if name]
        else:
            left = str(pair.get('knowledge') if pair.get('knowledge') else pair.get('source_id') if pair.get('source_id') else '').strip()
            right = str(pair.get('related_knowledge') if pair.get('related_knowledge') else pair.get('related_id') if pair.get('related_id') else '').strip()
            node_names = [name for name in [left, right] if name]
        nodes = {node for node in node_names if node}
        unique_nodes.update(nodes)
        pair_node_counts.append(len(nodes))

    key_importance = f'{prefix}pair_importance_sum' if prefix else 'pair_importance_sum'
    key_unique = f'{prefix}pair_unique_node_count' if prefix else 'pair_unique_node_count'
    key_mean = f'{prefix}pair_node_count_mean' if prefix else 'pair_node_count_mean'
    key_total = f'{prefix}pair_node_count_total' if prefix else 'pair_node_count_total'
    return {
        key_importance: sum(node_importance.get(node, 0.0) for node in unique_nodes),
        key_unique: len(unique_nodes),
        key_mean: mean(pair_node_counts) if pair_node_counts else 0.0,
        key_total: sum(pair_node_counts),
    }


def evaluate_relevance(knowledge_pairs_path: str, process_dir: str='process', result_dir: str='result', experiment_name: str='', human_graph_path: str='', llm_graph_path: str='', alignment_path: str='') -> dict:
    pairs = _load_json(Path(knowledge_pairs_path))
    if not isinstance(pairs, list):
        pairs = []
    remap_stats = {'pair_count': len(pairs), 'mapped_pair_count': len(pairs), 'skipped_pair_count': 0, 'skipped_reasons': {}}
    alignment_data = load_json_file(Path(alignment_path), {}) if alignment_path and Path(alignment_path).exists() else {}
    # alignment.json may be nested like { "alignment": {...}, "summary": {...} }; extract the inner layer
    if isinstance(alignment_data, dict) and "alignment" in alignment_data and isinstance(alignment_data["alignment"], dict):
        alignment_data = alignment_data["alignment"]
    alignment = alignment_context_from_dict(alignment_data) if alignment_data else None
    remapped_pairs = pairs
    if alignment:
        remapped_pairs, remap_stats = remap_pairs_to_human(pairs, alignment)

    scored_pairs: List[Dict] = []
    skipped_missing_score = 0
    for pair in remapped_pairs:
        if not isinstance(pair, dict):
            continue
        value = pair.get('relevance_score', None)
        if value is None or (isinstance(value, str) and not value.strip()):
            skipped_missing_score += 1
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            skipped_missing_score += 1
            continue
        scored_pair = dict(pair)
        scored_pair['relevance_score'] = score
        scored_pairs.append(scored_pair)

    avg_rho = _mean_relevance(scored_pairs)
    human_importance_stats = _pair_importance_sum(scored_pairs, human_graph_path)
    llm_importance_stats = _pair_importance_sum(scored_pairs, llm_graph_path, prefix='llm_')
    result = {
        'source': knowledge_pairs_path,
        'pair_count': len(scored_pairs),
        'skipped_pair_count': skipped_missing_score,
        'mean_rho_ij': avg_rho,
        **human_importance_stats,
        **llm_importance_stats,
    }
    if experiment_name:
        detail_dir = Path(result_dir) / experiment_name / 'details'
        save_json(detail_dir / 'relevance_remap.json', {'remap_stats': remap_stats, 'pairs': scored_pairs, 'skipped_pair_count': skipped_missing_score, **human_importance_stats, **llm_importance_stats})
    return result
