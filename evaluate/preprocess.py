"""Normalize propose outputs for evaluation.

Both pipelines write ``process/<experiment>/propose/knowledge_pair.json``:

* D2QB (method): entries carry ``knowledge_list`` and ``source_ids``.
* LLM baseline: entries carry ``knowledge`` / ``related_knowledge`` /
  ``knowledge_3`` / ``knowledge_4`` and no graph IDs.

This module produces a single normalized file, ``knowledge_pair_eval.json``,
that every metric reads, plus ``log/knowledge_pair_stats.json`` for the
Pearson metric.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .metric._graph_utils import load_graph
from .metric.utils import knowledge_points_of, save_json, source_ids_of


def _normalize_name(value: str) -> str:
    text = " ".join(str(value or "").split())
    if "::" in text:
        text = text.split("::")[-1].strip()
    return text.casefold()


def _load_json(path: Path, default: Any):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if data is not None else default


def _resolve_graph_path(process_dir: Path, experiment_name: str, graph_path: str = "") -> Optional[Path]:
    if graph_path:
        candidate = Path(graph_path)
        if candidate.exists():
            return candidate
    for candidate in (
        process_dir / experiment_name / "graph" / "graph.json",
        process_dir / experiment_name / "graph" / "draft.json",
    ):
        if candidate.exists():
            return candidate
    return None


def _node_index(graph_path: Optional[Path]):
    name_to_id: Dict[str, str] = {}
    id_to_importance: Dict[str, float] = {}
    id_to_name: Dict[str, str] = {}
    if graph_path is None:
        return name_to_id, id_to_importance, id_to_name

    graph = load_graph(graph_path)
    for node_id, attrs in graph.nodes(data=True):
        if str(attrs.get("node_type", "")).strip().lower() != "subtopic":
            continue
        node_id = str(node_id)
        name = str(attrs.get("name", node_id) or node_id).strip()
        id_to_name[node_id] = name
        importance = attrs.get("softmax_importance", attrs.get("importance", 0.0))
        try:
            id_to_importance[node_id] = float(importance or 0.0)
        except (TypeError, ValueError):
            id_to_importance[node_id] = 0.0
        if name:
            name_to_id.setdefault(name.casefold(), node_id)
        normalized = _normalize_name(name)
        if normalized:
            name_to_id.setdefault(normalized, node_id)
    return name_to_id, id_to_importance, id_to_name


def _normalize_entry(entry: Dict, name_to_id: Dict[str, str]) -> Dict:
    names = knowledge_points_of(entry)
    ids = source_ids_of(entry)

    mapped_ids: List[str] = []
    for index, name in enumerate(names):
        existing = ids[index] if index < len(ids) else ""
        mapped_ids.append(existing or name_to_id.get(name.casefold(), "") or name_to_id.get(_normalize_name(name), ""))

    normalized = dict(entry)
    normalized["knowledge_list"] = names
    normalized["source_ids"] = mapped_ids
    if names:
        normalized["knowledge"] = names[0]
        normalized["related_knowledge"] = names[1] if len(names) > 1 else names[0]
    if mapped_ids:
        normalized["source_id"] = mapped_ids[0]
        normalized["related_id"] = mapped_ids[1] if len(mapped_ids) > 1 else mapped_ids[0]
    return normalized


def _build_stats(entries: List[Dict], id_to_importance: Dict[str, float], id_to_name: Dict[str, str]) -> Dict:
    counts: Dict[str, int] = {}
    for entry in entries:
        for node_id in dict.fromkeys(source_ids_of(entry)):
            if node_id:
                counts[node_id] = counts.get(node_id, 0) + 1

    items = []
    for node_id, importance in id_to_importance.items():
        count = counts.get(node_id, 0)
        items.append({
            "id": node_id,
            "name": id_to_name.get(node_id, node_id),
            "importance": importance,
            "pair_count": count,
            "pair_ratio": (count / len(entries)) if entries else 0.0,
        })
    items.sort(key=lambda item: item["importance"], reverse=True)
    return {"total_pairs": len(entries), "items": items}


def prepare_artifacts(
    experiment_name: str,
    process_dir: str = "process",
    graph_path: str = "",
    overwrite: bool = True,
) -> Dict[str, str]:
    """Write ``knowledge_pair_eval.json`` and ``knowledge_pair_stats.json``.

    Returns the two paths as a dict.
    """
    process_root = Path(process_dir)
    propose_dir = process_root / experiment_name / "propose"
    log_dir = process_root / experiment_name / "log"
    propose_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    raw_path = propose_dir / "knowledge_pair.json"
    entries = _load_json(raw_path, [])
    if not isinstance(entries, list):
        entries = []

    resolved_graph = _resolve_graph_path(process_root, experiment_name, graph_path)
    name_to_id, id_to_importance, id_to_name = _node_index(resolved_graph)

    normalized = [_normalize_entry(entry, name_to_id) for entry in entries if isinstance(entry, dict)]

    eval_path = propose_dir / "knowledge_pair_eval.json"
    stats_path = log_dir / "knowledge_pair_stats.json"
    if overwrite or not eval_path.exists():
        save_json(eval_path, normalized)
    # The D2QB proposer already writes this file; keep it when present so the
    # published metric definition is not silently replaced.
    if not stats_path.exists():
        save_json(stats_path, _build_stats(normalized, id_to_importance, id_to_name))

    return {"pairs": str(eval_path), "stats": str(stats_path)}
