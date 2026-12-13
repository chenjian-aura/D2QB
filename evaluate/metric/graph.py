from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Set, Tuple

import networkx as nx
from tqdm import tqdm

from ._graph_utils import load_graph

from .alignment import alignment_context_from_dict, build_reflect_knowledge_pairs_bundle, summarize_alignment
from .client import LLMClient
from .utils import load_json_file, pairs_path_for, save_json


@dataclass
class NodeRecord:
    node_id: str
    node_name: str
    expert: str
    node_type: str
    topic: str
    importance: float
    text: str


def _normalize(value: str) -> str:
    return str(value if value else "").strip()


def _node_type(attrs: Dict) -> str:
    return _normalize(attrs.get("node_type", "")).lower()


def _is_mappable_node(attrs: Dict) -> bool:
    return _node_type(attrs) != "root"


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value if value is not None else default)
    except (TypeError, ValueError):
        return default


def _edge_weight(_: str, __: str, attrs: Dict) -> float:
    weight = _safe_float(attrs.get("weight", 0.0), 0.0)
    return weight if weight > 0 else 1000000.0


class NodeMapper:
    def __init__(self, api_url: str = "", api_key: str = "", model_name: str = "", temperature: float = 0.0):
        self.client = LLMClient(
            api_url,
            api_key,
            model_name=model_name,
            temperature=temperature,
            reasoning={"effort": "low"},
        )

    @staticmethod
    def _preprocess(text: str) -> str:
        text = (text or "").lower()
        text = re.sub(r"[^\w\s]", "", text)
        return " ".join(text.split())

    @staticmethod
    def _node_identity(attrs: Dict) -> Tuple[str, str]:
        return (
            NodeMapper._preprocess(_normalize(attrs.get("expert", ""))),
            NodeMapper._preprocess(_normalize(attrs.get("name", ""))),
        )

    @staticmethod
    def _node_text(attrs: Dict) -> str:
        parts: List[str] = []
        name = _normalize(attrs.get("name", ""))
        expert = _normalize(attrs.get("expert", ""))
        if name:
            parts.append(f"name: {name}")
        if expert:
            parts.append(f"expert: {expert}")

        for note in attrs.get("notes", []) or []:
            if isinstance(note, dict):
                excerpt = _normalize(note.get("Excerpt", ""))
                summary = _normalize(note.get("Summary", ""))
                if excerpt:
                    parts.append(excerpt)
                if summary and summary != excerpt:
                    parts.append(summary)
            else:
                value = _normalize(note)
                if value:
                    parts.append(value)
        return "\n".join(parts).strip()

    @staticmethod
    def _edge_key(left: str, right: str) -> Tuple[str, str]:
        return tuple(sorted((str(left), str(right))))

    @staticmethod
    def _edge_distance(graph: nx.Graph, source: str, target: str) -> float:
        try:
            return float(nx.shortest_path_length(graph, source=source, target=target, weight=_edge_weight))
        except (nx.NodeNotFound, nx.NetworkXNoPath, nx.NetworkXError):
            return float("inf")

    def _records(self, graph: nx.Graph) -> List[NodeRecord]:
        records: List[NodeRecord] = []
        for node_id, attrs in graph.nodes(data=True):
            if not _is_mappable_node(attrs):
                continue
            records.append(
                NodeRecord(
                    node_id=str(node_id),
                    node_name=_normalize(attrs.get("name", "")),
                    expert=_normalize(attrs.get("expert", "")),
                    node_type=_normalize(attrs.get("node_type", "")),
                    topic=_normalize(attrs.get("topic", "")),
                    importance=_safe_float(attrs.get("importance", 0.0)),
                    text=self._node_text(attrs),
                )
            )
        return records

    def _judge(self, llm_text: str, candidates: List[Dict[str, str]]) -> str:
        prompt = (
            "You are an entity matching assistant. Decide if Excerpt A matches any candidate.\n\n"
            "Rules:\n"
            "- Match only if they refer to the same entity.\n"
            "- The entity descriptions should be aligned in meaning and scope.\n"
            "- If the excerpt content is similar but the summarized knowledge points clearly point to different concepts, reject the match.\n"
            "- If none match, output \"reject\".\n\n"
            f"Excerpt A:\n{llm_text}\n\n"
        )
        for idx, cand in enumerate(candidates, start=1):
            prompt += f"Candidate {idx} (similarity {cand['similarity']:.2f}):\n{cand['text']}\n\n"
        prompt += (
            "When judging, compare both the underlying excerpt meaning and the model-summarized knowledge point. "
            "If they are not clearly pointing to the same knowledge concept, reject. "
            "Output exactly one line: 1, 2, 3, or reject."
        )
        result = self.client.complete(prompt)
        return _normalize(result.get("content", "") if result else "")

    @staticmethod
    def _exact_match(human_identity_map: Dict[Tuple[str, str], List[NodeRecord]], llm_identity: Tuple[str, str]) -> NodeRecord | None:
        if not all(llm_identity):
            return None
        matches = human_identity_map.get(llm_identity, [])
        return matches[0] if matches else None

    @staticmethod
    def _expert_direct_match(human_records: List[NodeRecord], llm_expert: str) -> Tuple[NodeRecord | None, float]:
        llm_expert_norm = NodeMapper._preprocess(llm_expert)
        if not llm_expert_norm:
            return None, 0.0

        matches: List[Tuple[NodeRecord, float]] = []
        for human_record in human_records:
            human_expert_norm = NodeMapper._preprocess(human_record.expert)
            if not human_expert_norm:
                continue
            similarity = SequenceMatcher(None, llm_expert_norm, human_expert_norm).ratio()
            if similarity > 0.9:
                matches.append((human_record, similarity))

        if len(matches) == 1:
            return matches[0]
        return None, max((score for _, score in matches), default=0.0)

    @staticmethod
    def _candidate_rows(human_records: List[NodeRecord], llm_text: str) -> List[Tuple[str, float, str]]:
        rows: List[Tuple[str, float, str]] = []
        for human_record in human_records:
            human_text_raw = human_record.text or human_record.node_name
            similarity = SequenceMatcher(None, llm_text, NodeMapper._preprocess(human_text_raw)).ratio()
            rows.append((human_record.node_id, similarity, human_text_raw))
        rows.sort(key=lambda item: item[1], reverse=True)
        return rows

    def _top_candidates(self, human_records: List[NodeRecord], llm_text: str, top_k: int = 3) -> List[Dict]:
        top_rows = self._candidate_rows(human_records, llm_text)[:top_k]
        candidates: List[Dict] = []
        for human_id, similarity, text_value in top_rows:
            human_record = next((record for record in human_records if record.node_id == human_id), None)
            candidates.append(
                {
                    "human_id": human_id,
                    "similarity": similarity,
                    "text": text_value,
                    "name": human_record.node_name if human_record else "",
                    "expert": human_record.expert if human_record else "",
                }
            )
        return candidates

    @staticmethod
    def _make_mapping_result(
        llm_record: NodeRecord,
        mapped_human_id: str,
        mapping_success: bool,
        low_similarity_reject: bool,
        judge_decision: str,
        judge_raw_output: str,
        top3_candidates: List[Dict],
        max_similarity: float,
        exact_match: bool = False,
    ) -> Dict:
        llm_node_name = llm_record.node_name if llm_record.node_name else llm_record.text
        return {
            "llm_node_id": llm_record.node_id,
            "llm_node_name": llm_node_name,
            "llm_node_expert": llm_record.expert,
            "mapped_human_id": mapped_human_id,
            "mapping_success": mapping_success,
            "decision_log": {
                "exact_match": exact_match,
                "matched_on": ["name", "expert"] if exact_match else [],
                "judge_decision": judge_decision,
                "judge_raw_output": judge_raw_output,
                "top3_candidates": top3_candidates,
                "max_similarity": max_similarity,
                "low_similarity_reject": low_similarity_reject,
            },
        }

    def _map_node_record(
        self,
        llm_record: NodeRecord,
        human_records: List[NodeRecord],
        human_identity_map: Dict[Tuple[str, str], List[NodeRecord]],
    ) -> Tuple[Dict, str]:
        llm_identity = self._node_identity({"name": llm_record.node_name, "expert": llm_record.expert})
        llm_text_raw = llm_record.text or llm_record.node_name
        llm_text = self._preprocess(llm_text_raw)

        exact_match = self._exact_match(human_identity_map, llm_identity)
        if exact_match:
            return (
                self._make_mapping_result(
                    llm_record=llm_record,
                    mapped_human_id=exact_match.node_id,
                    mapping_success=True,
                    low_similarity_reject=False,
                    judge_decision="exact_match",
                    judge_raw_output="",
                    top3_candidates=[],
                    max_similarity=1.0,
                    exact_match=True,
                ),
                exact_match.node_id,
            )

        expert_match, expert_similarity = self._expert_direct_match(human_records, llm_record.expert)
        if expert_match:
            return (
                self._make_mapping_result(
                    llm_record=llm_record,
                    mapped_human_id=expert_match.node_id,
                    mapping_success=True,
                    low_similarity_reject=False,
                    judge_decision="expert_direct_match",
                    judge_raw_output="",
                    top3_candidates=[],
                    max_similarity=expert_similarity,
                    exact_match=False,
                ),
                expert_match.node_id,
            )

        top3_candidates = self._top_candidates(human_records, llm_text, top_k=3)
        max_similarity = top3_candidates[0]["similarity"] if top3_candidates else 0.0
        low_similarity_reject = max_similarity < 0.3
        mapped_human_id = ""
        judge_decision = "reject"
        judge_raw_output = ""
        mapping_success = False

        if low_similarity_reject:
            return (
                self._make_mapping_result(
                    llm_record=llm_record,
                    mapped_human_id="",
                    mapping_success=False,
                    low_similarity_reject=True,
                    judge_decision="reject",
                    judge_raw_output="",
                    top3_candidates=[{"human_id": item["human_id"], "similarity": item["similarity"]} for item in top3_candidates],
                    max_similarity=max_similarity,
                ),
                "",
            )

        if top3_candidates:
            judge_prompt = f"""name: {llm_record.node_name}
expert: {llm_record.expert}
content:
{llm_text_raw}"""
            judge_raw_output = self._judge(
                judge_prompt,
                [
                    {
                        "human_id": cand["human_id"],
                        "similarity": cand["similarity"],
                        "text": f"""name: {cand['name']}
expert: {cand['expert']}
content:
{cand['text']}""",
                    }
                    for cand in top3_candidates
                ],
            )
            normalized = judge_raw_output.lower()
            choice = int(normalized) if normalized in {"1", "2", "3"} else None
            if choice is None:
                match = re.search(r"\b(1|2|3|reject)\b", normalized)
                if match and match.group(1) != "reject":
                    choice = int(match.group(1))

            if choice is not None and 1 <= choice <= len(top3_candidates):
                mapped_human_id = top3_candidates[choice - 1]["human_id"]
                judge_decision = f"match_{choice}"
                mapping_success = True
            else:
                judge_decision = "reject"

        return (
            self._make_mapping_result(
                llm_record=llm_record,
                mapped_human_id=mapped_human_id,
                mapping_success=mapping_success,
                low_similarity_reject=low_similarity_reject,
                judge_decision=judge_decision,
                judge_raw_output=judge_raw_output,
                top3_candidates=[{"human_id": item["human_id"], "similarity": item["similarity"]} for item in top3_candidates],
                max_similarity=max_similarity,
            ),
            mapped_human_id,
        )

    def _map_llm_nodes(
        self,
        human_records: List[NodeRecord],
        llm_records: List[NodeRecord],
    ) -> Tuple[List[Dict], Set[str], Dict[Tuple[str, str], List[NodeRecord]], int, int]:
        human_identity_map: Dict[Tuple[str, str], List[NodeRecord]] = {}
        for human_record in human_records:
            human_identity_map.setdefault(self._node_identity({"name": human_record.node_name, "expert": human_record.expert}), []).append(human_record)

        human_mapped: Set[str] = set()
        mapping_results: List[Dict] = []
        low_similarity_rejects = 0
        judge_rejects = 0

        llm_iter = tqdm(llm_records, desc="aligning nodes", total=len(llm_records)) if llm_records else llm_records
        for llm_record in llm_iter:
            result, mapped_human_id = self._map_node_record(llm_record, human_records, human_identity_map)
            mapping_results.append(result)
            if result["decision_log"]["low_similarity_reject"]:
                low_similarity_rejects += 1
            elif not result["mapping_success"] and result["decision_log"]["judge_decision"] == "reject":
                judge_rejects += 1
            if mapped_human_id:
                human_mapped.add(mapped_human_id)

        return mapping_results, human_mapped, human_identity_map, low_similarity_rejects, judge_rejects

    def _map_llm_edges(
        self,
        human_graph: nx.Graph,
        llm_graph: nx.Graph,
        llm_to_human: Dict[str, str],
    ) -> Tuple[List[Dict], Set[Tuple[str, str]], int, int]:
        edge_mapping_results: List[Dict] = []
        mapped_human_edges: Set[Tuple[str, str]] = set()
        edge_endpoint_unmapped = 0
        edge_distance_rejects = 0

        llm_edge_set: Set[Tuple[str, str]] = set()
        llm_edges = list(llm_graph.edges())
        edge_iter = tqdm(llm_edges, desc="aligning edges", total=len(llm_edges)) if llm_edges else llm_edges

        for left, right in edge_iter:
            left_attrs = llm_graph.nodes.get(left, {})
            right_attrs = llm_graph.nodes.get(right, {})
            if not (_is_mappable_node(left_attrs) and _is_mappable_node(right_attrs)):
                continue

            llm_edge_key = self._edge_key(left, right)
            llm_edge_set.add(llm_edge_key)
            mapped_left = llm_to_human.get(str(left), "")
            mapped_right = llm_to_human.get(str(right), "")
            llm_distance = self._edge_distance(llm_graph, str(left), str(right))
            mapped_human_edge = self._edge_key(mapped_left, mapped_right) if mapped_left and mapped_right else ("", "")
            human_distance = self._edge_distance(human_graph, mapped_left, mapped_right) if mapped_left and mapped_right else float("inf")
            edge_mapping_success = False

            if not mapped_left or not mapped_right:
                edge_endpoint_unmapped += 1
            elif llm_distance == float("inf") or human_distance == float("inf"):
                edge_distance_rejects += 1
            elif abs(llm_distance - human_distance) <= 1e-09:
                edge_mapping_success = True
                mapped_human_edges.add(mapped_human_edge)
            else:
                edge_distance_rejects += 1

            edge_mapping_results.append(
                {
                    "llm_edge": list(llm_edge_key),
                    "mapped_human_edge": list(mapped_human_edge) if mapped_human_edge != ("", "") else ["", ""],
                    "mapped_human_left": mapped_left,
                    "mapped_human_right": mapped_right,
                    "llm_distance": llm_distance,
                    "human_distance": human_distance,
                    "mapping_success": edge_mapping_success,
                }
            )

        return edge_mapping_results, mapped_human_edges, edge_endpoint_unmapped, edge_distance_rejects

    def map_nodes(self, human_graph: nx.Graph, llm_graph: nx.Graph) -> Tuple[Dict, Dict]:
        human_records = self._records(human_graph)
        llm_records = self._records(llm_graph)
        human_texts = {record.node_id: self._preprocess(record.text or record.node_name) for record in human_records}
        _ = human_texts

        mapping_results, human_mapped, human_identity_map, low_similarity_rejects, judge_rejects = self._map_llm_nodes(human_records, llm_records)
        llm_to_human = {
            str(item["llm_node_id"]): str(item["mapped_human_id"])
            for item in mapping_results
            if item["mapping_success"] and item["mapped_human_id"]
        }

        total_llm_nodes = len(llm_records)
        mapped_llm_nodes = sum(1 for item in mapping_results if item["mapping_success"])
        unmapped_llm_nodes = total_llm_nodes - mapped_llm_nodes
        human_nodes_total = len(human_records)
        human_nodes_mapped = len(human_mapped)
        human_nodes_unmapped = human_nodes_total - human_nodes_mapped
        llm_node_success_rate = mapped_llm_nodes / total_llm_nodes if total_llm_nodes else 0.0
        human_node_coverage = human_nodes_mapped / human_nodes_total if human_nodes_total else 0.0
        node_union = human_nodes_mapped + human_nodes_unmapped + unmapped_llm_nodes
        node_jaccard = human_nodes_mapped / node_union if node_union else 0.0

        human_edge_set: Set[Tuple[str, str]] = {
            self._edge_key(left, right)
            for left, right in human_graph.edges()
            if _is_mappable_node(human_graph.nodes.get(left, {})) and _is_mappable_node(human_graph.nodes.get(right, {}))
        }

        edge_mapping_results, mapped_human_edges, edge_endpoint_unmapped, edge_distance_rejects = self._map_llm_edges(human_graph, llm_graph, llm_to_human)
        llm_edge_set = {
            tuple(item["llm_edge"]) for item in edge_mapping_results if isinstance(item, dict) and item.get("llm_edge")
        }

        total_human_edges = len(human_edge_set)
        total_llm_edges = len(llm_edge_set)
        human_edges_mapped = len(mapped_human_edges)
        human_edges_unmapped = total_human_edges - human_edges_mapped
        llm_edges_unmapped = total_llm_edges - sum(1 for item in edge_mapping_results if item["mapping_success"])
        edge_union = human_edges_mapped + human_edges_unmapped + llm_edges_unmapped
        edge_jaccard = human_edges_mapped / edge_union if edge_union else 0.0

        summary = {
            "jaccard": node_jaccard,
            "node_jaccard": node_jaccard,
            "edge_jaccard": edge_jaccard,
            "llm_node_success_rate": llm_node_success_rate,
            "human_node_coverage": human_node_coverage,
            "total_llm_nodes": total_llm_nodes,
            "mapped_llm_nodes": mapped_llm_nodes,
            "unmapped_llm_nodes": unmapped_llm_nodes,
            "low_similarity_rejects": low_similarity_rejects,
            "judge_rejects": judge_rejects,
            "human_nodes_total": human_nodes_total,
            "human_nodes_mapped": human_nodes_mapped,
            "human_nodes_unmapped": human_nodes_unmapped,
            "node_intersection": human_nodes_mapped,
            "node_union": node_union,
            "total_human_edges": total_human_edges,
            "total_llm_edges": total_llm_edges,
            "mapped_llm_edges": sum(1 for item in edge_mapping_results if item["mapping_success"]),
            "unmapped_llm_edges": llm_edges_unmapped,
            "edge_intersection": human_edges_mapped,
            "edge_union": edge_union,
            "edge_endpoint_unmapped": edge_endpoint_unmapped,
            "edge_distance_rejects": edge_distance_rejects,
            "node_weight_variance": 0.0,
            "edge_weight_variance": 0.0,
        }
        detail = {"mapping_results": mapping_results, "edge_mapping_results": edge_mapping_results}
        return summary, detail


def _pair_importance(attrs: Dict) -> float:
    value = attrs.get("softmax_importance", attrs.get("importance", 0.0) if attrs.get("importance", 0.0) else 0.0)
    return _safe_float(value, 0.0)


def _score_pairs(human_graph: nx.Graph, pairs: List[Dict]) -> Tuple[List[Dict], Dict[str, int]]:
    scored_pairs: List[Dict] = []
    skipped = 0
    for pair in pairs:
        if not isinstance(pair, dict):
            skipped += 1
            continue
        left_id = _normalize(pair.get("source_human_id") or pair.get("source_id") or "")
        right_id = _normalize(pair.get("related_human_id") or pair.get("related_id") or "")
        if not left_id or not right_id:
            skipped += 1
            continue

        left_attrs = human_graph.nodes.get(left_id, {})
        right_attrs = human_graph.nodes.get(right_id, {})
        try:
            distance = float(nx.shortest_path_length(human_graph, source=left_id, target=right_id, weight=_edge_weight))
        except (nx.NetworkXNoPath, nx.NodeNotFound, nx.NetworkXError):
            skipped += 1
            continue

        scored_pair = dict(pair)
        scored_pair["source_human_importance"] = _pair_importance(left_attrs)
        scored_pair["related_human_importance"] = _pair_importance(right_attrs)
        scored_pair["human_distance"] = distance
        scored_pair["relevance_score"] = round(math.exp(-distance), 5)
        scored_pairs.append(scored_pair)

    return scored_pairs, {"skipped_pair_count": skipped, "scored_pair_count": len(scored_pairs)}


def _load_propose_pairs(process_dir: str, experiment_name: str) -> List[Dict]:
    pairs_path = pairs_path_for(process_dir, experiment_name)
    data = load_json_file(pairs_path, [])
    return data if isinstance(data, list) else []



def _graph_summary_from_bundle(bundle: Dict) -> Dict:
    return bundle.get("summary", {}) if isinstance(bundle.get("summary", {}), dict) else {}


def _node_softmax_importance(attrs: Dict) -> float:
    value = attrs.get("softmax_importance", attrs.get("importance", 0.0) if attrs.get("importance", 0.0) else 0.0)
    return _safe_float(value, 0.0)


def _edge_raw_weight(attrs: Dict) -> float:
    return _safe_float(attrs.get("weight", 0.0), 0.0)


def _cosine_similarity(left: List[float], right: List[float], eps: float = 1e-8) -> float:
    if len(left) != len(right):
        raise ValueError("cosine similarity requires equal-length vectors")

    dot = math.fsum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(math.fsum(a * a for a in left))
    right_norm = math.sqrt(math.fsum(b * b for b in right))
    score = dot / (left_norm * right_norm + eps)
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def _aligned_node_vectors(llm_graph: nx.Graph, human_graph: nx.Graph, alignment) -> Tuple[List[str], List[float], List[float], Dict[str, int]]:
    llm_nodes = [str(node_id) for node_id, _ in llm_graph.nodes(data=True)]
    node_index = {node_id: index for index, node_id in enumerate(llm_nodes)}
    llm_weights: List[float] = []
    human_weights: List[float] = []

    for node_id in llm_nodes:
        llm_weights.append(_node_softmax_importance(llm_graph.nodes.get(node_id, {})))
        human_node_id = _normalize(alignment.llm_to_human.get(node_id, "")) if hasattr(alignment, "llm_to_human") else ""
        human_weights.append(_node_softmax_importance(human_graph.nodes.get(human_node_id, {})) if human_node_id else 0.0)

    return llm_nodes, llm_weights, human_weights, node_index


def _build_edge_matrix(graph: nx.Graph, node_index: Dict[str, int], node_map: Dict[str, str] | None = None) -> List[List[float]]:
    size = len(node_index)
    matrix = [[0.0 for _ in range(size)] for _ in range(size)]
    for left, right, attrs in graph.edges(data=True):
        left_id = str(left)
        right_id = str(right)
        if node_map is not None:
            left_id = node_map.get(left_id, "")
            right_id = node_map.get(right_id, "")
        if not left_id or not right_id:
            continue
        if left_id not in node_index or right_id not in node_index:
            continue
        weight = _edge_raw_weight(attrs)
        i = node_index[left_id]
        j = node_index[right_id]
        if i == j:
            continue
        matrix[i][j] = weight
        matrix[j][i] = weight
    return matrix


def _upper_triangle_vector(matrix: List[List[float]]) -> List[float]:
    values: List[float] = []
    size = len(matrix)
    for i in range(size):
        row = matrix[i]
        for j in range(i + 1, size):
            values.append(row[j])
    return values


def _compute_weighted_graph_metrics(
    human_graph: nx.Graph,
    llm_graph: nx.Graph,
    alignment,
) -> Dict:
    """Compute full graph similarity metrics based on aligned entities and triples.

    Three metric categories:
    1. Raw unweighted Jaccard (baseline reference)
    2. Weighted Jaccard series + precision/recall/F1 (core primary metrics)
    3. Cosine similarity of common-object weights (auxiliary deep-analysis metrics)

    Node weights come from ``softmax_importance``, edge (triple) weights from ``weight``.
    """
    def _r4(value):
        if value is None:
            return None
        return round(float(value), 4)

    def _edge_key(u, v):
        return tuple(sorted((str(u), str(v))))

    human_node_weights: Dict[str, float] = {}
    for node_id, attrs in human_graph.nodes(data=True):
        if _is_mappable_node(attrs):
            human_node_weights[str(node_id)] = _node_softmax_importance(attrs)

    llm_node_weights: Dict[str, float] = {}
    for node_id, attrs in llm_graph.nodes(data=True):
        if _is_mappable_node(attrs):
            llm_node_weights[str(node_id)] = _node_softmax_importance(attrs)

    common_node_pairs: List[Tuple[str, str]] = []  # (llm_id, human_id)
    llm_to_human_map: Dict[str, str] = {}
    if hasattr(alignment, "llm_to_human"):
        for llm_id, human_id in alignment.llm_to_human.items():
            llm_str = str(llm_id)
            human_str = str(human_id)
            if llm_str in llm_node_weights and human_str in human_node_weights:
                common_node_pairs.append((llm_str, human_str))
                llm_to_human_map[llm_str] = human_str

    human_edge_weights: Dict[Tuple[str, str], float] = {}
    for u, v, attrs in human_graph.edges(data=True):
        if _is_mappable_node(human_graph.nodes.get(u, {})) and _is_mappable_node(human_graph.nodes.get(v, {})):
            human_edge_weights[_edge_key(u, v)] = _edge_raw_weight(attrs)

    llm_edge_weights: Dict[Tuple[str, str], float] = {}
    for u, v, attrs in llm_graph.edges(data=True):
        if _is_mappable_node(llm_graph.nodes.get(u, {})) and _is_mappable_node(llm_graph.nodes.get(v, {})):
            llm_edge_weights[_edge_key(u, v)] = _edge_raw_weight(attrs)

    common_edge_pairs: List[Tuple[Tuple[str, str], Tuple[str, str]]] = []  # (llm_edge_key, human_edge_key)
    for llm_ek in llm_edge_weights:
        u_llm, v_llm = llm_ek
        u_human = llm_to_human_map.get(u_llm, "")
        v_human = llm_to_human_map.get(v_llm, "")
        if u_human and v_human:
            human_ek = _edge_key(u_human, v_human)
            if human_ek in human_edge_weights:
                common_edge_pairs.append((llm_ek, human_ek))

    num_human_nodes = len(human_node_weights)
    num_llm_nodes = len(llm_node_weights)
    num_common_nodes = len(common_node_pairs)

    num_human_edges = len(human_edge_weights)
    num_llm_edges = len(llm_edge_weights)
    num_common_edges = len(common_edge_pairs)

    sum_human_node_w = math.fsum(human_node_weights.values())
    sum_llm_node_w = math.fsum(llm_node_weights.values())
    sum_common_human_node_w = math.fsum(human_node_weights[hid] for _, hid in common_node_pairs)
    sum_common_llm_node_w = math.fsum(llm_node_weights[lid] for lid, _ in common_node_pairs)

    sum_human_edge_w = math.fsum(human_edge_weights.values())
    sum_llm_edge_w = math.fsum(llm_edge_weights.values())
    sum_common_human_edge_w = math.fsum(human_edge_weights[hek] for _, hek in common_edge_pairs)
    sum_common_llm_edge_w = math.fsum(llm_edge_weights[lek] for lek, _ in common_edge_pairs)

    node_union_count = num_human_nodes + num_llm_nodes - num_common_nodes
    edge_union_count = num_human_edges + num_llm_edges - num_common_edges

    raw_node_jaccard = num_common_nodes / node_union_count if node_union_count > 0 else 0.0
    raw_edge_jaccard = num_common_edges / edge_union_count if edge_union_count > 0 else 0.0

    node_wj_denom = sum_human_node_w + sum_llm_node_w
    node_wj_numer = sum_common_human_node_w + sum_common_llm_node_w
    node_weighted_jaccard = node_wj_numer / node_wj_denom if node_wj_denom > 0 else 0.0

    node_weighted_precision = sum_common_llm_node_w / sum_llm_node_w if sum_llm_node_w > 0 else 0.0
    node_weighted_recall = sum_common_human_node_w / sum_human_node_w if sum_human_node_w > 0 else 0.0
    pn, rn = node_weighted_precision, node_weighted_recall
    node_weighted_f1 = 2.0 * pn * rn / (pn + rn) if (pn + rn) > 0 else 0.0

    edge_wj_denom = sum_human_edge_w + sum_llm_edge_w
    edge_wj_numer = sum_common_human_edge_w + sum_common_llm_edge_w
    edge_weighted_jaccard = edge_wj_numer / edge_wj_denom if edge_wj_denom > 0 else 0.0

    edge_weighted_precision = sum_common_llm_edge_w / sum_llm_edge_w if sum_llm_edge_w > 0 else 0.0
    edge_weighted_recall = sum_common_human_edge_w / sum_human_edge_w if sum_human_edge_w > 0 else 0.0
    pe, re = edge_weighted_precision, edge_weighted_recall
    edge_weighted_f1 = 2.0 * pe * re / (pe + re) if (pe + re) > 0 else 0.0

    total_common_weight = (
        sum_common_human_node_w + sum_common_llm_node_w
        + sum_common_human_edge_w + sum_common_llm_edge_w
    )
    total_all_weight = (
        sum_human_node_w + sum_llm_node_w
        + sum_human_edge_w + sum_llm_edge_w
    )
    global_weighted_jaccard = total_common_weight / total_all_weight if total_all_weight > 0 else 0.0

    if common_node_pairs:
        human_node_vec = [human_node_weights[hid] for _, hid in common_node_pairs]
        llm_node_vec = [llm_node_weights[lid] for lid, _ in common_node_pairs]
        node_cosine = _cosine_similarity(human_node_vec, llm_node_vec)
    else:
        node_cosine = None

    if common_edge_pairs:
        human_edge_vec = [human_edge_weights[hek] for _, hek in common_edge_pairs]
        llm_edge_vec = [llm_edge_weights[lek] for lek, _ in common_edge_pairs]
        edge_cosine = _cosine_similarity(human_edge_vec, llm_edge_vec)
    else:
        edge_cosine = None

    return {
        "raw_jaccard": {
            "node_jaccard": _r4(raw_node_jaccard),
            "edge_jaccard": _r4(raw_edge_jaccard),
        },
        "weighted_jaccard": {
            "node": {
                "weighted_jaccard": _r4(node_weighted_jaccard),
                "weighted_precision": _r4(node_weighted_precision),
                "weighted_recall": _r4(node_weighted_recall),
                "weighted_f1": _r4(node_weighted_f1),
            },
            "edge": {
                "weighted_jaccard": _r4(edge_weighted_jaccard),
                "weighted_precision": _r4(edge_weighted_precision),
                "weighted_recall": _r4(edge_weighted_recall),
                "weighted_f1": _r4(edge_weighted_f1),
            },
            "global_weighted_jaccard": _r4(global_weighted_jaccard),
        },
        "cosine_similarity": {
            "node_cosine": _r4(node_cosine) if node_cosine is not None else None,
            "node_cosine_note": None if common_node_pairs else "No common nodes; cosine similarity not applicable",
            "edge_cosine": _r4(edge_cosine) if edge_cosine is not None else None,
            "edge_cosine_note": None if common_edge_pairs else "No common triples; cosine similarity not applicable",
        },
        "intermediate_stats": {
            "node_counts": {
                "human_total": num_human_nodes,
                "llm_total": num_llm_nodes,
                "common": num_common_nodes,
                "union": node_union_count,
            },
            "node_weights_sum": {
                "human_total": _r4(sum_human_node_w),
                "llm_total": _r4(sum_llm_node_w),
                "common_human": _r4(sum_common_human_node_w),
                "common_llm": _r4(sum_common_llm_node_w),
            },
            "edge_counts": {
                "human_total": num_human_edges,
                "llm_total": num_llm_edges,
                "common": num_common_edges,
                "union": edge_union_count,
            },
            "edge_weights_sum": {
                "human_total": _r4(sum_human_edge_w),
                "llm_total": _r4(sum_llm_edge_w),
                "common_human": _r4(sum_common_human_edge_w),
                "common_llm": _r4(sum_common_llm_edge_w),
            },
        },
    }


def _graph_similarity_scores(human_graph: nx.Graph, llm_graph: nx.Graph, alignment) -> Dict[str, float]:
    llm_nodes = [str(node_id) for node_id, _ in llm_graph.nodes(data=True)]
    if not llm_nodes:
        return {"sv": 0.0, "se": 0.0, "stotal": 0.0}

    node_index = {node_id: index for index, node_id in enumerate(llm_nodes)}
    human_to_llm = {
        str(human_id): str(llm_id)
        for llm_id, human_id in getattr(alignment, "llm_to_human", {}).items()
        if _normalize(llm_id) and _normalize(human_id)
    }

    llm_node_weights = [_node_softmax_importance(llm_graph.nodes.get(node_id, {})) for node_id in llm_nodes]
    human_node_weights = []
    for llm_node_id in llm_nodes:
        human_node_id = _normalize(getattr(alignment, "llm_to_human", {}).get(llm_node_id, ""))
        human_node_weights.append(_node_softmax_importance(human_graph.nodes.get(human_node_id, {})) if human_node_id else 0.0)

    mat_llm = _build_edge_matrix(llm_graph, node_index)
    mat_human = _build_edge_matrix(human_graph, node_index, human_to_llm)

    e_llm = _upper_triangle_vector(mat_llm)
    e_human = _upper_triangle_vector(mat_human)

    sv = _cosine_similarity(llm_node_weights, human_node_weights)
    se = _cosine_similarity(e_llm, e_human)
    stotal = 0.5 * sv + 0.5 * se

    return {"sv": round(sv, 4), "se": round(se, 4), "stotal": round(stotal, 4)}


def evaluate_jaccard(
    human_graph_path: str,
    llm_graph_path: str = "",
    api_url: str = "",
    api_key: str = "",
    model_name: str = "",
    temperature: float = 0.0,
    eval_mode: str = "pipeline",
    result_dir: str = "result",
    experiment_name: str = "",
    alignment_path: str = "",
    use_llm_alignment: bool = True,
    auto_graph_path: str = "",
    process_dir: str = "process",
    **kwargs,
) -> Dict:
    llm_graph_path = llm_graph_path if llm_graph_path else auto_graph_path
    if not llm_graph_path:
        raise ValueError("evaluate_jaccard requires an LLM graph path")

    human_graph = load_graph(Path(human_graph_path))
    llm_graph = load_graph(Path(llm_graph_path))

    alignment_file = Path(alignment_path) if alignment_path else Path(result_dir) / experiment_name / "details" / "alignment.json"
    if not alignment_file.exists():
        raise FileNotFoundError(
            "evaluate_jaccard requires a precomputed alignment.json; "
            f"missing: {alignment_file}"
        )

    bundle = load_json_file(alignment_file, {})
    alignment = alignment_context_from_dict(bundle.get("alignment", bundle))
    summary = _graph_summary_from_bundle(bundle)
    if not summary:
        summary = summarize_alignment(alignment, human_graph, llm_graph)

    similarity_scores = _graph_similarity_scores(human_graph, llm_graph, alignment)

    weighted_metrics = _compute_weighted_graph_metrics(human_graph, llm_graph, alignment)

    propose_pairs = _load_propose_pairs(process_dir, experiment_name)
    reflect_pairs = build_reflect_knowledge_pairs_bundle(human_graph, list(propose_pairs), alignment)
    reflect_pairs, score_stats = _score_pairs(human_graph, reflect_pairs)
    summary["alignment_remap_stats"] = {
        **summary.get("alignment_remap_stats", {}),
        "pair_count": len(propose_pairs),
        "mapped_pair_count": len(reflect_pairs),
        "skipped_pair_count": len(propose_pairs) - len(reflect_pairs),
        **score_stats,
    }
    summary.update(similarity_scores)
    summary["weighted_graph_metrics"] = weighted_metrics
    bundle = {
        "alignment": alignment.to_dict(),
        "reflect_knowledge_pair": reflect_pairs,
        "summary": summary,
        "source_paths": bundle.get("source_paths", {}),
    }

    if experiment_name:
        detail_dir = Path(result_dir) / experiment_name / "details"
        save_json(detail_dir / "reflect_knowledge_pair.json", reflect_pairs)
        save_json(detail_dir / "graph.json", bundle.get("summary", {}))

    return {"summary": bundle.get("summary", {}), "detail": bundle.get("alignment", {})}


def _graph_metrics(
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
    return evaluate_jaccard(
        human_graph_path=human_graph_path,
        llm_graph_path=llm_graph_path,
        api_url=judge_url,
        api_key=judge_key,
        model_name=judge_model_name,
        temperature=judge_temperature,
        result_dir=result_dir,
        experiment_name=experiment_name,
        alignment_path=alignment_path,
        use_llm_alignment=use_llm_alignment,
        process_dir=process_dir,
    ).get("summary", {})
