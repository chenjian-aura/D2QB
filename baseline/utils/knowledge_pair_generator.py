import math
import random
from typing import Dict, List, Tuple

import networkx as nx

from tqdm import tqdm


def _extract_subtopics(graph: nx.Graph) -> List[Dict]:
    subtopics: List[Dict] = []
    for node_id, attrs in graph.nodes(data=True):
        if attrs.get("node_type") != "Subtopic":
            continue
        subtopics.append(
            {
                "id": node_id,
                "name": attrs.get("name", node_id),
                "notes": list(attrs.get("notes", []) or []),
                "importance": float(attrs.get("importance", 0.0) or 0.0),
            }
        )
    return subtopics


def _edge_distance(_: str, __: str, attrs: Dict) -> float:
    weight = float(attrs.get("weight", 0.0) or 0.0)
    if weight <= 0:
        return 1e6
    return weight


def _extract_relevance_matrix(graph: nx.Graph, subtopic_ids: List[str]) -> Dict[Tuple[str, str], float]:
    relevance: Dict[Tuple[str, str], float] = {}

    for i in subtopic_ids:
        for j in subtopic_ids:
            if i == j:
                continue
            try:
                distance = nx.shortest_path_length(graph, source=i, target=j, weight=_edge_distance)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            relevance[(i, j)] = round(math.exp(-float(distance)), 5)

    return relevance


def _allocate_targets(subtopics: List[Dict], total_questions: int) -> Dict[str, int]:
    if total_questions <= 0 or not subtopics:
        return {item["id"]: 0 for item in subtopics}

    subtopics_sorted = sorted(
        subtopics,
        key=lambda x: (-float(x.get("importance", 0.0) or 0.0), str(x.get("id", ""))),
    )
    subtopic_ids = [item["id"] for item in subtopics_sorted]
    num_subtopics = len(subtopic_ids)

    if total_questions >= num_subtopics:
        base_targets = {sid: 1 for sid in subtopic_ids}
        remain = total_questions - num_subtopics
    else:
        base_targets = {sid: 0 for sid in subtopic_ids}
        for sid in subtopic_ids[:total_questions]:
            base_targets[sid] = 1
        remain = 0

    if remain <= 0:
        return base_targets

    weights = {item["id"]: max(0.0, float(item.get("importance", 0.0) or 0.0)) for item in subtopics_sorted}
    weight_sum = sum(weights.values())

    if weight_sum <= 0:
        raw_extras = {sid: remain / num_subtopics for sid in subtopic_ids}
    else:
        raw_extras = {sid: (weights[sid] / weight_sum) * remain for sid in subtopic_ids}

    extra_floor = {sid: int(math.floor(v)) for sid, v in raw_extras.items()}
    for sid, extra in extra_floor.items():
        base_targets[sid] += extra

    allocated = sum(extra_floor.values())
    leftover = remain - allocated

    if leftover > 0:
        remainders = sorted(
            subtopic_ids,
            key=lambda sid: (-(raw_extras[sid] - extra_floor[sid]), -weights[sid], sid),
        )
        for idx in range(leftover):
            sid = remainders[idx % len(remainders)]
            base_targets[sid] += 1

    return base_targets


def _softmax_sample(candidates: List[Tuple[Dict, float]], temperature: float) -> Tuple[Dict, float]:
    if not candidates:
        raise ValueError("No candidates for sampling")

    t = temperature if temperature > 0 else 1.0
    logits = [score / t for _, score in candidates]
    max_logit = max(logits)
    exp_values = [math.exp(logit - max_logit) for logit in logits]
    denom = sum(exp_values)

    if denom <= 0:
        return candidates[0][0], 1.0

    probs = [v / denom for v in exp_values]
    r = random.random()
    cum = 0.0
    for (cand, _), p in zip(candidates, probs):
        cum += p
        if r <= cum:
            return cand, p

    return candidates[-1][0], probs[-1]


def generate_knowledge_pairs(
    graph,
    total_questions: int,
    top_k: int = 5,
    temperature: float = 0.5,
    rng_seed: int = None,
) -> List[Dict]:
    """Generate knowledge pairs using shortest-path relevance on an undirected graph view."""
    if rng_seed is not None:
        random.seed(rng_seed)

    subtopics = _extract_subtopics(graph)
    if not subtopics or total_questions <= 0:
        return []

    subtopic_by_id = {item["id"]: item for item in subtopics}
    subtopic_ids = [item["id"] for item in subtopics]
    relevance = _extract_relevance_matrix(graph, subtopic_ids)

    target_counts = _allocate_targets(subtopics, total_questions)
    current_counts = {sid: 0 for sid in subtopic_ids}

    ordered_targets = sorted(subtopics, key=lambda x: x["importance"], reverse=True)
    pairs: List[Dict] = []

    for target in tqdm(ordered_targets, desc="generating knowledge pair……"):
        i = target["id"]
        t_i = target_counts.get(i, 0)
        target_importance = max(0.0, float(target.get("importance", 0.0) or 0.0))

        while current_counts[i] < t_i and len(pairs) < total_questions:
            candidates: List[Tuple[Dict, float]] = []
            for j in subtopic_ids:
                item_j = subtopic_by_id[j]
                subtopic_importance = max(0.0, float(item_j.get("importance", 0.0) or 0.0))
                rho_ij = 1.0 if i == j else float(relevance.get((i, j), 10.0) or 0.0)

                t_j = target_counts.get(j, 0)
                q_j = current_counts.get(j, 0)
                sigma_j = (q_j / t_j) if t_j > 0 else 0.0

                score = (subtopic_importance * (1.0 + rho_ij)) / (1.0 + sigma_j)
                if score > 0:
                    candidates.append((item_j, score))

            if not candidates:
                sampled = target
                sampled_prob = 1.0
            else:
                candidates.sort(key=lambda x: x[1], reverse=True)
                sampled_candidates = candidates[: max(1, top_k)]
                sampled, sampled_prob = _softmax_sample(sampled_candidates, temperature)

            j = sampled["id"]
            selected_rho = 1.0 if i == j else float(relevance.get((i, j), 10.0) or 10.0)
            selected_subtopic = subtopic_by_id[j]
            selected_subtopic_importance = max(0.0, float(selected_subtopic.get("importance", 0.0) or 0.0))
            t_j = target_counts.get(j, 0)
            q_j = current_counts.get(j, 0)
            selected_sigma = (q_j / t_j) if t_j > 0 else 0.0
            selected_score = (selected_subtopic_importance * (1.0 + selected_rho)) / (1.0 + selected_sigma)

            pairs.append(
                {
                    "knowledge": target.get("name", i),
                    "related_knowledge": selected_subtopic.get("name", j),
                    "source_id": i,
                    "related_id": j,
                    "reference": [list(target.get("notes", []) or []), list(selected_subtopic.get("notes", []) or [])],
                    "selected_score": selected_score,
                    "relevance_score": selected_rho,
                    "knowledge_importance": [target_importance, selected_subtopic_importance],
                    "panalty": selected_sigma,
                    "sampled_prob": sampled_prob,
                }
            )

            current_counts[i] += 1
            if j != i:
                current_counts[j] += 1

    return pairs
