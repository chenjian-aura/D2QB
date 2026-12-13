import json
import math
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import networkx as nx
from tqdm import tqdm

from agent.base_agent import BaseAgent
from config import AgentConfig
from utils.logger import log_token_usage

RELATED_KNOWLEDGE_JUDGE_PROMPT = '''You are an experienced examiner. You have been given one or more knowledge points and must select the most appropriate one from a candidate list to combine with them for joint question design.

**Teacher's Guidance**:
{teacher_instructions}

**Subjective Principles for knowledge point integration**:
{selection_requestion}

**Context**:
{context_info}

**Selection rules**:
1. Evaluate candidates in order from 1st to last:
   - If the 1st candidate is suitable for joint design with ALL given knowledge points, select it and stop—do not consider the remaining ones.
   - If the 1st is unsuitable, move to the 2nd.
   - Continue this process sequentially.
2. If none of the candidates is suitable, select "Independent Question Design". In this case, return the first target knowledge point itself as the selected knowledge point.

**Output format** (return strictly in the following JSON format):
{"selected_knowledge":"Knowledge point name"}
'''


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
                "importance": float(attrs.get("softmax_importance", 0.0) or 0.0),
            }
        )
    return subtopics


def _edge_distance(_: str, __: str, attrs: Dict) -> float:
    weight = float(attrs.get("weight", 0.0) or 0.0)
    if weight <= 0:
        return 1e6
    return weight


def _extract_relevance_matrix_chunk(args) -> Dict[Tuple[str, str], float]:
    graph, source_ids, subtopic_set, threshold = args
    relevance: Dict[Tuple[str, str], float] = {}

    for source_id in source_ids:
        try:
            distances = nx.single_source_dijkstra_path_length(
                graph,
                source_id,
                cutoff=float(threshold),
                weight=_edge_distance,
            )
        except (nx.NodeNotFound, nx.NetworkXError):
            continue

        for target_id, distance in distances.items():
            if target_id not in subtopic_set:
                continue
            if float(distance) > float(threshold):
                continue
            relevance[(source_id, target_id)] = round(math.exp(-float(distance)), 5)

    return relevance


def _extract_relevance_matrix(
    graph: nx.Graph,
    subtopic_ids: List[str],
    threshold: float = 0.4,
) -> Dict[Tuple[str, str], float]:
    if not subtopic_ids:
        return {}

    source_ids = list(dict.fromkeys(subtopic_ids))
    subtopic_set = set(source_ids)
    worker_count = min(len(source_ids), max(1, os.cpu_count() or 1))

    if worker_count <= 1 or len(source_ids) < 2:
        return _extract_relevance_matrix_chunk((graph, source_ids, subtopic_set, threshold))

    chunk_size = max(1, math.ceil(len(source_ids) / worker_count))
    chunks = [source_ids[i : i + chunk_size] for i in range(0, len(source_ids), chunk_size)]

    relevance: Dict[Tuple[str, str], float] = {}
    with ProcessPoolExecutor(max_workers=len(chunks)) as executor:
        for partial in executor.map(
            _extract_relevance_matrix_chunk,
            [(graph, chunk, subtopic_set, threshold) for chunk in chunks],
        ):
            relevance.update(partial)

    return relevance


def _allocate_targets(subtopics: List[Dict], total_questions: int) -> Dict[str, int]:
    if total_questions <= 0 or not subtopics:
        return {item["id"]: 0 for item in subtopics}

    targets: Dict[str, int] = {}
    for item in subtopics:
        sid = item["id"]
        importance = float(item.get("importance", 0.0))
        raw_target = total_questions * importance
        if raw_target <= 0:
            targets[sid] = 0
        elif raw_target < 1:
            targets[sid] = 1
        else:
            targets[sid] = int(math.floor(raw_target))

    return targets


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



def _normalize_name(name: str) -> str:
    return str(name or "").strip()


def _top_p_candidates(candidates: List[Tuple[Dict, float]], top_p: float, temperature: float) -> List[Tuple[Dict, float]]:
    if not candidates:
        return []

    ranked_candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
    if top_p >= 1.0:
        return ranked_candidates

    t = temperature if temperature > 0 else 1.0
    logits = [score / t for _, score in ranked_candidates]
    max_logit = max(logits)
    exp_values = [math.exp(logit - max_logit) for logit in logits]
    denom = sum(exp_values)
    if denom <= 0:
        return ranked_candidates[:1]

    probs = [v / denom for v in exp_values]
    cumulative = 0.0
    cutoff = 0
    for idx, prob in enumerate(probs, start=1):
        cumulative += prob
        cutoff = idx
        if cumulative >= top_p:
            break

    return ranked_candidates[: max(1, cutoff)]


def _judge_related_knowledge(
    target: Dict,
    candidates: List[Tuple[Dict, float]],
    selection_agent_config: Optional[AgentConfig],
    teacher_instruction: str = "",
    selection_requestion: str = "",
    file_name: str = "",
    process_dir: str = "process",
    selected_set: Optional[List[Dict]] = None,
) -> Dict:
    if not candidates:
        return target

    cfg = selection_agent_config or AgentConfig()
    if not isinstance(cfg, AgentConfig):
        try:
            cfg = AgentConfig(**dict(cfg))
        except Exception:
            return candidates[0][0]

    if not (cfg.url or "").strip() or not cfg.api_key or not (cfg.model_name or "").strip():
        return candidates[0][0]

    candidate_names = [_normalize_name(item[0].get("name", item[0].get("id"))) for item in candidates]
    candidate_list_text = "\n".join(f"{idx + 1}. {name}" for idx, name in enumerate(candidate_names))

    selection_requestion_clean = selection_requestion.strip()
    teacher_instruction_clean = teacher_instruction.strip()

    system_prompt = RELATED_KNOWLEDGE_JUDGE_PROMPT

    system_prompt = system_prompt.replace(
        "{teacher_instructions}",
        teacher_instruction_clean,
    )

    if selection_requestion_clean:
        system_prompt = system_prompt.replace(
            "{selection_requestion}",
            selection_requestion_clean,
        )
    else:
        system_prompt = system_prompt.replace("{selection_requestion}", "")
        system_prompt = re.sub(
            r'\*\*Subjective Principles for knowledge point integration\*\*:\s*\n\s*\n?',
            '',
            system_prompt,
        )

    if selected_set and len(selected_set) > 1:
        target_names = [_normalize_name(t.get("name", t.get("id"))) for t in selected_set]
        target_knowledge_name = json.dumps(target_names, ensure_ascii=False)
        context_info = f"You have already selected the following knowledge points for joint question design: {target_knowledge_name}. Now select an additional knowledge point that complements ALL of them."
    else:
        target_knowledge_name = _normalize_name(target.get("name", target.get("id")))
        context_info = f"Target knowledge point: {target_knowledge_name}"

    system_prompt = system_prompt.replace("{context_info}", context_info)

    user_prompt = '''**Input**:
- Target knowledge point(s): {target_knowledge_name}
- Candidate joint knowledge points (sorted by recommendation coefficient, highest to lowest):
{candidate_knowledge_name_list}
'''.replace(
        "{target_knowledge_name}",
        target_knowledge_name,
    ).replace(
        "{candidate_knowledge_name_list}",
        candidate_list_text,
    )

    agent = BaseAgent(cfg)
    response = agent.call_api(system_prompt=system_prompt, user_prompt=user_prompt, agent_config=cfg)
    if file_name and response is not None:
        log_token_usage(file_name, "proposer_related_judge", response.get("usage", {}), process_dir=process_dir)

    if response is None:
        return candidates[0][0]

    parsed = agent.parse_json_output(response.get("content", ""))
    selected_name = ""
    if isinstance(parsed, dict):
        selected_name = _normalize_name(parsed.get("selected_knowledge", ""))

    if not selected_name:
        return candidates[0][0]

    target_name = _normalize_name(target.get("name", target.get("id")))
    if selected_name == target_name:
        return target

    for candidate, _score in candidates:
        candidate_name = _normalize_name(candidate.get("name", candidate.get("id")))
        if candidate_name == selected_name:
            return candidate

    return candidates[0][0]


def _normalize_related_selection_mode(mode: str) -> str:
    normalized = _normalize_name(mode)
    if normalized in {"top_p_temperature", "top_p_random", "top_p_llm_selection"}:
        return normalized
    return "top_p_temperature"


def _compute_candidate_score(
    candidate: Dict,
    selected_set: List[Dict],
    target_counts: Dict[str, int],
    current_counts: Dict[str, int],
    relevance: Dict[Tuple[str, str], float],
) -> float:
    """Compute sum of scores for a candidate against all currently selected targets."""
    j = candidate["id"]
    subtopic_importance = max(0.0, float(candidate.get("importance", 0.0) or 0.0))

    t_j = target_counts.get(j, 0)
    q_j = current_counts.get(j, 0)
    sigma_j = (q_j / t_j) if t_j > 0 else 0.0

    if sigma_j > 1:
        return 0.0

    total_score = 0.0
    for t in selected_set:
        tid = t["id"]
        if tid == j:
            rho_tj = 1.0
        else:
            rho_val = relevance.get((tid, j))
            if rho_val is None:
                continue
            rho_tj = float(rho_val)
        total_score += (subtopic_importance * (1.0 + rho_tj)) / (1.0 + sigma_j)

    return total_score


def _select_candidate(
    candidates: List[Tuple[Dict, float]],
    selection_mode: str,
    top_p: float,
    temperature: float,
    target: Dict,
    selected_set: List[Dict],
    selection_agent_config: Optional[AgentConfig],
    teacher_instruction: str,
    selection_requestion: str,
    file_name: str,
    process_dir: str,
) -> Tuple[Dict, float, str]:
    """Select one candidate from the scored list using the configured selection mode."""
    sampled_candidates = _top_p_candidates(candidates, top_p, temperature)

    if selection_mode == "top_p_llm_selection":
        sampled = _judge_related_knowledge(
            target=target,
            candidates=sampled_candidates,
            selection_agent_config=selection_agent_config,
            teacher_instruction=teacher_instruction,
            selection_requestion=selection_requestion,
            file_name=file_name,
            process_dir=process_dir,
            selected_set=selected_set,
        )
        return sampled, 1.0, "top_p_llm_selection"
    elif selection_mode == "top_p_random":
        sampled = random.choice(sampled_candidates)[0]
        return sampled, 1.0 / len(sampled_candidates), "top_p_random"
    else:
        sampled, sampled_prob = _softmax_sample(sampled_candidates, temperature)
        return sampled, sampled_prob, "top_p_temperature"


def generate_knowledge_pairs(
    graph,
    total_questions: int,
    top_p: float = 0.8,
    temperature: float = 0.5,
    rng_seed: int = None,
    threshold: float = 0.4,
    related_selection_mode: str = "top_p_temperature",
    tuple_size: int = 2,
    selection_agent_config: Optional[AgentConfig] = None,
    teacher_instruction: str = "",
    selection_requestion: str = "",
    file_name: str = "",
    process_dir: str = "process",
) -> List[Dict]:
    """Generate knowledge tuples using shortest-path relevance on an undirected graph view.

    tuple_size controls how many knowledge points per tuple (2 = pair, 3 = triple, 4 = quad).
    Selection is sequential: anchor → select related_1 → (anchor + related_1) → select related_2 → ...
    Score aggregation: sum of individual scores against each already-selected target.
    """
    if rng_seed is not None:
        random.seed(rng_seed)

    subtopics = _extract_subtopics(graph)
    if not subtopics or total_questions <= 0:
        return []

    _tuple_size = max(2, int(tuple_size))

    selection_mode = _normalize_related_selection_mode(related_selection_mode)
    subtopic_by_id = {item["id"]: item for item in subtopics}
    subtopic_ids = [item["id"] for item in subtopics]
    relevance = _extract_relevance_matrix(graph, subtopic_ids, threshold=threshold)

    target_counts = _allocate_targets(subtopics, total_questions)
    current_counts = {sid: 0 for sid in subtopic_ids}

    ordered_targets = sorted(subtopics, key=lambda x: x["importance"], reverse=True)
    tuples: List[Dict] = []

    for anchor in tqdm(ordered_targets, desc="Generating knowledge tuples"):
        i = anchor["id"]
        t_i = target_counts.get(i, 0)
        anchor_importance = max(0.0, float(anchor.get("importance", 0.0) or 0.0))

        while current_counts[i] < t_i and len(tuples) < total_questions:
            selected_set: List[Dict] = [anchor]
            selected_ids = {i}
            all_importances: List[float] = [anchor_importance]
            all_scores: List[float] = []
            all_sigmas: List[float] = []
            all_probs: List[float] = []
            selection_modes: List[str] = []

            # Sequential selection for remaining slots
            for _ in range(1, _tuple_size):
                candidates: List[Tuple[Dict, float]] = []
                for j in subtopic_ids:
                    if j in selected_ids:
                        continue

                    item_j = subtopic_by_id[j]
                    score = _compute_candidate_score(
                        candidate=item_j,
                        selected_set=selected_set,
                        target_counts=target_counts,
                        current_counts=current_counts,
                        relevance=relevance,
                    )
                    if score > 0:
                        candidates.append((item_j, score))

                if not candidates:
                    break

                sampled, sampled_prob, selection_used = _select_candidate(
                    candidates=candidates,
                    selection_mode=selection_mode,
                    top_p=top_p,
                    temperature=temperature,
                    target=anchor,
                    selected_set=selected_set,
                    selection_agent_config=selection_agent_config,
                    teacher_instruction=teacher_instruction,
                    selection_requestion=selection_requestion,
                    file_name=file_name,
                    process_dir=process_dir,
                )

                j_id = sampled["id"]
                # If LLM judge returned the anchor itself (Independent design) or a duplicate, stop selecting
                if j_id in selected_ids:
                    break
                selected_subtopic = subtopic_by_id[j_id]

                subtopic_importance = max(0.0, float(selected_subtopic.get("importance", 0.0) or 0.0))
                t_j = target_counts.get(j_id, 0)
                q_j = current_counts.get(j_id, 0)
                selected_sigma = (q_j / t_j) if t_j > 0 else 0.0
                selected_score = (subtopic_importance * (1.0 + 1.0)) / (1.0 + selected_sigma)

                selected_set.append(selected_subtopic)
                selected_ids.add(j_id)
                all_importances.append(subtopic_importance)
                all_scores.append(selected_score)
                all_sigmas.append(selected_sigma)
                all_probs.append(sampled_prob)
                selection_modes.append(selection_used)

                current_counts[j_id] += 1

            # Compute pairwise average relevance among all nodes in the tuple
            # For n nodes: sum all existing pairwise rho values / count of existing pairs
            # If only 1 node (self), relevance = 1.0
            if len(selected_set) <= 1:
                avg_pairwise_rho = 1.0
            else:
                pairwise_rho_sum = 0.0
                pairwise_rho_count = 0
                for a_idx in range(len(selected_set)):
                    for b_idx in range(a_idx + 1, len(selected_set)):
                        a_id = selected_set[a_idx]["id"]
                        b_id = selected_set[b_idx]["id"]
                        rho = relevance.get((a_id, b_id))
                        if rho is not None:
                            pairwise_rho_sum += float(rho)
                            pairwise_rho_count += 1
                avg_pairwise_rho = pairwise_rho_sum / pairwise_rho_count if pairwise_rho_count > 0 else 0.0

            knowledge_names = [t.get("name", t["id"]) for t in selected_set]
            source_ids_list = [t["id"] for t in selected_set]
            reference = [list(t.get("notes", []) or []) for t in selected_set]

            result = {
                "knowledge": knowledge_names[0],
                "related_knowledge": knowledge_names[1] if len(knowledge_names) > 1 else knowledge_names[0],
                "source_id": source_ids_list[0],
                "related_id": source_ids_list[1] if len(source_ids_list) > 1 else source_ids_list[0],
                "knowledge_list": knowledge_names,
                "source_ids": source_ids_list,
                "reference": reference,
                "selected_score": all_scores[-1] if all_scores else 0.0,
                "relevance_score": avg_pairwise_rho,
                "knowledge_importance": all_importances,
                "panalty": all_sigmas[-1] if all_sigmas else 0.0,
                "sampled_prob": all_probs[-1] if all_probs else 1.0,
                "selection_mode": selection_modes[-1] if selection_modes else "self",
            }
            tuples.append(result)

            current_counts[i] += 1

    return tuples
