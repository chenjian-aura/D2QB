import json
import math
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from agent.base_agent import BaseAgent
from config import Config
from utils import load_graph, log_step
from utils.logger import log_token_usage
from tqdm import tqdm


def _log_scalar(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _graph_items(graph) -> Tuple[List[Dict], List[Dict]]:
    if hasattr(graph, "nodes"):
        nodes: List[Dict] = []
        for node_id, attrs in graph.nodes(data=True):
            node = {"id": str(node_id)}
            if isinstance(attrs, dict):
                for key, value in attrs.items():
                    if key == "notes" and isinstance(value, list):
                        node[key] = len(value)
                    else:
                        node[key] = _log_scalar(value)
            nodes.append(node)

        edges: List[Dict] = []
        for source, target, attrs in graph.edges(data=True):
            edge = {"source": str(source), "target": str(target)}
            if isinstance(attrs, dict):
                for key, value in attrs.items():
                    edge[key] = _log_scalar(value)
            edges.append(edge)
        return nodes, edges

    if isinstance(graph, dict):
        nodes = graph.get("nodes", []) if isinstance(graph.get("nodes"), list) else []
        edges = graph.get("edges", []) if isinstance(graph.get("edges"), list) else []
        normalized_nodes: List[Dict] = []
        for index, node in enumerate(nodes):
            if isinstance(node, dict):
                normalized = dict(node)
                normalized.setdefault("id", str(normalized.get("id", normalized.get("name", index))))
                normalized_nodes.append(normalized)
            else:
                normalized_nodes.append({"id": str(index), "value": _log_scalar(node)})
        normalized_edges: List[Dict] = []
        for edge in edges:
            if isinstance(edge, dict):
                normalized_edges.append(dict(edge))
        return normalized_nodes, normalized_edges

    if isinstance(graph, list):
        nodes = []
        for index, item in enumerate(graph):
            if isinstance(item, dict):
                node = dict(item)
                node.setdefault("id", str(node.get("id", node.get("name", index))))
                nodes.append(node)
            else:
                nodes.append({"id": str(index), "value": _log_scalar(item)})
        return nodes, []

    return [{"id": "0", "value": _log_scalar(graph)}], []


def _build_prompts(draft_graph: str, teacher_instruction: str, total_count: int) -> Tuple[str, str]:
    system_prompt = '''# Role
You are a professional exam setter.

# Task
Your task is to select knowledge pairs from the given knowledge graph to generate questions. Based on the provided information and requirements, you must choose diverse knowledge pairs while considering their **importance** and **relevance**.

You are given a total of {N} questions. Distribute the number of questions across different knowledge pairs. More important pairs should receive a higher number of questions. The sum of question numbers across all selected knowledge pairs must equal {N}.

For example: given pair A and B and a total of 10 questions, if pair A is significantly more important than pair B, you may assign 9 questions to pair A and 1 question to pair B.

Requirements:
- Each item must contain exactly two keys: `"knowledge"` and `"related_knowledge"`.
- Both `"knowledge"` and `"related_knowledge"` must be based **only on subtopic nodes**, not topic nodes.
- You may map `knowledge` and `related_knowledge` to the same knowledge point if you deem it necessary.
- Keep each item concise and grounded in the draft.
- Output **only a valid JSON array**.
- Do **not** add markdown, explanations, or code fences.
- Do **not** repeat identical pairs.

Output format:
[
  {"knowledge": "...", "related_knowledge": "...", "question_number": ...},
  ...
]
'''
    system_prompt = system_prompt.replace("{N}", str(total_count))
    user_prompt = '''# Given Information & Requirements
{Teacher_Instruction}

Full draft content:
{draft_graph}
'''.replace("{Teacher_Instruction}", teacher_instruction).replace("{draft_graph}", draft_graph)
    return system_prompt, user_prompt


def _get_knowledge_keys(combination_size: int) -> List[str]:
    """Return the knowledge key names for a given combination size (2, 3, or 4)."""
    if combination_size == 2:
        return ["knowledge", "related_knowledge"]
    keys = ["knowledge", "related_knowledge"]
    for i in range(3, combination_size + 1):
        keys.append(f"knowledge_{i}")
    return keys


def _build_prompts_knowledge_combine(
    draft_graph: str, teacher_instruction: str, total_count: int, combination_size: int = 3
) -> Tuple[str, str]:
    """Build prompts for knowledge combinations of size 3 or 4 (system_prompt_knowledge_combine)."""
    if combination_size not in (3, 4):
        raise ValueError(f"combination_size must be 3 or 4, got {combination_size}")

    knowledge_keys = _get_knowledge_keys(combination_size)
    keys_list_str = ", ".join(f'"{k}"' for k in knowledge_keys)
    keys_format_str = ", ".join(f'"{k}": "..."' for k in knowledge_keys)
    output_example = "{" + f'{keys_format_str}, "question_number": ...' + "}"

    system_prompt = '''# Role
You are a professional exam setter.

# Task
Your task is to select knowledge combinations of size {K} from the given knowledge graph to generate questions. Based on the provided information and requirements, you must choose diverse knowledge combinations while considering their **importance** and **relevance**.

You are given a total of {N} questions. Distribute the number of questions across different knowledge combinations. More important combinations should receive a higher number of questions. The sum of question numbers across all selected knowledge combinations must equal {N}.

For example: given combination A and B and a total of 10 questions, if combination A is significantly more important than combination B, you may assign 9 questions to combination A and 1 question to combination B.

Requirements:
- Each item must contain exactly {K} knowledge keys: {KEYS_LIST}.
- All knowledge points must be based **only on subtopic nodes**, not topic nodes.
- You may map multiple knowledge keys to the same knowledge point if you deem it necessary.
- Keep each item concise and grounded in the draft.
- Output **only a valid JSON array**.
- Do **not** add markdown, explanations, or code fences.
- Do **not** repeat identical combinations.

Output format:
[
  {OUTPUT_EXAMPLE},
  ...
]
'''
    system_prompt = (system_prompt
        .replace("{N}", str(total_count))
        .replace("{K}", str(combination_size))
        .replace("{KEYS_LIST}", keys_list_str)
        .replace("{OUTPUT_EXAMPLE}", output_example)
    )
    user_prompt = '''# Given Information & Requirements
{Teacher_Instruction}

Full draft content:
{draft_graph}
'''.replace("{Teacher_Instruction}", teacher_instruction).replace("{draft_graph}", draft_graph)
    return system_prompt, user_prompt


def _normalize_pairs(parsed) -> List[Dict[str, str]]:
    if not isinstance(parsed, list):
        return []

    pairs: List[Dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        knowledge = str(item.get("knowledge", "")).strip()
        related_knowledge = str(item.get("related_knowledge", "")).strip()
        if not knowledge and not related_knowledge:
            continue
        try:
            question_number = int(item.get("question_number", 1) or 1)
        except (TypeError, ValueError):
            question_number = 1
        pairs.append({"knowledge": knowledge, "related_knowledge": related_knowledge, "question_number": max(1, question_number)})
    return pairs


def _normalize_combinations(parsed, combination_size: int = 3) -> List[Dict[str, str]]:
    """Normalize knowledge combinations of size 3 or 4."""
    if not isinstance(parsed, list):
        return []

    knowledge_keys = _get_knowledge_keys(combination_size)

    combinations: List[Dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        entry: Dict[str, str] = {}
        for key in knowledge_keys:
            entry[key] = str(item.get(key, "")).strip()
        if not any(entry.values()):
            continue
        try:
            question_number = int(item.get("question_number", 1) or 1)
        except (TypeError, ValueError):
            question_number = 1
        entry["question_number"] = max(1, question_number)
        combinations.append(entry)
    return combinations


def _generate_pairs_once(
    file_name: str,
    config: Config,
    agent: BaseAgent,
    draft_graph: str,
    teacher_instruction: str,
    target_total: int,
    depth: int = 0,
) -> List[Dict[str, str]]:
    system_prompt, user_prompt = _build_prompts(draft_graph, teacher_instruction, target_total)
    max_retries = 3
    last_error: Optional[Exception] = None
    for _ in range(max_retries):
        try:
            response = agent.call_api(user_prompt=user_prompt, system_prompt=system_prompt)
            if response is None:
                raise RuntimeError("API returned None for proposer generation")

            log_token_usage(file_name, "proposer_pairs", response.get("usage", {}), process_dir=config.process_dir)

            raw_content = response.get("content", "")
            parsed = agent.parse_json_output(raw_content)
            pairs = _normalize_pairs(parsed)
            if not pairs:
                print("[warn] proposer returned no parseable knowledge pairs; retrying")
                raise RuntimeError("No valid knowledge pairs generated")

            total_question_number = sum(int(item.get("question_number", 1) or 1) for item in pairs)
            retry = 0
            while total_question_number < target_total and retry<3:
                print('Generating additional candidates')
                remaining_total = target_total - total_question_number
                extra_pairs = _generate_pairs_once(
                    file_name=file_name,
                    config=config,
                    agent=agent,
                    draft_graph=draft_graph,
                    teacher_instruction=teacher_instruction,
                    target_total=remaining_total,
                    depth=depth + 1,
                )
                pairs.extend(extra_pairs)
                total_question_number = sum(int(item.get("question_number", 1) or 1) for item in pairs)
                retry+=1
            return pairs
        except Exception as e:
            last_error = e

    raise RuntimeError("No valid knowledge pairs generated") from last_error


def _generate_combinations_once(
    file_name: str,
    config: Config,
    agent: BaseAgent,
    draft_graph: str,
    teacher_instruction: str,
    target_total: int,
    combination_size: int = 3,
    depth: int = 0,
) -> List[Dict[str, str]]:
    system_prompt, user_prompt = _build_prompts_knowledge_combine(
        draft_graph, teacher_instruction, target_total, combination_size
    )
    max_retries = 3
    last_error: Optional[Exception] = None
    for _ in range(max_retries):
        try:
            response = agent.call_api(user_prompt=user_prompt, system_prompt=system_prompt)
            if response is None:
                raise RuntimeError("API returned None for proposer generation")

            log_token_usage(file_name, "proposer_combinations", response.get("usage", {}), process_dir=config.process_dir)

            raw_content = response.get("content", "")
            parsed = agent.parse_json_output(raw_content)
            combinations = _normalize_combinations(parsed, combination_size)
            if not combinations:
                print(f"[warn] proposer returned no parseable combinations (size={combination_size}); retrying")
                raise RuntimeError("No valid knowledge combinations generated")

            total_question_number = sum(int(item.get("question_number", 1) or 1) for item in combinations)
            retry = 0
            while total_question_number < target_total and retry < 3:
                print('Generating additional candidates')
                remaining_total = target_total - total_question_number
                extra = _generate_combinations_once(
                    file_name=file_name,
                    config=config,
                    agent=agent,
                    draft_graph=draft_graph,
                    teacher_instruction=teacher_instruction,
                    target_total=remaining_total,
                    combination_size=combination_size,
                    depth=depth + 1,
                )
                combinations.extend(extra)
                total_question_number = sum(int(item.get("question_number", 1) or 1) for item in combinations)
                retry += 1
            return combinations
        except Exception as e:
            last_error = e

    raise RuntimeError("No valid knowledge combinations generated") from last_error


def write_payload(draft_graph):
    edges = [[edge[0].replace('topic::', ''),
            edge[1].replace('subtopic::', '')]
            for edge in draft_graph.edges()  
            if 'subtopic' in edge[1]]  

    payload = ''
    for edge in edges:
        payload += '[{topic}}]-[{subtopic}]\n'.replace('{topic}',edge[0]).replace('{subtopic}',edge[1])
   
    return payload

def split_with_overlap_simple(data, num_batches, overlap=10):
    """
    Split a list into batches with overlap between neighbouring batches.
    Args:
        data: input list
        num_batches: number of batches
        overlap: total number of overlapping elements between neighbouring batches
                 (half before, the remainder after)
    """
    n = len(data)
    
    batch_size = (n + (num_batches - 1) * overlap) / num_batches
    batch_size = int(batch_size)
    
    if batch_size <= overlap:
        batch_size = overlap + (n - overlap) // num_batches + 1
    
    half_overlap = overlap // 2
    back_overlap = overlap - half_overlap
    
    batches = []
    
    for i in range(num_batches):
        if i == 0:
            start = 0
            end = batch_size
        elif i == num_batches - 1:
            start = n - batch_size
            end = n
        else:
            prev_start = (i - 1) * (batch_size - overlap) if i > 0 else 0
            start = prev_start + (batch_size - overlap)
            
            start = max(0, start - half_overlap)
            end = min(n, start + batch_size)
        
        end = min(end, n)
        if end - start < overlap and i < num_batches - 1:
            end = min(n, start + batch_size)
        
        batches.append(data[start:end])
    
    return batches



def run_proposer_system(
    file_name: str,
    config: Config,
    draft_path: Optional[Path] = None,
    teacher_instruction: str = "",
) -> Optional[Path]:
    """
    System 2: Proposer - Generate knowledge pairs.
    """
    process_dir = Path(config.process_dir)
    propose_dir = process_dir / "propose"
    log_dir = process_dir / "log"
    propose_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    resolved_draft_path = process_dir / "graph" / "draft.json"
    target_total = int(getattr(config, "knowledge_pair_total", 20) or 20)
    pairs_per_call = 20
    _log(
        "proposer_system",
        "started",
        {"draft_path": str(resolved_draft_path), "target_total": target_total, "teacher_instruction": bool(teacher_instruction)},
    )

    try:
        if not resolved_draft_path.exists():
            _log("proposer_system", "error", {"error": "Draft not found", "draft_path": str(resolved_draft_path)})
            return None

        draft_graph = load_graph(resolved_draft_path)
        
        draft_payroad = write_payload(draft_graph)
        
        
        agent = BaseAgent(config.agent3_config)

        collected_pairs: List[Dict[str, str]] = []
        total_calls = math.ceil(target_total / pairs_per_call)
        max_workers = 1
        graph_chunks = split_with_overlap_simple(draft_payroad.split('\n'),total_calls,10)
        

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _generate_pairs_once,
                    file_name, config, agent, '\n'.join(graph_chunks[idx]), teacher_instruction, pairs_per_call
                ): idx
                for idx in range(total_calls)
            }
            results = []
            for future in tqdm(as_completed(futures), total=total_calls, desc=f"Proposer progress/{len(graph_chunks)}"):
                idx = futures[future]
                try:
                    pairs = future.result()
                except Exception as e:
                    _log(
                        "proposer_round",
                        "error",
                        {"round_index": idx, "error": str(e), "traceback": traceback.format_exc()},
                    )
                    continue
                if not pairs:
                    continue
                results.append((idx, pairs))

        for _, pairs in sorted(results, key=lambda x: x[0]):
            collected_pairs.extend(pairs)

        collected_pairs = collected_pairs[:target_total]

        question_counts: Dict[Tuple[str, str], int] = {}
        numbered_pairs: List[Dict[str, str]] = []
        for pair in collected_pairs:
            key = (pair.get("knowledge", ""), pair.get("related_knowledge", ""))
            question_counts[key] = question_counts.get(key, 0) + 1
            numbered_pairs.append({**pair, "question_number": question_counts[key]})

        pairs_path = propose_dir / "knowledge_pair.json"
        with open(pairs_path, "w", encoding="utf-8") as f:
            json.dump(numbered_pairs, f, indent=2, ensure_ascii=False)

        total_pairs = len(numbered_pairs)
        min_question_num = min((item["question_number"] for item in numbered_pairs), default=0)
        max_question_num = max((item["question_number"] for item in numbered_pairs), default=0)
        print(
            f"[proposer_report] total_pairs={total_pairs}, min_question_num={min_question_num}, max_question_num={max_question_num}"
        )

        _log(
            "proposer_system",
            "completed",
            {
                "num_pairs": total_pairs,
                "pairs_path": str(pairs_path),
                "draft_path": str(resolved_draft_path),
                "full_graph": True,
                "target_total": target_total,
                "pairs_per_call": pairs_per_call,
                "concurrent_workers": int(config.concurrent_workers),
                "min_question_number": min_question_num,
                "max_question_number": max_question_num,
            },
        )

        return pairs_path

    except Exception as e:
        _log("proposer_system", "error", {"error": str(e), "traceback": traceback.format_exc()})
        return None


def run_proposer_system_combine(
    file_name: str,
    config: Config,
    draft_path: Optional[Path] = None,
    teacher_instruction: str = "",
    combination_size: int = 3,
) -> Optional[Path]:
    """
    System 2: Proposer (Combine variant) - Generate knowledge combinations of size 3 or 4.

    Args:
        combination_size: Number of knowledge points per combination (3 or 4).
    """
    if combination_size not in (3, 4):
        raise ValueError(f"combination_size must be 3 or 4, got {combination_size}")

    knowledge_keys = _get_knowledge_keys(combination_size)
    process_dir = Path(config.process_dir)
    propose_dir = process_dir / "propose"
    log_dir = process_dir / "log"
    propose_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    def _log(step: str, status: str, details: Optional[Dict] = None) -> None:
        log_step(
            file_name,
            step,
            status,
            details,
            process_dir=config.process_dir,
            verbose=config.verbose,
        )

    resolved_draft_path = process_dir / "graph" / "draft.json"
    target_total = int(getattr(config, "knowledge_pair_total", 20) or 20)
    pairs_per_call = 20
    _log(
        "proposer_system_combine",
        "started",
        {
            "draft_path": str(resolved_draft_path),
            "target_total": target_total,
            "combination_size": combination_size,
            "teacher_instruction": bool(teacher_instruction),
        },
    )

    try:
        if not resolved_draft_path.exists():
            _log("proposer_system_combine", "error", {"error": "Draft not found", "draft_path": str(resolved_draft_path)})
            return None

        draft_graph = load_graph(resolved_draft_path)

        draft_payroad = write_payload(draft_graph)

        agent = BaseAgent(config.agent3_config)

        collected_combinations: List[Dict[str, str]] = []
        total_calls = math.ceil(target_total / pairs_per_call)
        max_workers = 1
        graph_chunks = split_with_overlap_simple(draft_payroad.split('\n'), total_calls, 10)

        def _submit_combine(chunk_text: str, idx: int):
            return _generate_combinations_once(
                file_name, config, agent, chunk_text, teacher_instruction,
                pairs_per_call, combination_size
            )

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_submit_combine, '\n'.join(graph_chunks[idx]), idx): idx
                for idx in range(total_calls)
            }
            results = []
            for future in tqdm(as_completed(futures), total=total_calls, desc=f"Proposer progress (combine={combination_size})/{len(graph_chunks)}"):
                idx = futures[future]
                try:
                    combinations = future.result()
                except Exception as e:
                    _log(
                        "proposer_round_combine",
                        "error",
                        {"round_index": idx, "error": str(e), "traceback": traceback.format_exc()},
                    )
                    continue
                if not combinations:
                    continue
                results.append((idx, combinations))

        for _, combinations in sorted(results, key=lambda x: x[0]):
            collected_combinations.extend(combinations)

        # Deduplicate across calls: merge identical knowledge tuples by summing question_number
        merged: Dict[Tuple[str, ...], Dict] = {}
        for combo in collected_combinations:
            key = tuple(combo.get(k, "") for k in knowledge_keys)
            if key in merged:
                merged[key]["question_number"] = merged[key].get("question_number", 1) + combo.get("question_number", 1)
            else:
                merged[key] = dict(combo)

        numbered_combinations: List[Dict[str, str]] = list(merged.values())
        numbered_combinations = numbered_combinations[:target_total]

        pairs_path = propose_dir / "knowledge_pair.json"
        with open(pairs_path, "w", encoding="utf-8") as f:
            json.dump(numbered_combinations, f, indent=2, ensure_ascii=False)

        # Post-write validation: re-read to ensure the file is valid JSON
        try:
            with open(pairs_path, "r", encoding="utf-8") as f:
                json.load(f)
        except json.JSONDecodeError as e:
            print(f"\n[ERROR] proposer wrote corrupted knowledge_pair.json: {e}")
            print(f"[ERROR] Falling back to valid JSON subset")
            with open(pairs_path, "w", encoding="utf-8") as f:
                json.dump(numbered_combinations, f, indent=2, ensure_ascii=True)
            with open(pairs_path, "r", encoding="utf-8") as f:
                json.load(f)

        total_combos = len(numbered_combinations)
        total_qn = sum(item.get("question_number", 1) for item in numbered_combinations)
        min_qn = min((item.get("question_number", 1) for item in numbered_combinations), default=0)
        max_qn = max((item.get("question_number", 1) for item in numbered_combinations), default=0)
        print(
            f"[proposer_combine_report] combination_size={combination_size}, total_combos={total_combos}, total_qn={total_qn}, min_qn={min_qn}, max_qn={max_qn}"
        )

        _log(
            "proposer_system_combine",
            "completed",
            {
                "num_combinations": total_combos,
                "combination_size": combination_size,
                "pairs_path": str(pairs_path),
                "draft_path": str(resolved_draft_path),
                "full_graph": True,
                "target_total": target_total,
                "pairs_per_call": pairs_per_call,
                "concurrent_workers": int(config.concurrent_workers),
                "min_question_number": min_qn,
                "max_question_number": max_qn,
            },
        )

        return pairs_path

    except Exception as e:
        _log("proposer_system_combine", "error", {"error": str(e), "traceback": traceback.format_exc()})
        return None
